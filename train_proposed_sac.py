"""
Module: train_proposed_sac
Stage 3 Training Pipeline for Proposed Energy-Aware QiER-SAC-NMPC and its
Uniform-Replay Ablation under identical Wang et al. (2026) physics:
  a) weights/ablation_energy_sac_uniform.pt -> Energy-Aware SAC-NMPC (use_qier=False)
  b) weights/proposed_qier_sac_nmpc.pt      -> Proposed QiER-SAC-NMPC (use_qier=True)

Uses fast projected-iterative NMPC (solver_mode="projected", <1.5 ms/step) during RL
rollouts, obs_dim=34 (with normalized remaining battery), enforce_battery_limit=True (30 kJ),
and saves per-episode curves to experiments/proposed_train_logs.json.
"""
import argparse
import json
import os
import random
import time
import numpy as np
import torch

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from agents.sac_agent import SACAgent
from agents.qier_buffer import OffPolicyQiERBuffer


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_deterministic(
    agent: SACAgent,
    eval_env: UAVTrajectoryEnv,
    cfg: SimConfig,
    tracker: NMPCTracker,
    seed: int,
) -> dict:
    obs, _ = eval_env.reset(seed=seed)
    tracker.reset_stats()
    done = False
    tot_rew = 0.0
    last_info = {}
    n_mpc = cfg.n_mpc

    while not done:
        u_sac = agent.get_action(obs, deterministic=True)
        p_cur = eval_env.uav.pos
        v_cur = eval_env.uav.vel
        p_ref = np.zeros((3, n_mpc + 1), dtype=np.float64)
        p_ref[:, 0] = p_cur
        for k in range(1, n_mpc + 1):
            p_ref[:, k] = p_cur + k * cfg.l_step * u_sac
        a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
        obs, rew, term, trunc, last_info = eval_env.step_with_acc(a_cmd)
        tot_rew += rew
        done = term or trunc

    tot_data = float(last_info.get("total_data_mbit", 0.0))
    tot_e = float(last_info.get("total_energy_kj", 0.0))
    return {
        "reward": float(tot_rew),
        "reached_dest": bool(last_info.get("reached_dest", False)),
        "dist_to_dest": float(last_info.get("dist_to_dest", 0.0)),
        "total_data_mbit": tot_data,
        "total_energy_kj": tot_e,
        "ee_mbit_per_kj": tot_data / max(1e-6, tot_e),
        "violation_count": int(last_info.get("violation_count", 0)),
        "steps": int(last_info.get("step", 0)),
    }


def train_single_sac(
    mode: str,
    num_episodes: int = 100,
    seed: int = 42,
    save_dir: str = "weights",
    batch_size: int = 128,
    warmup_steps: int = 1000,
    lr: float = 3.0e-4,
    gamma: float = 0.99,
) -> dict:
    assert mode in ("uniform_sac", "proposed_qier_sac"), f"Unknown mode: {mode}"
    use_qier = mode == "proposed_qier_sac"
    save_path = os.path.join(
        save_dir,
        "proposed_qier_sac_nmpc.pt" if use_qier else "ablation_energy_sac_uniform.pt",
    )
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    set_global_seed(seed)

    # Identical Wang et al. geometry & channel + energy-aware shaping & battery state
    cfg = SimConfig(
        num_jammers=4,
        w_e=0.12,
        w_ee=2.0,
        ee_norm=120.0,
        ee_data_cap_mbit=34.0,
    )
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=True,
        enforce_battery_limit=True,
        randomize_scenario=False,
        seed=seed,
    )
    eval_env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=True,
        enforce_battery_limit=True,
        randomize_scenario=False,
        seed=seed,
    )

    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode="projected")
    obs_dim = env.observation_space.shape[0]  # 34 for M=4 + remaining_battery_ratio
    act_dim = env.action_space.shape[0]       # 3

    agent = SACAgent(
        state_dim=obs_dim,
        action_dim=act_dim,
        hidden_dim=128,
        lr=lr,
        gamma=gamma,
        tau=0.005,
    )
    buffer = OffPolicyQiERBuffer(
        capacity=50_000,
        state_dim=obs_dim,
        action_dim=act_dim,
        seed=seed,
    )

    history = {
        "mode": mode,
        "use_qier": use_qier,
        "num_episodes": num_episodes,
        "seed": seed,
        "obs_dim": obs_dim,
        "w_e": cfg.w_e,
        "w_ee": cfg.w_ee,
        "episodes": [],
        "timesteps": [],
        "episode_rewards": [],
        "collected_data_mbit": [],
        "energy_kj": [],
        "energy_efficiency_mbit_per_kj": [],
        "mission_time_s": [],
        "success": [],
        "final_dist_m": [],
        "violations": [],
        "wall_clock_s": 0.0,
        "checkpoint": save_path,
    }

    print("=" * 90)
    print(
        f"STAGE 3 TRAINING: {mode} | Episodes: {num_episodes} | QiER: {use_qier} | "
        f"ObsDim: {obs_dim} | BufferRAM: {buffer.memory_mb():.2f} MB | Seed: {seed}"
    )
    print("=" * 90)

    total_steps = 0
    best_det_score = -float("inf")
    saved_best = False
    t_start = time.time()

    for ep in range(1, num_episodes + 1):
        obs, _ = env.reset(seed=seed)
        tracker.reset_stats()
        ep_reward = 0.0
        done = False
        last_info = {}

        while not done:
            total_steps += 1
            if total_steps <= warmup_steps:
                u_sac = env.action_space.sample().astype(np.float64)
            else:
                u_sac = agent.get_action(obs, deterministic=False)

            p_cur = env.uav.pos
            v_cur = env.uav.vel
            p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
            p_ref[:, 0] = p_cur
            for k in range(1, cfg.n_mpc + 1):
                p_ref[:, k] = p_cur + k * cfg.l_step * u_sac

            a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
            next_obs, reward, terminated, truncated, last_info = env.step_with_acc(a_cmd)
            done = terminated or truncated

            buffer.add(obs, u_sac, reward, next_obs, terminated)
            obs = next_obs
            ep_reward += reward

            if total_steps > warmup_steps and buffer.size >= batch_size:
                batch = buffer.sample(batch_size=batch_size, use_qier=use_qier)
                _, _, _, td_errors = agent.update(batch)
                if use_qier:
                    buffer.update_priorities(
                        batch["indices"],
                        td_errors,
                        current_ep=ep,
                        max_ep=num_episodes,
                    )

        reached = bool(last_info.get("reached_dest", False))
        ep_data = float(last_info.get("total_data_mbit", 0.0))
        ep_energy = float(last_info.get("total_energy_kj", 0.0))
        ep_ee = ep_data / max(1e-6, ep_energy)
        ep_time = float(last_info.get("step", 0)) * cfg.dt
        ep_dist = float(last_info.get("dist_to_dest", 0.0))
        ep_viol = int(last_info.get("violation_count", 0))

        history["episodes"].append(ep)
        history["timesteps"].append(int(total_steps))
        history["episode_rewards"].append(float(ep_reward))
        history["collected_data_mbit"].append(ep_data)
        history["energy_kj"].append(ep_energy)
        history["energy_efficiency_mbit_per_kj"].append(ep_ee)
        history["mission_time_s"].append(ep_time)
        history["success"].append(1 if reached else 0)
        history["final_dist_m"].append(ep_dist)
        history["violations"].append(ep_viol)

        # Deterministic Seed-42 evaluation and checkpointing
        run_det = (ep % 4 == 0 and ep >= 12) or (ep % 10 == 0) or (ep == num_episodes)
        if run_det:
            det = evaluate_deterministic(agent, eval_env, cfg, tracker, seed)
            det_score = (
                (1000.0 if det["reached_dest"] else 0.0)
                - 5.0 * det["violation_count"]
                - det["dist_to_dest"]
                + 15.0 * det["ee_mbit_per_kj"]
                + 0.5 * min(det["total_data_mbit"], 40.0)
                + 0.2 * det["reward"]
            )
            if det_score > best_det_score:
                best_det_score = det_score
                torch.save(agent.state_dict(), save_path)
                saved_best = True

            if ep % 10 == 0 or ep == num_episodes or (det["reached_dest"] and det["violation_count"] == 0):
                avg_r10 = float(np.mean(history["episode_rewards"][-10:]))
                avg_ee10 = float(np.mean(history["energy_efficiency_mbit_per_kj"][-10:]))
                succ10 = float(np.mean(history["success"][-10:]) * 100.0)
                print(
                    f"Ep {ep:03d}/{num_episodes:03d} | Steps: {total_steps:05d} | "
                    f"Rew10: {avg_r10:6.2f} | EE10: {avg_ee10:5.2f} | Succ10: {succ10:5.1f}% | "
                    f"DetDist: {det['dist_to_dest']:5.1f}m | DetData: {det['total_data_mbit']:5.2f} Mbit | "
                    f"DetEE: {det['ee_mbit_per_kj']:5.2f} | DetViol: {det['violation_count']:2d} | DetSucc: {int(det['reached_dest'])}",
                    flush=True,
                )

    if not saved_best:
        torch.save(agent.state_dict(), save_path)

    wall_clock_s = time.time() - t_start
    history["wall_clock_s"] = round(wall_clock_s, 2)
    print(f"Finished {mode} in {wall_clock_s:.2f}s -> Saved checkpoint to {save_path}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Stage 3 Energy-Aware QiER-SAC-NMPC Trainer")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "uniform_sac", "proposed_qier_sac"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logs_path = os.path.join("experiments", "proposed_train_logs.json")
    all_logs = {}
    if os.path.exists(logs_path):
        try:
            with open(logs_path, "r", encoding="utf-8") as f:
                all_logs = json.load(f)
        except Exception:
            all_logs = {}

    modes_to_run = ["uniform_sac", "proposed_qier_sac"] if args.mode == "all" else [args.mode]
    t_total = time.time()
    for m in modes_to_run:
        all_logs[m] = train_single_sac(mode=m, num_episodes=args.episodes, seed=args.seed)

    all_logs["total_wall_clock_s"] = round(time.time() - t_total, 2)
    with open(logs_path, "w", encoding="utf-8") as f:
        json.dump(all_logs, f, indent=2)
    print(f"Saved Stage 3 training logs to {logs_path} (total wall time: {all_logs['total_wall_clock_s']:.2f}s)")


if __name__ == "__main__":
    main()
