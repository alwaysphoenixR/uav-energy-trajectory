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
    randomize: bool = False,
    rand_scale: float = 1.0,
) -> dict:
    obs, _ = eval_env.reset(
        seed=seed,
        options={"randomize_scenario": randomize, "rand_scale": rand_scale},
    )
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
    save_path: str | None = None,
    num_jammers: int = 4,
    max_steps: int = 600,
    randomize_train: bool = False,
    curriculum: bool = False,
    batch_size: int = 128,
    warmup_steps: int = 1000,
    lr: float = 3.0e-4,
    gamma: float = 0.99,
    tau: float = 0.005,
    utd: int = 1,
    w_du: float = 0.08,
    alpha_q: float = 0.6,
    beta_start: float = 0.4,
    beta_end: float = 1.0,
    det_every_ep: int | None = None,
) -> dict:
    assert mode in ("uniform_sac", "proposed_qier_sac"), f"Unknown mode: {mode}"
    torch.set_num_threads(1)
    use_qier = mode == "proposed_qier_sac"
    if save_path is None:
        suffix = f"_{num_jammers}j" if num_jammers != 4 else ""
        fname = (
            f"proposed_qier_sac{'_nmpc' if suffix == '' else suffix}.pt"
            if use_qier
            else (f"energy_sac_uniform{suffix}.pt" if suffix else "ablation_energy_sac_uniform.pt")
        )
        save_path = os.path.join(save_dir, fname)
    os.makedirs(os.path.dirname(save_path) or save_dir, exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    set_global_seed(seed)

    # Identical Wang et al. geometry & channel + energy-aware shaping & battery state
    cfg = SimConfig(
        num_jammers=num_jammers,
        max_steps=max_steps,
        w_e=0.12,
        w_ee=2.0,
        ee_norm=120.0,
        ee_data_cap_mbit=34.0,
    )
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=True,
        enforce_battery_limit=True,
        randomize_scenario=randomize_train,
        seed=seed,
    )
    eval_env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=True,
        enforce_battery_limit=True,
        randomize_scenario=False,
        seed=42,
    )

    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode="projected")
    obs_dim = env.observation_space.shape[0]  # 34 for M=4, 46 for M=6
    act_dim = env.action_space.shape[0]       # 3

    agent = SACAgent(
        state_dim=obs_dim,
        action_dim=act_dim,
        hidden_dim=128,
        lr=lr,
        gamma=gamma,
        tau=tau,
    )
    buffer_cap = 30_000 if (curriculum or randomize_train) else 50_000
    buffer = OffPolicyQiERBuffer(
        capacity=buffer_cap,
        state_dim=obs_dim,
        action_dim=act_dim,
        alpha_q=alpha_q,
        seed=seed,
    )

    history = {
        "mode": mode,
        "use_qier": use_qier,
        "num_episodes": num_episodes,
        "num_jammers": num_jammers,
        "max_steps": max_steps,
        "seed": seed,
        "obs_dim": obs_dim,
        "w_e": cfg.w_e,
        "w_ee": cfg.w_ee,
        "w_du": w_du,
        "alpha_q": alpha_q,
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
        "det_episodes": [],
        "det_ee": [],
        "det_data_mbit": [],
        "det_success": [],
        "wall_clock_s": 0.0,
        "checkpoint": save_path,
    }

    print("=" * 90)
    print(
        f"TRAINING: {mode} | J={num_jammers} | Eps={num_episodes} | QiER={use_qier} | "
        f"ObsDim={obs_dim} | w_du={w_du} | BufferRAM={buffer.memory_mb():.2f} MB | Seed={seed}"
    )
    print("=" * 90, flush=True)

    total_steps = 0
    best_det_score = -float("inf")
    saved_best = False
    t_start = time.time()

    for ep in range(1, num_episodes + 1):
        if curriculum:
            nom_eps = max(10, int(0.15 * num_episodes))
            ramp_end = max(nom_eps + 10, int(0.35 * num_episodes))
            if ep <= nom_eps:
                ep_rand, ep_scale, ep_seed = False, 0.0, seed
            else:
                ep_rand = True
                ep_scale = min(1.0, (ep - nom_eps) / max(1, ramp_end - nom_eps))
                ep_seed = seed * 1000 + ep
        else:
            ep_rand = randomize_train
            ep_scale = 1.0
            ep_seed = (seed * 1000 + ep) if randomize_train else seed

        obs, _ = env.reset(
            seed=ep_seed,
            options={"randomize_scenario": ep_rand, "rand_scale": ep_scale},
        )
        tracker.reset_stats()
        ep_reward = 0.0
        done = False
        last_info = {}
        prev_u = None
        beta = beta_start + (beta_end - beta_start) * ((ep - 1) / max(1, num_episodes - 1))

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

            du_sq = float(np.sum((u_sac - prev_u) ** 2)) if prev_u is not None else 0.0
            prev_u = u_sac.copy()
            shaped_reward = reward - w_du * du_sq

            buffer.add(obs, u_sac, shaped_reward, next_obs, terminated)
            obs = next_obs
            ep_reward += reward

            if total_steps > warmup_steps and buffer.size >= batch_size:
                for _ in range(max(1, utd)):
                    batch = buffer.sample(batch_size=batch_size, use_qier=use_qier, beta=beta)
                    _, _, _, td_errors = agent.update(batch, is_weights=batch["is_weights"])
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

        # Deterministic evaluation & best-checkpoint saving
        if det_every_ep is not None and det_every_ep >= 1:
            run_det = (ep % det_every_ep == 0) or (ep == num_episodes)
        else:
            run_det = (ep % 4 == 0 and ep >= 12) or (ep % 10 == 0) or (ep == num_episodes)

        if run_det:
            det_nom = evaluate_deterministic(agent, eval_env, cfg, tracker, seed=42, randomize=False)
            if curriculum or randomize_train:
                val_runs = [det_nom] + [
                    evaluate_deterministic(agent, eval_env, cfg, tracker, seed=vs, randomize=True, rand_scale=1.0)
                    for vs in (996, 997, 998, 999)
                ]
                succ_cnt = sum(int(r["reached_dest"]) for r in val_runs)
                det = {
                    "reward": float(np.mean([r["reward"] for r in val_runs])),
                    "reached_dest": succ_cnt == len(val_runs),
                    "val_succ_count": succ_cnt,
                    "val_succ_rate": succ_cnt / float(len(val_runs)),
                    "dist_to_dest": float(np.mean([r["dist_to_dest"] for r in val_runs])),
                    "total_data_mbit": float(np.mean([r["total_data_mbit"] for r in val_runs])),
                    "total_energy_kj": float(np.mean([r["total_energy_kj"] for r in val_runs])),
                    "ee_mbit_per_kj": float(np.mean([r["ee_mbit_per_kj"] for r in val_runs])),
                    "violation_count": sum(r["violation_count"] for r in val_runs),
                    "steps": int(np.mean([r["steps"] for r in val_runs])),
                }
            else:
                det = det_nom
                det["val_succ_count"] = 1 if det_nom["reached_dest"] else 0
                det["val_succ_rate"] = 1.0 if det_nom["reached_dest"] else 0.0

            history["det_episodes"].append(ep)
            history["det_ee"].append(det["ee_mbit_per_kj"])
            history["det_data_mbit"].append(det["total_data_mbit"])
            history["det_success"].append(det["val_succ_rate"])

            det_score = (
                400.0 * det["val_succ_count"]
                - 5.0 * det["violation_count"]
                - det["dist_to_dest"]
                + 15.0 * det["ee_mbit_per_kj"]
                + 0.5 * min(det["total_data_mbit"], 40.0)
                + 0.2 * det["reward"]
            )
            eligible = (not curriculum) or (ep >= int(0.55 * num_episodes))
            if eligible and det_score > best_det_score:
                best_det_score = det_score
                torch.save(agent.state_dict(), save_path)
                saved_best = True

            if ep % 10 == 0 or ep == num_episodes:
                avg_r10 = float(np.mean(history["episode_rewards"][-10:]))
                avg_ee10 = float(np.mean(history["energy_efficiency_mbit_per_kj"][-10:]))
                succ10 = float(np.mean(history["success"][-10:]) * 100.0)
                print(
                    f"[{mode}|s{seed}] Ep {ep:03d}/{num_episodes:03d} | Rew10: {avg_r10:6.2f} | "
                    f"EE10: {avg_ee10:5.2f} | Succ10: {succ10:5.1f}% | "
                    f"DetDist: {det['dist_to_dest']:5.1f}m | DetData: {det['total_data_mbit']:5.2f} | "
                    f"DetEE: {det['ee_mbit_per_kj']:5.2f} | DetSucc: {int(det['reached_dest'])}",
                    flush=True,
                )

    if not saved_best:
        torch.save(agent.state_dict(), save_path)

    wall_clock_s = time.time() - t_start
    history["wall_clock_s"] = round(wall_clock_s, 2)
    print(f"Finished {mode} in {wall_clock_s:.2f}s -> Saved checkpoint to {save_path}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Stage 3/4 Energy-Aware QiER-SAC-NMPC Trainer")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "uniform_sac", "proposed_qier_sac"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-jammers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--w-du", type=float, default=0.08)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--det-every", type=int, default=0)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--log-path", type=str, default=os.path.join("experiments", "proposed_train_logs.json"))
    args = parser.parse_args()

    logs_path = args.log_path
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
        all_logs[m] = train_single_sac(
            mode=m,
            num_episodes=args.episodes,
            seed=args.seed,
            save_path=args.save_path if len(modes_to_run) == 1 else None,
            num_jammers=args.num_jammers,
            max_steps=args.max_steps,
            randomize_train=args.randomize,
            w_du=args.w_du,
            det_every_ep=args.det_every if args.det_every > 0 else None,
        )

    all_logs["total_wall_clock_s"] = round(time.time() - t_total, 2)
    os.makedirs(os.path.dirname(logs_path) or ".", exist_ok=True)
    with open(logs_path, "w", encoding="utf-8") as f:
        json.dump(all_logs, f, indent=2)
    print(f"Saved training logs to {logs_path} (total wall time: {all_logs['total_wall_clock_s']:.2f}s)")


if __name__ == "__main__":
    main()
