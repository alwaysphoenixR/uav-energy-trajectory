"""
Module: train_baseline_ppo
Stage 2 Exact Baseline Reproduction Trainer for Wang et al. (IEEE IoT J., 2026)
on the nominal Seed-42 four-jammer scenario (w_e = 0.0, no battery obs/limit):
  1. baseline_wang_ppo_nmpc -> Hierarchical PPO + NMPCTracker (weights/baseline_wang_ppo_nmpc.pt)
  2. baseline_ppo_direct    -> End-to-end PPO without NMPC   (weights/baseline_ppo_direct.pt)

Logs per-episode metrics and wall-clock time to experiments/baseline_train_logs.json.
"""
import argparse
import json
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from agents.ppo_agent import ActorCritic
from agents.qier_buffer import QuantumInspiredBuffer


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_deterministic(
    agent: ActorCritic,
    eval_env: UAVTrajectoryEnv,
    cfg: SimConfig,
    tracker: NMPCTracker | None,
    use_nmpc: bool,
    seed: int,
    randomize: bool = False,
    rand_scale: float = 1.0,
) -> dict:
    obs, _ = eval_env.reset(
        seed=seed,
        options={"randomize_scenario": randomize, "rand_scale": rand_scale},
    )
    done = False
    tot_rew = 0.0
    last_info = {}
    n_mpc = cfg.n_mpc

    while not done:
        u_ppo, _, _ = agent.get_action(obs, deterministic=True)
        if use_nmpc and tracker is not None:
            p_cur = eval_env.uav.pos
            v_cur = eval_env.uav.vel
            p_ref = np.zeros((3, n_mpc + 1), dtype=np.float64)
            p_ref[:, 0] = p_cur
            for k in range(1, n_mpc + 1):
                p_ref[:, k] = p_cur + k * cfg.l_step * u_ppo
            a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
            obs, rew, term, trunc, last_info = eval_env.step_with_acc(a_cmd)
        else:
            obs, rew, term, trunc, last_info = eval_env.step(u_ppo)
        tot_rew += rew
        done = term or trunc

    return {
        "reward": float(tot_rew),
        "reached_dest": bool(last_info.get("reached_dest", False)),
        "dist_to_dest": float(last_info.get("dist_to_dest", 0.0)),
        "total_data_mbit": float(last_info.get("total_data_mbit", 0.0)),
        "total_energy_kj": float(last_info.get("total_energy_kj", 0.0)),
        "violation_count": int(last_info.get("violation_count", 0)),
        "steps": int(last_info.get("step", 0)),
    }


def train_single_baseline(
    mode: str,
    num_episodes: int = 100,
    seed: int = 42,
    save_dir: str = "weights",
    save_path: str | None = None,
    num_jammers: int = 4,
    max_steps: int = 600,
    solver_mode: str = "casadi",
    randomize_train: bool = False,
    curriculum: bool = False,
    det_every_ep: int | None = None,
) -> dict:
    assert mode in ("ppo_nmpc", "ppo_direct"), f"Unknown baseline mode: {mode}"
    torch.set_num_threads(1)
    use_nmpc = mode == "ppo_nmpc"
    if save_path is None:
        if num_jammers == 4:
            save_path = os.path.join(
                save_dir,
                "baseline_wang_ppo_nmpc.pt" if use_nmpc else "baseline_ppo_direct.pt",
            )
        else:
            save_path = os.path.join(
                save_dir,
                f"wang_ppo_nmpc_{num_jammers}j.pt" if use_nmpc else f"ppo_direct_{num_jammers}j.pt",
            )
    os.makedirs(os.path.dirname(save_path) or save_dir, exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    set_global_seed(seed)

    # Exact Wang et al. Table VI baseline configuration: w_e = 0.0, no battery obs
    cfg = SimConfig(num_jammers=num_jammers, max_steps=max_steps, w_e=0.0)
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=False,
        enforce_battery_limit=False,
        randomize_scenario=randomize_train,
        seed=seed,
    )
    eval_env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=False,
        enforce_battery_limit=False,
        randomize_scenario=False,
        seed=42,
    )

    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode=solver_mode) if use_nmpc else None
    obs_dim = env.observation_space.shape[0]  # 33 for M=4, 45 for M=6 jammers
    act_dim = env.action_space.shape[0]       # 3

    agent = ActorCritic(state_dim=obs_dim, action_dim=act_dim, hidden1=128, hidden2=64)

    # Separate Actor (lr=3e-4) and Critic (lr=1e-3) parameter groups matching Wang et al. Table II
    lr_actor = 3.0e-4
    lr_critic = 1.0e-3
    optimizer = torch.optim.Adam(
        [
            {"params": agent.actor_parameters(), "lr": lr_actor},
            {"params": agent.critic_parameters(), "lr": lr_critic},
        ]
    )

    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    k_opt = 10
    batch_size = 64
    entropy_coef = 0.01
    val_loss_coef = 0.5
    max_grad_norm = 0.5

    update_every_episodes = 2
    buffer = QuantumInspiredBuffer(
        capacity=update_every_episodes * cfg.max_steps,
        state_dim=obs_dim,
        action_dim=act_dim,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    history = {
        "mode": mode,
        "use_nmpc": use_nmpc,
        "num_episodes": num_episodes,
        "num_jammers": num_jammers,
        "max_steps": max_steps,
        "seed": seed,
        "obs_dim": obs_dim,
        "episodes": [],
        "timesteps": [],
        "episode_rewards": [],
        "collected_data_mbit": [],
        "mission_time_s": [],
        "energy_kj": [],
        "energy_efficiency_mbit_per_kj": [],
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

    print("=" * 84)
    print(f"BASELINE TRAINING: {mode} | J={num_jammers} | Eps={num_episodes} | NMPC={use_nmpc} ({solver_mode}) | Seed={seed}")
    print("=" * 84, flush=True)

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
        if (ep - 1) % update_every_episodes == 0:
            buffer.reset()

        ep_reward = 0.0
        done = False
        last_info = {}
        ep_terminated = False

        while not done:
            total_steps += 1
            action_u, log_prob, value = agent.get_action(obs, deterministic=False)

            if use_nmpc and tracker is not None:
                p_cur = env.uav.pos
                v_cur = env.uav.vel
                p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
                p_ref[:, 0] = p_cur
                for k in range(1, cfg.n_mpc + 1):
                    p_ref[:, k] = p_cur + k * cfg.l_step * action_u
                a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
                next_obs, reward, terminated, truncated, last_info = env.step_with_acc(a_cmd)
            else:
                next_obs, reward, terminated, truncated, last_info = env.step(action_u)

            done = terminated or truncated
            ep_terminated = terminated
            # Store true termination flag (NOT truncated) so GAE bootstraps across max_steps
            buffer.store(obs, action_u, reward, value, log_prob, terminated)
            obs = next_obs
            ep_reward += reward

        last_val = 0.0 if ep_terminated else agent.get_action(obs, deterministic=True)[2]
        buffer.finish_path(last_val=last_val)

        if ep % update_every_episodes == 0 or ep == num_episodes:
            # Gentle linear learning rate schedule (maintains exploratory momentum across curriculum)
            frac = max(0.35, 1.0 - 0.65 * (ep - 1.0) / max(1, num_episodes))
            optimizer.param_groups[0]["lr"] = lr_actor * frac
            optimizer.param_groups[1]["lr"] = lr_critic * frac

            # K_opt=10 uniform PPO epochs (exact baseline without QiER)
            for _ in range(k_opt):
                epoch_kls = []
                for batch in buffer.get_batches(batch_size=batch_size, use_quantum=False):
                    b_states = batch["states"]
                    b_actions = batch["actions"]
                    b_returns = batch["returns"]
                    b_advs = batch["advantages"]
                    b_old_lp = batch["log_probs"]

                    new_lp, vals_pred, entropy = agent.evaluate(b_states, b_actions)
                    log_ratio = new_lp - b_old_lp
                    ratios = torch.exp(log_ratio)
                    with torch.no_grad():
                        approx_kl = ((ratios - 1.0) - log_ratio).mean().item()
                        epoch_kls.append(approx_kl)

                    surr1 = ratios * b_advs
                    surr2 = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * b_advs
                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = 0.5 * ((vals_pred - b_returns) ** 2).mean()
                    entropy_loss = -entropy_coef * entropy.mean()

                    loss = actor_loss + val_loss_coef * critic_loss + entropy_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    optimizer.step()

                if epoch_kls and (sum(epoch_kls) / len(epoch_kls)) > 0.025:
                    break

        reached = bool(last_info.get("reached_dest", False))
        ep_data = float(last_info.get("total_data_mbit", 0.0))
        ep_time = float(last_info.get("step", 0)) * cfg.dt
        ep_energy = float(last_info.get("total_energy_kj", 0.0))
        ep_ee = ep_data / max(1e-6, ep_energy)
        ep_dist = float(last_info.get("dist_to_dest", 0.0))
        ep_viol = int(last_info.get("violation_count", 0))

        history["episodes"].append(ep)
        history["timesteps"].append(int(total_steps))
        history["episode_rewards"].append(float(ep_reward))
        history["collected_data_mbit"].append(ep_data)
        history["mission_time_s"].append(ep_time)
        history["energy_kj"].append(ep_energy)
        history["energy_efficiency_mbit_per_kj"].append(ep_ee)
        history["success"].append(1 if reached else 0)
        history["final_dist_m"].append(ep_dist)
        history["violations"].append(ep_viol)

        # Deterministic checkpointing & multi-seed logging
        if det_every_ep is not None and det_every_ep >= 1:
            run_det = (ep % det_every_ep == 0) or (ep == num_episodes)
        else:
            run_det = (ep % 4 == 0 and ep >= 20) or (ep % 10 == 0) or (ep == num_episodes)

        if run_det:
            det_nom = evaluate_deterministic(agent, eval_env, cfg, tracker, use_nmpc, seed=42, randomize=False)
            if curriculum or randomize_train:
                val_runs = [det_nom] + [
                    evaluate_deterministic(agent, eval_env, cfg, tracker, use_nmpc, seed=vs, randomize=True, rand_scale=1.0)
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
                    "violation_count": sum(r["violation_count"] for r in val_runs),
                    "steps": int(np.mean([r["steps"] for r in val_runs])),
                }
            else:
                det = det_nom
                det["val_succ_count"] = 1 if det_nom["reached_dest"] else 0
                det["val_succ_rate"] = 1.0 if det_nom["reached_dest"] else 0.0

            det_ee = det["total_data_mbit"] / max(1e-6, det["total_energy_kj"])
            history["det_episodes"].append(ep)
            history["det_ee"].append(float(det_ee))
            history["det_data_mbit"].append(float(det["total_data_mbit"]))
            history["det_success"].append(det["val_succ_rate"])

            det_score = (
                400.0 * det["val_succ_count"]
                - 5.0 * det["violation_count"]
                - det["dist_to_dest"]
                + 2.0 * min(det["total_data_mbit"], cfg.r_required_mbit)
                + 0.2 * det["reward"]
                - 0.05 * det["steps"]
            )
            eligible = (not curriculum) or (ep >= int(0.55 * num_episodes))
            if eligible and det_score > best_det_score:
                best_det_score = det_score
                torch.save(agent.state_dict(), save_path)
                saved_best = True

            if ep % 10 == 0 or ep == num_episodes:
                avg_r10 = float(np.mean(history["episode_rewards"][-10:]))
                succ10 = float(np.mean(history["success"][-10:]) * 100.0)
                print(
                    f"[{mode}|s{seed}] Ep {ep:03d}/{num_episodes:03d} | Rew10: {avg_r10:6.2f} | "
                    f"Succ10: {succ10:5.1f}% | DetDist: {det['dist_to_dest']:6.1f}m | "
                    f"DetData: {det['total_data_mbit']:5.2f} | DetEE: {det_ee:5.2f} | DetSucc: {int(det['reached_dest'])}",
                    flush=True,
                )

    if not saved_best:
        torch.save(agent.state_dict(), save_path)

    wall_clock_s = time.time() - t_start
    history["wall_clock_s"] = round(wall_clock_s, 2)
    print(f"Finished {mode} in {wall_clock_s:.2f}s -> Saved checkpoint to {save_path}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Wang et al. Baseline PPO Trainer")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "ppo_nmpc", "ppo_direct"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logs_path = os.path.join("experiments", "baseline_train_logs.json")
    all_logs = {}
    if os.path.exists(logs_path):
        try:
            with open(logs_path, "r", encoding="utf-8") as f:
                all_logs = json.load(f)
        except Exception:
            all_logs = {}

    modes_to_run = ["ppo_nmpc", "ppo_direct"] if args.mode == "all" else [args.mode]
    t_total = time.time()
    for m in modes_to_run:
        all_logs[m] = train_single_baseline(mode=m, num_episodes=args.episodes, seed=args.seed)

    total_wall = round(time.time() - t_total, 2)
    all_logs["total_wall_clock_s"] = total_wall
    with open(logs_path, "w", encoding="utf-8") as f:
        json.dump(all_logs, f, indent=2)
    print(f"Saved training logs to {logs_path} (total wall time: {total_wall:.2f}s)")


if __name__ == "__main__":
    main()
