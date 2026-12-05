"""
Module: train_residual_sac
Phase 1: Residual QiER-SAC-NMPC Trainer closing the randomized 6-jammer generalization
gap against NMPC-only while keeping all Stage 1-5 physics and checkpoints untouched.

Policy learns bounded 3D residual deviations delta_u in [-1, 1]^3 around the exact
shared geometric prior u_nom(env):
    u_total = clip(u_nom + residual_scale * delta_u, -1.0, 1.0)
with residual actor near-zero initialization, battery + prior observation dims
(obs_dim = 38 for 4 jammers, 50 for 6 jammers), O(log C) binary sum-tree QiER
with annealed IS weights, action smoothness (w_du=0.08), and residual effort
regularization (w_res=0.02).
"""
import argparse
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from controllers.geometric_prior import u_nom, build_horizon_p_ref
from agents.sac_agent import SACAgent
from agents.qier_buffer import OffPolicyQiERBuffer


SEEDS_6J_MULTI = [42, 2032, 2033]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device_arg


def combine_residual_action(
    u_prior: np.ndarray,
    delta_u: np.ndarray,
    residual_scale: float = 0.65,
) -> np.ndarray:
    """Combines geometric nominal guidance with learned SAC residual in [-1, 1]^3."""
    return np.clip(u_prior + residual_scale * delta_u, -1.0, 1.0)


def evaluate_residual_rollout(
    agent: SACAgent,
    eval_env: UAVTrajectoryEnv,
    cfg: SimConfig,
    tracker: NMPCTracker,
    seed: int,
    randomize: bool = False,
    rand_scale: float = 1.0,
    residual_scale: float = 0.65,
) -> dict:
    """Runs one deterministic residual SAC + projected NMPC rollout."""
    obs, _ = eval_env.reset(
        seed=seed,
        options={"randomize_scenario": randomize, "rand_scale": rand_scale},
    )
    tracker.reset_stats()
    done = False
    tot_rew = 0.0
    last_info = {}
    delta_norms = []

    while not done:
        delta_u = agent.get_action(obs, deterministic=True)
        delta_norms.append(float(np.linalg.norm(delta_u)))
        u_prior = u_nom(eval_env)
        u_total = combine_residual_action(u_prior, delta_u, residual_scale=residual_scale)

        p_cur = eval_env.uav.pos
        v_cur = eval_env.uav.vel
        p_ref = build_horizon_p_ref(p_cur, u_total, cfg.n_mpc, cfg.l_step)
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
        "mean_delta_norm": float(np.mean(delta_norms)) if delta_norms else 0.0,
    }


def make_residual_config(num_jammers: int, max_steps: int = 600) -> SimConfig:
    return SimConfig(
        num_jammers=num_jammers,
        max_steps=max_steps,
        w_e=0.12,
        w_ee=2.0,
        ee_norm=120.0,
        ee_data_cap_mbit=34.0,
    )


def train_residual_single(
    variant: str,
    num_jammers: int,
    num_episodes: int,
    seed: int = 42,
    save_path: str | Path = "weights/residual_qier_sac_4j.pt",
    log_path: str | Path | None = None,
    curriculum: bool = False,
    max_steps: int = 600,
    batch_size: int = 128,
    warmup_steps: int = 800,
    lr: float = 3.0e-4,
    gamma: float = 0.99,
    tau: float = 0.005,
    utd: int = 2,
    residual_scale: float = 0.65,
    w_du: float = 0.08,
    w_res: float = 0.02,
    alpha_q: float = 0.6,
    beta_start: float = 0.4,
    beta_end: float = 1.0,
    det_every_ep: int = 5,
    device: str = "auto",
) -> dict:
    """Trains one residual SAC-NMPC agent (qier or uniform) and saves best checkpoint + JSON curve."""
    assert variant in ("qier", "uniform"), f"Unknown variant: {variant}"
    use_qier = variant == "qier"
    resolved_dev = resolve_device(device)
    if resolved_dev == "cpu":
        torch.set_num_threads(min(2, os.cpu_count() or 1))

    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    set_global_seed(seed)

    cfg = make_residual_config(num_jammers=num_jammers, max_steps=max_steps)
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=True,
        enforce_battery_limit=True,
        include_prior_obs=True,
        randomize_scenario=curriculum,
        seed=seed,
    )
    eval_env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=True,
        enforce_battery_limit=True,
        include_prior_obs=True,
        randomize_scenario=False,
        seed=42,
    )

    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode="projected")
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    expected_dim = 38 if num_jammers == 4 else (50 if num_jammers == 6 else 14 + 6 * num_jammers)
    assert obs_dim == expected_dim, f"Expected obs_dim={expected_dim}, got {obs_dim}"

    agent = SACAgent(
        state_dim=obs_dim,
        action_dim=act_dim,
        hidden_dim=128,
        lr=lr,
        gamma=gamma,
        tau=tau,
        device=resolved_dev,
        residual_init=True,
    )
    # Sanity verify near-zero initial deterministic residual
    init_delta = agent.get_action(np.zeros(obs_dim, dtype=np.float32), deterministic=True)
    assert float(np.linalg.norm(init_delta)) < 0.05, f"Residual init too large: {init_delta}"

    buffer_cap = 35_000 if curriculum else 50_000
    buffer = OffPolicyQiERBuffer(
        capacity=buffer_cap,
        state_dim=obs_dim,
        action_dim=act_dim,
        alpha_q=alpha_q,
        seed=seed,
    )

    history = {
        "architecture": "residual_sac_nmpc",
        "variant": variant,
        "use_qier": use_qier,
        "num_episodes": num_episodes,
        "num_jammers": num_jammers,
        "max_steps": max_steps,
        "seed": seed,
        "device": str(agent.device),
        "obs_dim": obs_dim,
        "residual_scale": residual_scale,
        "w_du": w_du,
        "w_res": w_res,
        "curriculum": curriculum,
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
        "mean_delta_norm": [],
        "det_episodes": [],
        "det_succ_rate": [],
        "det_ee": [],
        "det_data_mbit": [],
        "best_rank": None,
        "wall_clock_s": 0.0,
        "checkpoint": str(save_file),
    }

    print("=" * 94)
    print(
        f"RESIDUAL TRAIN: {variant.upper()} | J={num_jammers} | Eps={num_episodes} | "
        f"ObsDim={obs_dim} | Dev={agent.device} | Curr={curriculum} | Seed={seed}"
    )
    print("=" * 94, flush=True)

    total_steps = 0
    best_rank = (-1, -10**9, -1e9, -1e9)  # (succ_count, -violations, ee, data)
    saved_best = False
    t_start = time.time()

    # Curriculum thresholds: 10% nominal, 15% ramp, 75% full randomization
    nom_eps = max(1, int(round(0.10 * num_episodes)))
    ramp_eps = max(1, int(round(0.15 * num_episodes)))
    ramp_end = nom_eps + ramp_eps

    for ep in range(1, num_episodes + 1):
        if curriculum:
            if ep <= nom_eps:
                ep_rand, ep_scale, ep_seed = False, 0.0, seed
            else:
                ep_rand = True
                ep_scale = min(1.0, (ep - nom_eps) / max(1, ramp_end - nom_eps))
                ep_seed = seed * 1000 + ep
        else:
            ep_rand, ep_scale, ep_seed = False, 0.0, seed

        obs, _ = env.reset(
            seed=ep_seed,
            options={"randomize_scenario": ep_rand, "rand_scale": ep_scale},
        )
        tracker.reset_stats()
        ep_reward = 0.0
        done = False
        last_info = {}
        prev_delta = None
        ep_delta_norms = []
        beta = beta_start + (beta_end - beta_start) * ((ep - 1) / max(1, num_episodes - 1))

        while not done:
            total_steps += 1
            if total_steps <= warmup_steps:
                # Sample gentle residual exploration around prior during early warmup
                delta_u = np.random.uniform(-0.5, 0.5, size=act_dim).astype(np.float64)
            else:
                delta_u = agent.get_action(obs, deterministic=False)

            u_prior = u_nom(env)
            u_total = combine_residual_action(u_prior, delta_u, residual_scale=residual_scale)
            ep_delta_norms.append(float(np.linalg.norm(delta_u)))

            p_cur = env.uav.pos
            v_cur = env.uav.vel
            p_ref = build_horizon_p_ref(p_cur, u_total, cfg.n_mpc, cfg.l_step)
            a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)

            next_obs, reward, terminated, truncated, last_info = env.step_with_acc(a_cmd)
            done = terminated or truncated

            du_sq = float(np.sum((delta_u - prev_delta) ** 2)) if prev_delta is not None else 0.0
            res_sq = float(np.sum(delta_u ** 2))
            prev_delta = delta_u.copy()
            shaped_reward = reward - w_du * du_sq - w_res * res_sq

            buffer.add(obs, delta_u, shaped_reward, next_obs, terminated)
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
        history["mean_delta_norm"].append(float(np.mean(ep_delta_norms)) if ep_delta_norms else 0.0)

        run_det = (ep % max(1, det_every_ep) == 0) or (ep == num_episodes)
        if run_det:
            if curriculum:
                val_runs = [
                    evaluate_residual_rollout(
                        agent, eval_env, cfg, tracker, seed=42, randomize=False, residual_scale=residual_scale
                    )
                ] + [
                    evaluate_residual_rollout(
                        agent, eval_env, cfg, tracker, seed=vs, randomize=True, rand_scale=1.0, residual_scale=residual_scale
                    )
                    for vs in (996, 997, 998, 999)
                ]
            else:
                val_runs = [
                    evaluate_residual_rollout(
                        agent, eval_env, cfg, tracker, seed=42, randomize=False, residual_scale=residual_scale
                    )
                ]

            succ_cnt = sum(int(r["reached_dest"]) for r in val_runs)
            succ_rate = succ_cnt / float(len(val_runs))
            mean_ee = float(np.mean([r["ee_mbit_per_kj"] for r in val_runs]))
            mean_data = float(np.mean([r["total_data_mbit"] for r in val_runs]))
            mean_dist = float(np.mean([r["dist_to_dest"] for r in val_runs]))
            tot_viols = int(sum(r["violation_count"] for r in val_runs))

            history["det_episodes"].append(ep)
            history["det_succ_rate"].append(succ_rate)
            history["det_ee"].append(mean_ee)
            history["det_data_mbit"].append(mean_data)

            # Ranked strictly by validation Success first, then Safety (-viols), then EE (Mbit/kJ)
            rank_key = (succ_cnt, -tot_viols, round(mean_ee, 6), round(mean_data, 4))
            eligible = (not curriculum) or (ep >= int(0.40 * num_episodes)) or (num_episodes <= 10)
            if eligible and rank_key > best_rank:
                best_rank = rank_key
                torch.save(agent.state_dict(), save_file)
                saved_best = True

            if ep % 10 == 0 or ep == num_episodes:
                succ10 = float(np.mean(history["success"][-10:]) * 100.0)
                ee10 = float(np.mean(history["energy_efficiency_mbit_per_kj"][-10:]))
                print(
                    f"[res-{variant}|J{num_jammers}|s{seed}] Ep {ep:03d}/{num_episodes:03d} | "
                    f"Succ10: {succ10:5.1f}% | EE10: {ee10:5.2f} | "
                    f"DetSucc: {succ_cnt}/{len(val_runs)} | DetEE: {mean_ee:5.3f} | "
                    f"DetData: {mean_data:5.2f} | DetDist: {mean_dist:5.1f}m | Viols: {tot_viols}",
                    flush=True,
                )

    if not saved_best:
        torch.save(agent.state_dict(), save_file)

    history["best_rank"] = list(best_rank)
    history["wall_clock_s"] = round(time.time() - t_start, 2)
    if log_path is not None:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
    print(f"Finished res-{variant} (J={num_jammers}, seed={seed}) in {history['wall_clock_s']:.2f}s -> {save_file}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Phase 1 Residual QiER-SAC-NMPC Trainer")
    parser.add_argument(
        "--mode",
        type=str,
        default="nominal",
        choices=["smoke", "nominal", "6j_single", "6j_multiseed"],
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="both",
        choices=["qier", "uniform", "both"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=0, help="0 uses mode default (3/150/300)")
    parser.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda:0|cuda:1")
    parser.add_argument("--out-dir", type=str, default=".", help="Root directory for weights/ and experiments/")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    weights_dir = out_root / "weights"
    exp_dir = out_root / "experiments"
    variants = ["qier", "uniform"] if args.variant == "both" else [args.variant]

    if args.mode == "smoke":
        eps = args.episodes if args.episodes > 0 else 3
        for v in variants:
            # Verify both 4-jammer (obs_dim=38) and 6-jammer (obs_dim=50) fast rollout & saving
            train_residual_single(
                variant=v,
                num_jammers=4,
                num_episodes=eps,
                seed=args.seed,
                save_path=weights_dir / f"residual_{v}_sac_4j.pt",
                log_path=exp_dir / f"residual_smoke_{v}_4j.json",
                curriculum=False,
                max_steps=60,
                warmup_steps=40,
                batch_size=32,
                utd=1,
                det_every_ep=eps,
                device=args.device,
            )
            train_residual_single(
                variant=v,
                num_jammers=6,
                num_episodes=eps,
                seed=args.seed,
                save_path=weights_dir / f"residual_{v}_sac_6j_s{args.seed}.pt",
                log_path=exp_dir / f"residual_smoke_{v}_6j.json",
                curriculum=True,
                max_steps=60,
                warmup_steps=40,
                batch_size=32,
                utd=1,
                det_every_ep=eps,
                device=args.device,
            )
    elif args.mode == "nominal":
        eps = args.episodes if args.episodes > 0 else 150
        for v in variants:
            train_residual_single(
                variant=v,
                num_jammers=4,
                num_episodes=eps,
                seed=args.seed,
                save_path=weights_dir / f"residual_{v}_sac_4j.pt",
                log_path=exp_dir / f"residual_{v}_sac_4j_s{args.seed}.json",
                curriculum=False,
                max_steps=600,
                det_every_ep=5,
                device=args.device,
            )
    elif args.mode == "6j_single":
        eps = args.episodes if args.episodes > 0 else 300
        for v in variants:
            train_residual_single(
                variant=v,
                num_jammers=6,
                num_episodes=eps,
                seed=args.seed,
                save_path=weights_dir / f"residual_{v}_sac_6j_s{args.seed}.pt",
                log_path=exp_dir / f"residual_{v}_sac_6j_s{args.seed}.json",
                curriculum=True,
                max_steps=600,
                det_every_ep=5,
                device=args.device,
            )
    elif args.mode == "6j_multiseed":
        eps = args.episodes if args.episodes > 0 else 300
        for s in SEEDS_6J_MULTI:
            for v in variants:
                train_residual_single(
                    variant=v,
                    num_jammers=6,
                    num_episodes=eps,
                    seed=s,
                    save_path=weights_dir / f"residual_{v}_sac_6j_s{s}.pt",
                    log_path=exp_dir / f"residual_{v}_sac_6j_s{s}.json",
                    curriculum=True,
                    max_steps=600,
                    det_every_ep=5,
                    device=args.device,
                )


if __name__ == "__main__":
    main()
