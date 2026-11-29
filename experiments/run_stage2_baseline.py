"""
Module: experiments.run_stage2_baseline
Deterministic Seed-42 comparative evaluation of all 6 Stage 2 baseline methods
matching Wang et al. (IEEE IoT J., 2026) Table VII + Zeng et al. rotary-wing
propulsion energy metrics:
  1. DRL-NMPC (Wang et al. Repro) -> weights/baseline_wang_ppo_nmpc.pt + NMPCTracker
  2. NMPC-only
  3. PPO-direct                   -> weights/baseline_ppo_direct.pt (NO NMPC)
  4. PSO
  5. IBUR
  6. SPOC

Saves full per-step telemetry and summary metrics to experiments/baseline_results.json.
"""
import json
import os
import time
import numpy as np
import torch

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from agents.ppo_agent import ActorCritic
from baselines.wang_baselines import (
    NMPCOnlyBaseline,
    PSOBaseline,
    SPOCBaseline,
    IBURBaseline,
)


METHOD_ORDER = [
    "DRL-NMPC (Wang et al. Repro)",
    "NMPC-only",
    "PPO-direct",
    "PSO",
    "IBUR",
    "SPOC",
]


def evaluate_baseline_method(method_name: str, seed: int = 42) -> dict:
    cfg = SimConfig(num_jammers=4, w_e=0.0)
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=False,
        enforce_battery_limit=False,
        randomize_scenario=False,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)

    tracker = None
    agent = None
    competitor = None

    if method_name == "DRL-NMPC (Wang et al. Repro)":
        ckpt = "weights/baseline_wang_ppo_nmpc.pt"
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing trained checkpoint: {ckpt}")
        agent = ActorCritic(state_dim=env.observation_space.shape[0], action_dim=3, hidden1=128, hidden2=64)
        agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        agent.eval()
        tracker = NMPCTracker(NMPCParams.from_sim_config(cfg))
    elif method_name == "PPO-direct":
        ckpt = "weights/baseline_ppo_direct.pt"
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing trained checkpoint: {ckpt}")
        agent = ActorCritic(state_dim=env.observation_space.shape[0], action_dim=3, hidden1=128, hidden2=64)
        agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        agent.eval()
    elif method_name == "NMPC-only":
        competitor = NMPCOnlyBaseline(cfg=cfg, seed=seed)
    elif method_name == "PSO":
        competitor = PSOBaseline(cfg=cfg, seed=seed)
    elif method_name == "IBUR":
        competitor = IBURBaseline(cfg=cfg, seed=seed)
    elif method_name == "SPOC":
        competitor = SPOCBaseline(cfg=cfg, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method_name}")

    compute_times_ms = []
    t_list = [0.0]
    pos_list = [env.uav.pos.tolist()]
    vel_list = [env.uav.vel.tolist()]
    acc_list = [np.zeros(3, dtype=np.float64).tolist()]
    data_cum_list = [0.0]
    power_w_list = [cfg.p_hover]
    energy_cum_kj_list = [0.0]
    sinr_db_list = [0.0]
    jammer_trajs = [[env.jammer_fleet.positions[m].tolist()] for m in range(cfg.num_jammers)]

    done = False
    last_info = {}
    while not done:
        if method_name == "DRL-NMPC (Wang et al. Repro)":
            t0 = time.perf_counter()
            u_ppo, _, _ = agent.get_action(obs, deterministic=True)
            p_cur = env.uav.pos
            v_cur = env.uav.vel
            p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
            p_ref[:, 0] = p_cur
            for k in range(1, cfg.n_mpc + 1):
                p_ref[:, k] = p_cur + k * cfg.l_step * u_ppo
            a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
            compute_ms = (time.perf_counter() - t0) * 1000.0
            obs, _, term, trunc, last_info = env.step_with_acc(a_cmd)
        elif method_name == "PPO-direct":
            t0 = time.perf_counter()
            u_ppo, _, _ = agent.get_action(obs, deterministic=True)
            compute_ms = (time.perf_counter() - t0) * 1000.0
            obs, _, term, trunc, last_info = env.step(u_ppo)
        else:
            a_cmd, compute_ms = competitor.select_acceleration(env)
            obs, _, term, trunc, last_info = env.step_with_acc(a_cmd)

        compute_times_ms.append(float(compute_ms))
        step_idx = int(last_info["step"])
        t_list.append(round(step_idx * cfg.dt, 4))
        pos_list.append(last_info["pos"].tolist())
        vel_list.append(last_info["vel"].tolist())
        acc_list.append(last_info["acc"].tolist())
        data_cum_list.append(float(last_info["total_data_mbit"]))
        power_w_list.append(float(last_info["power_w"]))
        energy_cum_kj_list.append(float(last_info["total_energy_kj"]))
        sinr_db_list.append(float(last_info["sinr_db"]))
        for m in range(cfg.num_jammers):
            jammer_trajs[m].append(env.jammer_fleet.positions[m].tolist())

        done = term or trunc

    acc_arr = np.asarray(acc_list[1:], dtype=np.float64)
    acc_norms = np.linalg.norm(acc_arr, axis=1) if len(acc_arr) > 0 else np.zeros(1)
    if len(acc_arr) >= 2:
        jerks = np.diff(acc_arr, axis=0) / cfg.dt
        rms_jerk = float(np.sqrt(np.mean(np.sum(jerks ** 2, axis=1))))
    else:
        rms_jerk = 0.0

    total_data_mbit = float(last_info.get("total_data_mbit", 0.0))
    total_energy_kj = float(last_info.get("total_energy_kj", 0.0))
    ee_mbit_per_kj = total_data_mbit / max(1e-6, total_energy_kj)

    summary = {
        "mission_success_pct": 100.0 if last_info.get("reached_dest", False) else 0.0,
        "reached_dest": bool(last_info.get("reached_dest", False)),
        "final_dist_m": float(last_info.get("dist_to_dest", 0.0)),
        "total_data_mbit": total_data_mbit,
        "e_poly_m": float(last_info.get("e_poly_mean", 0.0)),
        "flight_distance_m": float(last_info.get("flight_distance_m", 0.0)),
        "mission_time_s": float(last_info.get("step", 0)) * cfg.dt,
        "steps": int(last_info.get("step", 0)),
        "avg_compute_ms": float(np.mean(compute_times_ms)) if compute_times_ms else 0.0,
        "avg_acceleration_mps2": float(np.mean(acc_norms)),
        "rms_jerk_mps3": rms_jerk,
        "constraint_violations": int(last_info.get("violation_count", 0)),
        "total_energy_kj": total_energy_kj,
        "energy_efficiency_mbit_per_kj": ee_mbit_per_kj,
    }

    telemetry = {
        "t": t_list,
        "pos": pos_list,
        "vel": vel_list,
        "acc": acc_list,
        "data_cum_mbit": data_cum_list,
        "power_w": power_w_list,
        "energy_cum_kj": energy_cum_kj_list,
        "sinr_db": sinr_db_list,
        "jammer_trajectories": jammer_trajs,
        "jammer_final_positions": env.jammer_fleet.positions.tolist(),
        "jammer_final_beams": env.jammer_fleet.beams.tolist(),
    }

    return {
        "method": method_name,
        "seed": seed,
        "summary": summary,
        "telemetry": telemetry,
    }


def run_all_stage2_baselines(seed: int = 42, out_path: str = "experiments/baseline_results.json") -> dict:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cfg = SimConfig(num_jammers=4, w_e=0.0)
    results = {
        "seed": seed,
        "config": {
            "p_start": list(cfg.p_start),
            "p_dest": list(cfg.p_dest),
            "p_iot": list(cfg.p_iot),
            "v_max": cfg.v_max,
            "a_max": cfg.a_max,
            "z_min": cfg.z_min,
            "z_max": cfg.z_max,
            "r_required_mbit": cfg.r_required_mbit,
            "dest_tol": cfg.dest_tol,
            "dt": cfg.dt,
            "max_steps": cfg.max_steps,
            "num_jammers": cfg.num_jammers,
            "theta_th_deg": cfg.theta_th_deg,
        },
        "methods": {},
    }

    print("=" * 100)
    print(f"STAGE 2 BASELINE REPRODUCTION (Seed {seed}, {cfg.num_jammers} Predictive Jammers)")
    print("=" * 100)

    for m_name in METHOD_ORDER:
        res = evaluate_baseline_method(m_name, seed=seed)
        results["methods"][m_name] = res
        s = res["summary"]
        print(
            f"{m_name:<30s} | Succ: {s['mission_success_pct']:5.1f}% | "
            f"Data: {s['total_data_mbit']:6.2f} Mbit | E_poly: {s['e_poly_m']:5.2f} m | "
            f"Dist: {s['flight_distance_m']:7.1f} m | Time: {s['mission_time_s']:5.1f} s | "
            f"CPU: {s['avg_compute_ms']:5.2f} ms | Viol: {s['constraint_violations']:3d} | "
            f"E: {s['total_energy_kj']:5.2f} kJ"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full baseline reproduction telemetry to {out_path}")
    return results


if __name__ == "__main__":
    run_all_stage2_baselines(seed=42)
