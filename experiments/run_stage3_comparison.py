"""
Module: experiments.run_stage3_comparison
Unified deterministic Seed-42 comparative evaluation across all 8 methods
(zero heuristics; loads trained checkpoints strictly for all learned models):
  1. Proposed (QiER-SAC-NMPC)
  2. Ablation (Energy-SAC-NMPC, Uniform)
  3. Wang et al. Repro (PPO-NMPC)
  4. NMPC-only
  5. PPO-direct
  6. PSO
  7. IBUR
  8. SPOC

Reports both projected-NMPC (<1.5 ms/step) and CasADi IPOPT latencies on the
proposed and ablation controllers, and saves full telemetry + summary metrics to
experiments/stage3_comparison_results.json.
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
from agents.sac_agent import SACAgent
from baselines.wang_baselines import (
    NMPCOnlyBaseline,
    PSOBaseline,
    SPOCBaseline,
    IBURBaseline,
)


METHOD_ORDER = [
    "Proposed (QiER-SAC-NMPC)",
    "Ablation (Energy-SAC-NMPC, Uniform)",
    "Wang et al. Repro (PPO-NMPC)",
    "NMPC-only",
    "PPO-direct",
    "PSO",
    "IBUR",
    "SPOC",
]


def _summarize_rollout(cfg: SimConfig, env: UAVTrajectoryEnv, acc_list: list, compute_times_ms: list, last_info: dict, telemetry: dict) -> dict:
    acc_arr = np.asarray(acc_list[1:], dtype=np.float64)
    acc_norms = np.linalg.norm(acc_arr, axis=1) if len(acc_arr) > 0 else np.zeros(1)
    if len(acc_arr) >= 2:
        jerks = np.diff(acc_arr, axis=0) / cfg.dt
        rms_jerk = float(np.sqrt(np.mean(np.sum(jerks ** 2, axis=1))))
    else:
        rms_jerk = 0.0

    tot_data = float(last_info.get("total_data_mbit", 0.0))
    tot_energy_kj = float(last_info.get("total_energy_kj", 0.0))

    return {
        "mission_success_pct": 100.0 if last_info.get("reached_dest", False) else 0.0,
        "reached_dest": bool(last_info.get("reached_dest", False)),
        "final_dist_m": float(last_info.get("dist_to_dest", 0.0)),
        "total_data_mbit": tot_data,
        "e_poly_m": float(last_info.get("e_poly_mean", 0.0)),
        "flight_distance_m": float(last_info.get("flight_distance_m", 0.0)),
        "mission_time_s": float(last_info.get("step", 0)) * cfg.dt,
        "steps": int(last_info.get("step", 0)),
        "avg_compute_ms": float(np.mean(compute_times_ms)) if compute_times_ms else 0.0,
        "avg_acceleration_mps2": float(np.mean(acc_norms)),
        "rms_jerk_mps3": rms_jerk,
        "constraint_violations": int(last_info.get("violation_count", 0)),
        "total_energy_kj": tot_energy_kj,
        "energy_efficiency_mbit_per_kj": tot_data / max(1e-6, tot_energy_kj),
    }


def _run_sac_rollout(checkpoint: str, solver_mode: str, seed: int = 42) -> tuple[dict, dict]:
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Missing SAC checkpoint: {checkpoint}")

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
    obs, _ = env.reset(seed=seed)

    obs_dim = env.observation_space.shape[0]
    agent = SACAgent(state_dim=obs_dim, action_dim=3, hidden_dim=128)
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    agent.eval()

    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode=solver_mode)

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
        t0 = time.perf_counter()
        u_sac = agent.get_action(obs, deterministic=True)
        p_cur = env.uav.pos
        v_cur = env.uav.vel
        p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
        p_ref[:, 0] = p_cur
        for k in range(1, cfg.n_mpc + 1):
            p_ref[:, k] = p_cur + k * cfg.l_step * u_sac
        a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        compute_times_ms.append(float(compute_ms))

        obs, _, term, trunc, last_info = env.step_with_acc(a_cmd)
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
    summary = _summarize_rollout(cfg, env, acc_list, compute_times_ms, last_info, telemetry)
    return summary, telemetry


def _run_ppo_nmpc_rollout(checkpoint: str, solver_mode: str, seed: int = 42) -> tuple[dict, dict]:
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Missing PPO checkpoint: {checkpoint}")

    cfg = SimConfig(num_jammers=4, w_e=0.0)
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=False,
        enforce_battery_limit=False,
        randomize_scenario=False,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)

    obs_dim = env.observation_space.shape[0]
    agent = ActorCritic(state_dim=obs_dim, action_dim=3, hidden1=128, hidden2=64)
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    agent.eval()

    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode=solver_mode)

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
        compute_times_ms.append(float(compute_ms))

        obs, _, term, trunc, last_info = env.step_with_acc(a_cmd)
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
    summary = _summarize_rollout(cfg, env, acc_list, compute_times_ms, last_info, telemetry)
    return summary, telemetry


def _run_competitor_rollout(competitor, cfg: SimConfig, seed: int = 42) -> tuple[dict, dict]:
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=False,
        enforce_battery_limit=False,
        randomize_scenario=False,
        seed=seed,
    )
    env.reset(seed=seed)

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
        a_cmd, compute_ms = competitor.select_acceleration(env)
        compute_times_ms.append(float(compute_ms))
        _, _, term, trunc, last_info = env.step_with_acc(a_cmd)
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
    summary = _summarize_rollout(cfg, env, acc_list, compute_times_ms, last_info, telemetry)
    return summary, telemetry


def run_stage3_comparison(seed: int = 42, out_path: str = "experiments/stage3_comparison_results.json") -> dict:
    from experiments.run_stage2_baseline import evaluate_baseline_method

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cfg = SimConfig(num_jammers=4)
    results = {
        "seed": seed,
        "solver_parity": "projected (all NMPC controllers) + matched casadi cross-check",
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
            "battery_capacity_j": cfg.battery_capacity_j,
        },
        "methods": {},
    }

    sac_specs = {
        "Proposed (QiER-SAC-NMPC)": "weights/proposed_qier_sac_nmpc.pt",
        "Ablation (Energy-SAC-NMPC, Uniform)": "weights/ablation_energy_sac_uniform.pt",
    }
    baseline_map = {
        "PPO-direct": "PPO-direct",
        "PSO": "PSO",
        "IBUR": "IBUR",
        "SPOC": "SPOC",
    }

    print("=" * 116)
    print(f"STAGE 4 FAIR-PARITY 8-METHOD COMPARISON (Seed {seed}, 4 Moving Predictive Jammers, solver_mode='projected')")
    print("=" * 116)

    for m_name in METHOD_ORDER:
        if m_name in sac_specs:
            ckpt = sac_specs[m_name]
            summary, telemetry = _run_sac_rollout(ckpt, solver_mode="projected", seed=seed)
            summary_casadi, _ = _run_sac_rollout(ckpt, solver_mode="casadi", seed=seed)
            summary["casadi_avg_compute_ms"] = round(summary_casadi["avg_compute_ms"], 3)
            summary["casadi_success_pct"] = summary_casadi["mission_success_pct"]
            summary["casadi_total_data_mbit"] = round(summary_casadi["total_data_mbit"], 3)
            summary["casadi_ee_mbit_per_kj"] = round(summary_casadi["energy_efficiency_mbit_per_kj"], 3)
            results["methods"][m_name] = {
                "method": m_name,
                "seed": seed,
                "summary": summary,
                "telemetry": telemetry,
            }
        elif m_name == "Wang et al. Repro (PPO-NMPC)":
            ckpt = "weights/baseline_wang_ppo_nmpc.pt"
            summary, telemetry = _run_ppo_nmpc_rollout(ckpt, solver_mode="projected", seed=seed)
            summary_casadi, _ = _run_ppo_nmpc_rollout(ckpt, solver_mode="casadi", seed=seed)
            summary["casadi_avg_compute_ms"] = round(summary_casadi["avg_compute_ms"], 3)
            summary["casadi_success_pct"] = summary_casadi["mission_success_pct"]
            summary["casadi_total_data_mbit"] = round(summary_casadi["total_data_mbit"], 3)
            summary["casadi_ee_mbit_per_kj"] = round(summary_casadi["energy_efficiency_mbit_per_kj"], 3)
            results["methods"][m_name] = {
                "method": m_name,
                "seed": seed,
                "summary": summary,
                "telemetry": telemetry,
            }
        elif m_name == "NMPC-only":
            comp = NMPCOnlyBaseline(cfg=SimConfig(num_jammers=4, w_e=0.0), seed=seed, solver_mode="projected")
            summary, telemetry = _run_competitor_rollout(comp, cfg=SimConfig(num_jammers=4, w_e=0.0), seed=seed)
            results["methods"][m_name] = {
                "method": m_name,
                "seed": seed,
                "summary": summary,
                "telemetry": telemetry,
            }
        else:
            b_res = evaluate_baseline_method(baseline_map[m_name], seed=seed)
            b_res["method"] = m_name
            results["methods"][m_name] = b_res

        s = results["methods"][m_name]["summary"]
        casadi_note = (
            f" (CasADi: {s['casadi_avg_compute_ms']:.2f}ms, EE={s['casadi_ee_mbit_per_kj']:.3f})"
            if "casadi_avg_compute_ms" in s
            else ""
        )
        print(
            f"{m_name:<35s} | Succ:{s['mission_success_pct']:5.1f}% | "
            f"Data:{s['total_data_mbit']:6.2f} | E:{s['total_energy_kj']:5.2f}kJ | "
            f"EE:{s['energy_efficiency_mbit_per_kj']:5.3f} | Jerk:{s['rms_jerk_mps3']:5.2f} | "
            f"Time:{s['mission_time_s']:5.1f}s | CPU:{s['avg_compute_ms']:5.2f}ms{casadi_note} | "
            f"Viol:{s['constraint_violations']:3d}"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Stage 3/4 comparison results to {out_path}")
    return results


if __name__ == "__main__":
    run_stage3_comparison(seed=42)
