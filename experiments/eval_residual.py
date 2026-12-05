"""
Module: experiments.eval_residual
Evaluates trained Phase-1 Residual SAC-NMPC checkpoints on:
  (a) Nominal 4-jammer Seed 42 (fair projected NMPC parity) vs Stage 3 baselines
  (b) Exact 30 paired randomized 6-jammer scenarios (Seeds 500-529) vs Stage 4 baselines
      with Mean +- 95% Student-t CI, Holm-Bonferroni paired t-tests, and cross-seed
      aggregation across all available residual_qier_sac_6j_s*.pt / residual_uniform_sac_6j_s*.pt.
"""
import argparse
import json
import re
import time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from controllers.geometric_prior import u_nom, build_horizon_p_ref
from baselines.wang_baselines import NMPCOnlyBaseline
from agents.sac_agent import SACAgent
from train_residual_sac import (
    make_residual_config,
    combine_gated_action,
)


def _combine_additive_action(u_prior: np.ndarray, delta_u: np.ndarray, residual_scale: float = 0.55) -> np.ndarray:
    return np.clip(u_prior + residual_scale * delta_u, -1.0, 1.0)


SCENARIO_SEEDS_30 = list(range(500, 530))


def _compute_rms_jerk(acc_list: list[np.ndarray], dt: float) -> float:
    if len(acc_list) < 2:
        return 0.0
    acc_arr = np.asarray(acc_list, dtype=np.float64)
    jerks = np.diff(acc_arr, axis=0) / dt
    return float(np.sqrt(np.mean(np.sum(jerks ** 2, axis=1))))


def _mean_ci95(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and sd_v > 0.0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_v = t_crit * sd_v / np.sqrt(n)
    else:
        ci_v = 0.0
    return {"mean": mean_v, "sd": sd_v, "ci95": float(ci_v)}


def _holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    prev_max = 0.0
    for idx, (k, p_raw) in enumerate(items):
        val = min(1.0, (m - idx) * float(p_raw))
        val = max(prev_max, val)
        prev_max = val
        adjusted[k] = float(val)
    return adjusted


def _fmt_p(p_val: float) -> str:
    if p_val < 1.0e-4:
        return "<1e-4"
    if p_val < 1.0e-3:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def load_residual_checkpoint(
    ckpt_path: Path,
    default_obs_dim: int,
    default_residual_scale: float = 0.55,
    device: str = "cpu",
) -> tuple[SACAgent, str, float, dict]:
    """
    Loads both 4D confidence-gated checkpoints ('gated_convex') and legacy 3D
    additive residual checkpoints seamlessly, auto-detecting action_dim and control_mode.
    """
    raw = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw:
        state_dict = raw["state_dict"]
        ckpt_cfg = dict(raw.get("config", {}))
    else:
        state_dict = raw
        ckpt_cfg = {}

    obs_dim = int(ckpt_cfg.get("obs_dim", state_dict["actor.net.0.weight"].shape[1] if "actor.net.0.weight" in state_dict else default_obs_dim))
    hidden_dim = int(ckpt_cfg.get("hidden_dim", 128))
    action_dim = int(ckpt_cfg.get("action_dim", state_dict["actor.mean_head.bias"].shape[0] if "actor.mean_head.bias" in state_dict else 4))
    control_mode = str(ckpt_cfg.get("control_mode", "gated_convex" if action_dim == 4 else "additive"))
    residual_scale = float(ckpt_cfg.get("residual_scale", default_residual_scale))
    init_log_std = float(ckpt_cfg.get("init_log_std", -1.5))

    agent = SACAgent(
        state_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        device=device,
        residual_init=True,
        init_log_std=init_log_std,
    )
    agent.load_state_dict(state_dict)
    agent.eval()
    return agent, control_mode, residual_scale, ckpt_cfg


def rollout_residual_checkpoint(
    ckpt_path: Path,
    num_jammers: int,
    scen_seed: int,
    randomize: bool,
    max_steps: int = 600,
    default_residual_scale: float = 0.55,
    device: str = "cpu",
) -> dict:
    cfg = make_residual_config(num_jammers=num_jammers, max_steps=max_steps)
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=True,
        enforce_battery_limit=True,
        include_prior_obs=True,
        randomize_scenario=randomize,
        seed=scen_seed,
    )
    obs, _ = env.reset(seed=scen_seed, options={"randomize_scenario": randomize})
    env_obs_dim = int(env.observation_space.shape[0])

    agent, control_mode, residual_scale, _ = load_residual_checkpoint(
        ckpt_path=ckpt_path,
        default_obs_dim=env_obs_dim,
        default_residual_scale=default_residual_scale,
        device=device,
    )
    assert agent.state_dict()["actor.net.0.weight"].shape[1] == env_obs_dim, (
        f"Checkpoint obs_dim mismatch vs env ({env_obs_dim})"
    )

    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode="projected")
    compute_ms_list = []
    acc_list = []
    betas = []
    done = False
    last_info = {}

    while not done:
        t0 = time.perf_counter()
        act = agent.get_action(obs, deterministic=True)
        if control_mode == "gated_convex" and len(act) == 4:
            u_total, gate_b, _ = combine_gated_action(u_nom(env), act)
            betas.append(gate_b)
        else:
            u_total = _combine_additive_action(u_nom(env), act[:3], residual_scale=residual_scale)
        p_cur = env.uav.pos
        v_cur = env.uav.vel
        p_ref = build_horizon_p_ref(p_cur, u_total, cfg.n_mpc, cfg.l_step)
        a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
        compute_ms_list.append((time.perf_counter() - t0) * 1000.0)

        obs, _, term, trunc, last_info = env.step_with_acc(a_cmd)
        acc_list.append(last_info["acc"])
        done = term or trunc

    tot_data = float(last_info.get("total_data_mbit", 0.0))
    tot_energy = float(last_info.get("total_energy_kj", 0.0))
    avg_acc = float(np.mean(np.linalg.norm(np.asarray(acc_list, dtype=np.float64), axis=1))) if acc_list else 0.0
    return {
        "scenario_seed": scen_seed,
        "success_pct": 100.0 if last_info.get("reached_dest", False) else 0.0,
        "total_data_mbit": tot_data,
        "total_energy_kj": tot_energy,
        "ee_mbit_per_kj": tot_data / max(1e-6, tot_energy),
        "e_poly_m": float(last_info.get("e_poly_mean", 0.0)),
        "flight_distance_m": float(last_info.get("flight_distance_m", 0.0)),
        "mission_time_s": float(last_info.get("step", 0)) * cfg.dt,
        "avg_acc_mps2": avg_acc,
        "rms_jerk_mps3": _compute_rms_jerk(acc_list, cfg.dt),
        "constraint_violations": int(last_info.get("violation_count", 0)),
        "avg_compute_ms": float(np.mean(compute_ms_list)) if compute_ms_list else 0.0,
        "mean_beta": float(np.mean(betas)) if betas else 0.0,
    }


def rollout_nmpc_only_v4(
    num_jammers: int,
    scen_seed: int,
    randomize: bool,
    max_steps: int = 600,
) -> dict:
    """Runs live NMPC-only baseline under the current v4 a_z-priority safety filter."""
    cfg = SimConfig(num_jammers=num_jammers, max_steps=max_steps, w_e=0.0)
    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=False,
        enforce_battery_limit=False,
        randomize_scenario=randomize,
        seed=scen_seed,
    )
    env.reset(seed=scen_seed, options={"randomize_scenario": randomize})
    baseline = NMPCOnlyBaseline(cfg=cfg, seed=scen_seed, solver_mode="projected")
    compute_ms_list = []
    acc_list = []
    done = False
    last_info = {}

    while not done:
        a_cmd, compute_ms = baseline.select_acceleration(env)
        compute_ms_list.append(float(compute_ms))
        _, _, term, trunc, last_info = env.step_with_acc(a_cmd)
        acc_list.append(last_info["acc"])
        done = term or trunc

    tot_data = float(last_info.get("total_data_mbit", 0.0))
    tot_energy = float(last_info.get("total_energy_kj", 0.0))
    avg_acc = float(np.mean(np.linalg.norm(np.asarray(acc_list, dtype=np.float64), axis=1))) if acc_list else 0.0
    return {
        "scenario_seed": scen_seed,
        "success_pct": 100.0 if last_info.get("reached_dest", False) else 0.0,
        "total_data_mbit": tot_data,
        "total_energy_kj": tot_energy,
        "ee_mbit_per_kj": tot_data / max(1e-6, tot_energy),
        "e_poly_m": float(last_info.get("e_poly_mean", 0.0)),
        "flight_distance_m": float(last_info.get("flight_distance_m", 0.0)),
        "mission_time_s": float(last_info.get("step", 0)) * cfg.dt,
        "avg_acc_mps2": avg_acc,
        "rms_jerk_mps3": _compute_rms_jerk(acc_list, cfg.dt),
        "constraint_violations": int(last_info.get("violation_count", 0)),
        "avg_compute_ms": float(np.mean(compute_ms_list)) if compute_ms_list else 0.0,
        "mean_beta": 0.0,
    }


def evaluate_all(
    weights_dir: str | Path = "weights",
    out_dir: str | Path = "experiments",
    max_steps: int = 600,
    device: str = "cpu",
) -> dict:
    wdir = Path(weights_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    results = {"nominal_4j": {}, "randomized_30_6j": {}, "multiseed_6j": {}}
    md_sections = ["# Phase 1 Residual QiER-SAC-NMPC Evaluation Summary", ""]

    # ------------------------------------------------------------------
    # (a) Nominal 4-jammer Seed 42 comparison vs Stage 3 baselines
    # ------------------------------------------------------------------
    nom_ckpts = {
        "Residual QiER-SAC-NMPC": wdir / "residual_qier_sac_4j.pt",
        "Residual Uniform-SAC-NMPC": wdir / "residual_uniform_sac_4j.pt",
    }
    nom_rows = {}
    for label, ckpt in nom_ckpts.items():
        if ckpt.exists():
            nom_rows[label] = rollout_residual_checkpoint(
                ckpt, num_jammers=4, scen_seed=42, randomize=False, max_steps=max_steps, device=device
            )

    stage3_path = Path("experiments/stage3_comparison_results.json")
    if stage3_path.exists():
        s3 = json.loads(stage3_path.read_text(encoding="utf-8"))["methods"]
        for m_name in [
            "Proposed (QiER-SAC-NMPC)",
            "Ablation (Energy-SAC-NMPC, Uniform)",
            "Wang et al. Repro (PPO-NMPC)",
            "NMPC-only",
            "PSO",
            "IBUR",
            "SPOC",
        ]:
            if m_name == "NMPC-only":
                nom_rows["NMPC-only"] = rollout_nmpc_only_v4(
                    num_jammers=4, scen_seed=42, randomize=False, max_steps=max_steps
                )
            elif m_name in s3:
                sm = s3[m_name]["summary"]
                disp = "Direct QiER-SAC-NMPC" if m_name.startswith("Proposed") else m_name
                nom_rows[disp] = {
                    "success_pct": sm["mission_success_pct"],
                    "total_data_mbit": sm["total_data_mbit"],
                    "total_energy_kj": sm["total_energy_kj"],
                    "ee_mbit_per_kj": sm["energy_efficiency_mbit_per_kj"],
                    "e_poly_m": sm["e_poly_m"],
                    "flight_distance_m": sm.get("flight_distance_m", 0.0),
                    "mission_time_s": sm["mission_time_s"],
                    "avg_acc_mps2": sm.get("avg_acc_mps2", 0.0),
                    "rms_jerk_mps3": sm["rms_jerk_mps3"],
                    "constraint_violations": sm["constraint_violations"],
                    "avg_compute_ms": sm["avg_compute_ms"],
                }

    results["nominal_4j"] = nom_rows
    if nom_rows:
        md_sections.extend(
            [
                "## (a) Nominal 4-Jammer Seed-42 Comparison (Projected NMPC Parity)",
                "",
                "| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Time (s) | RMS Jerk | Viols | CPU (ms) |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for m, r in nom_rows.items():
            md_sections.append(
                f"| {m} | {r['success_pct']:.1f}% | {r['total_data_mbit']:.2f} | {r['total_energy_kj']:.2f} | "
                f"{r['ee_mbit_per_kj']:.3f} | {r['mission_time_s']:.1f} | {r['rms_jerk_mps3']:.2f} | "
                f"{int(r['constraint_violations'])} | {r['avg_compute_ms']:.2f} |"
            )
        md_sections.append("")

    # ------------------------------------------------------------------
    # (b) 30 Paired Randomized 6-Jammer Scenarios + Multi-Seed Discovery
    # ------------------------------------------------------------------
    metric_keys = [
        "success_pct",
        "total_data_mbit",
        "total_energy_kj",
        "ee_mbit_per_kj",
        "e_poly_m",
        "mission_time_s",
        "rms_jerk_mps3",
        "constraint_violations",
        "avg_compute_ms",
    ]
    stage4_path = Path("experiments/stage4_randomized_results.json")
    s4_raw = json.loads(stage4_path.read_text(encoding="utf-8"))["raw_records"] if stage4_path.exists() else {}

    per_method_30: dict[str, list[dict]] = {}
    for label, vkey in [("Residual QiER-SAC-NMPC", "qier"), ("Residual Uniform-SAC-NMPC", "uniform")]:
        ckpt42 = wdir / f"residual_{vkey}_sac_6j_s42.pt"
        if ckpt42.exists():
            per_method_30[label] = [
                rollout_residual_checkpoint(
                    ckpt42, num_jammers=6, scen_seed=s, randomize=True, max_steps=max_steps, device=device
                )
                for s in SCENARIO_SEEDS_30
            ]

    per_method_30["NMPC-only"] = [
        rollout_nmpc_only_v4(num_jammers=6, scen_seed=s, randomize=True, max_steps=max_steps)
        for s in SCENARIO_SEEDS_30
    ]

    for b_key, disp in [
        ("Proposed (QiER-SAC-NMPC)", "Direct QiER-SAC-NMPC"),
        ("Energy-SAC-Uniform", "Direct Uniform-SAC-NMPC"),
        ("Wang PPO-NMPC", "Wang PPO-NMPC"),
        ("PSO", "PSO"),
        ("IBUR", "IBUR"),
        ("SPOC", "SPOC"),
    ]:
        if b_key in s4_raw:
            per_method_30[disp] = s4_raw[b_key]

    summary_30 = {
        m: {k: _mean_ci95([r[k] for r in recs]) for k in metric_keys}
        for m, recs in per_method_30.items()
    }
    paired_tests = {}
    anchor = "Residual QiER-SAC-NMPC" if "Residual QiER-SAC-NMPC" in per_method_30 else None
    if anchor is not None and len(per_method_30) > 1:
        comps = [m for m in per_method_30 if m != anchor]
        for mk in ["ee_mbit_per_kj", "total_data_mbit", "mission_time_s"]:
            arr_a = np.array([r[mk] for r in per_method_30[anchor]], dtype=np.float64)
            p_raw, t_map = {}, {}
            for comp in comps:
                arr_c = np.array([r[mk] for r in per_method_30[comp]], dtype=np.float64)
                if np.allclose(arr_a - arr_c, 0.0):
                    t_v, p_v = 0.0, 1.0
                else:
                    res = stats.ttest_rel(arr_a, arr_c)
                    t_v, p_v = float(res.statistic), float(res.pvalue)
                t_map[comp] = t_v
                p_raw[comp] = p_v
            p_holm = _holm_bonferroni(p_raw)
            paired_tests[mk] = {
                c: {"t_stat": round(t_map[c], 4), "p_raw": p_raw[c], "p_holm": p_holm[c]}
                for c in comps
            }

    results["randomized_30_6j"] = {
        "scenario_seeds": SCENARIO_SEEDS_30,
        "summary": summary_30,
        "paired_tests": paired_tests,
        "raw_records": per_method_30,
    }

    if summary_30:
        md_sections.extend(
            [
                "## (b) 30 Paired Randomized 6-Jammer Scenarios (Mean +- 95% Student-t CI)",
                "",
                "| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Time (s) | Viols | p_Holm (EE) |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for m, st in summary_30.items():
            p_str = "--" if (anchor is None or m == anchor) else _fmt_p(paired_tests["ee_mbit_per_kj"][m]["p_holm"])
            md_sections.append(
                f"| {m} | {st['success_pct']['mean']:.1f} +- {st['success_pct']['ci95']:.1f} | "
                f"{st['total_data_mbit']['mean']:.2f} +- {st['total_data_mbit']['ci95']:.2f} | "
                f"{st['total_energy_kj']['mean']:.2f} +- {st['total_energy_kj']['ci95']:.2f} | "
                f"{st['ee_mbit_per_kj']['mean']:.3f} +- {st['ee_mbit_per_kj']['ci95']:.3f} | "
                f"{st['mission_time_s']['mean']:.1f} +- {st['mission_time_s']['ci95']:.1f} | "
                f"{st['constraint_violations']['mean']:.2f} +- {st['constraint_violations']['ci95']:.2f} | {p_str} |"
            )
        if "NMPC-only" in per_method_30:
            nmpc_recs = per_method_30["NMPC-only"]
            win_lines = []
            for res_lbl in ("Residual QiER-SAC-NMPC", "Residual Uniform-SAC-NMPC"):
                if res_lbl in per_method_30:
                    r_recs = per_method_30[res_lbl]
                    wins = sum(1 for a, b in zip(r_recs, nmpc_recs) if a["ee_mbit_per_kj"] > b["ee_mbit_per_kj"] + 1e-6)
                    ties = sum(1 for a, b in zip(r_recs, nmpc_recs) if abs(a["ee_mbit_per_kj"] - b["ee_mbit_per_kj"]) <= 1e-6)
                    losses = len(nmpc_recs) - wins - ties
                    diffs = np.array([a["ee_mbit_per_kj"] - b["ee_mbit_per_kj"] for a, b in zip(r_recs, nmpc_recs)])
                    best_idx = int(np.argmax(diffs))
                    best_seed = SCENARIO_SEEDS_30[best_idx]
                    results["randomized_30_6j"].setdefault("vs_nmpc_only", {})[res_lbl] = {
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "median_delta_ee": float(np.median(diffs)),
                        "max_delta_ee": float(diffs[best_idx]),
                        "max_delta_seed": int(best_seed),
                    }
                    win_lines.append(
                        f"- **{res_lbl} > NMPC-only (EE):** {wins}/30 maps (ties={ties}, losses={losses}, "
                        f"median ΔEE={float(np.median(diffs)):+.3f}, max ΔEE={float(diffs[best_idx]):+.3f} on Seed {best_seed})"
                    )
            if win_lines:
                md_sections.append("")
                md_sections.extend(win_lines)
        md_sections.append("")

    # Discover all multi-seed 6j checkpoints
    ms_summary = {}
    ms_seed_records: dict[str, list[list[dict]]] = {}
    for label, vkey in [("Residual QiER-SAC-NMPC", "qier"), ("Residual Uniform-SAC-NMPC", "uniform")]:
        ckpts = sorted(wdir.glob(f"residual_{vkey}_sac_6j_s*.pt"))
        if not ckpts:
            continue
        seed_succ, seed_ee, seed_data, seed_viols = [], [], [], []
        seeds_found = []
        per_seed_recs = []
        for ckpt in ckpts:
            m_seed = re.search(r"_s(\d+)\.pt$", ckpt.name)
            s_id = int(m_seed.group(1)) if m_seed else 0
            seeds_found.append(s_id)
            if s_id == 42 and label in per_method_30:
                recs = per_method_30[label]
            else:
                recs = [
                    rollout_residual_checkpoint(
                        ckpt, num_jammers=6, scen_seed=s, randomize=True, max_steps=max_steps, device=device
                    )
                    for s in SCENARIO_SEEDS_30
                ]
            per_seed_recs.append(recs)
            seed_succ.append(float(np.mean([r["success_pct"] for r in recs])))
            seed_ee.append(float(np.mean([r["ee_mbit_per_kj"] for r in recs])))
            seed_data.append(float(np.mean([r["total_data_mbit"] for r in recs])))
            seed_viols.append(float(np.mean([r["constraint_violations"] for r in recs])))
        ms_seed_records[label] = per_seed_recs
        ms_summary[label] = {
            "seeds": seeds_found,
            "succ_pct_mean": float(np.mean(seed_succ)),
            "succ_pct_sd": float(np.std(seed_succ, ddof=1)) if len(seed_succ) > 1 else 0.0,
            "ee_mean": float(np.mean(seed_ee)),
            "ee_sd": float(np.std(seed_ee, ddof=1)) if len(seed_ee) > 1 else 0.0,
            "data_mean": float(np.mean(seed_data)),
            "data_sd": float(np.std(seed_data, ddof=1)) if len(seed_data) > 1 else 0.0,
            "viols_mean": float(np.mean(seed_viols)),
            "per_seed_succ": seed_succ,
            "per_seed_ee": seed_ee,
        }
    results["multiseed_6j"] = ms_summary
    if ms_summary:
        md_sections.extend(
            [
                "## (c) Multi-Seed 6-Jammer Robustness Across Available Seeds (30 Scenarios Each)",
                "",
                "| Method | Seeds | Succ. (%) | Data (Mbit) | EE (Mbit/kJ) | Viols/ep |",
                "|---|---|---|---|---|---|",
            ]
        )
        for m, st in ms_summary.items():
            md_sections.append(
                f"| {m} | {st['seeds']} | {st['succ_pct_mean']:.1f} +- {st['succ_pct_sd']:.1f} | "
                f"{st['data_mean']:.2f} +- {st['data_sd']:.2f} | {st['ee_mean']:.3f} +- {st['ee_sd']:.3f} | "
                f"{st['viols_mean']:.3f} |"
            )
        md_sections.append("")

    # Seed-averaged 30-scenario paired comparison when multiple seeds are present
    seed_avg_methods: dict[str, list[dict]] = {}
    for res_lbl, seed_lists in ms_seed_records.items():
        if len(seed_lists) > 1:
            avg_recs = []
            for idx_scen in range(len(SCENARIO_SEEDS_30)):
                rec_avg = {"scenario_seed": SCENARIO_SEEDS_30[idx_scen]}
                for mk in metric_keys:
                    rec_avg[mk] = float(np.mean([sl[idx_scen][mk] for sl in seed_lists]))
                avg_recs.append(rec_avg)
            seed_avg_methods[res_lbl] = avg_recs
        elif label in per_method_30:
            seed_avg_methods[res_lbl] = seed_lists[0]

    qier_ms_count = len(ms_seed_records.get("Residual QiER-SAC-NMPC", []))
    if qier_ms_count > 1 and per_method_30:
        for b_disp, recs in per_method_30.items():
            if b_disp not in ("Residual QiER-SAC-NMPC", "Residual Uniform-SAC-NMPC"):
                seed_avg_methods[b_disp] = recs

        avg_summary = {
            m: {k: _mean_ci95([r[k] for r in recs]) for k in metric_keys}
            for m, recs in seed_avg_methods.items()
        }
        avg_comps = [m for m in seed_avg_methods if m != "Residual QiER-SAC-NMPC"]
        avg_paired = {}
        for mk in ["ee_mbit_per_kj", "total_data_mbit", "mission_time_s"]:
            arr_a = np.array([r[mk] for r in seed_avg_methods["Residual QiER-SAC-NMPC"]], dtype=np.float64)
            p_raw, t_map = {}, {}
            for comp in avg_comps:
                arr_c = np.array([r[mk] for r in seed_avg_methods[comp]], dtype=np.float64)
                if np.allclose(arr_a - arr_c, 0.0):
                    t_v, p_v = 0.0, 1.0
                else:
                    res = stats.ttest_rel(arr_a, arr_c)
                    t_v, p_v = float(res.statistic), float(res.pvalue)
                t_map[comp] = t_v
                p_raw[comp] = p_v
            p_holm = _holm_bonferroni(p_raw)
            avg_paired[mk] = {
                c: {"t_stat": round(t_map[c], 4), "p_raw": p_raw[c], "p_holm": p_holm[c]}
                for c in avg_comps
            }
        avg_vs_nmpc = {}
        if "NMPC-only" in seed_avg_methods:
            nmpc_recs_5 = seed_avg_methods["NMPC-only"]
            for res_lbl in ("Residual QiER-SAC-NMPC", "Residual Uniform-SAC-NMPC"):
                if res_lbl in seed_avg_methods:
                    r_recs_5 = seed_avg_methods[res_lbl]
                    wins_5 = sum(1 for a, b in zip(r_recs_5, nmpc_recs_5) if a["ee_mbit_per_kj"] > b["ee_mbit_per_kj"] + 1e-6)
                    ties_5 = sum(1 for a, b in zip(r_recs_5, nmpc_recs_5) if abs(a["ee_mbit_per_kj"] - b["ee_mbit_per_kj"]) <= 1e-6)
                    losses_5 = len(nmpc_recs_5) - wins_5 - ties_5
                    diffs_5 = np.array([a["ee_mbit_per_kj"] - b["ee_mbit_per_kj"] for a, b in zip(r_recs_5, nmpc_recs_5)])
                    best_i5 = int(np.argmax(diffs_5))
                    avg_vs_nmpc[res_lbl] = {
                        "wins": wins_5,
                        "ties": ties_5,
                        "losses": losses_5,
                        "median_delta_ee": float(np.median(diffs_5)),
                        "max_delta_ee": float(diffs_5[best_i5]),
                        "max_delta_seed": int(SCENARIO_SEEDS_30[best_i5]),
                    }
        val_15_recs = [
            rollout_nmpc_only_v4(num_jammers=6, scen_seed=s, randomize=True, max_steps=max_steps)
            for s in range(700, 715)
        ]
        results["nmpc_only_val15_ee"] = float(np.mean([r["ee_mbit_per_kj"] for r in val_15_recs]))
        results["seed_averaged_30_6j"] = {
            "num_seeds": qier_ms_count,
            "summary": avg_summary,
            "paired_tests": avg_paired,
            "vs_nmpc_only": avg_vs_nmpc,
        }
        md_sections.extend(
            [
                f"## (d) Seed-Averaged ({qier_ms_count} Seeds) 30-Scenario Paired Comparison (Mean +- 95% Student-t CI)",
                "",
                "| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Time (s) | Viols | p_Holm (EE) |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for m, st in avg_summary.items():
            p_str = "--" if m == "Residual QiER-SAC-NMPC" else _fmt_p(avg_paired["ee_mbit_per_kj"][m]["p_holm"])
            md_sections.append(
                f"| {m} | {st['success_pct']['mean']:.1f} +- {st['success_pct']['ci95']:.1f} | "
                f"{st['total_data_mbit']['mean']:.2f} +- {st['total_data_mbit']['ci95']:.2f} | "
                f"{st['total_energy_kj']['mean']:.2f} +- {st['total_energy_kj']['ci95']:.2f} | "
                f"{st['ee_mbit_per_kj']['mean']:.3f} +- {st['ee_mbit_per_kj']['ci95']:.3f} | "
                f"{st['mission_time_s']['mean']:.1f} +- {st['mission_time_s']['ci95']:.1f} | "
                f"{st['constraint_violations']['mean']:.2f} +- {st['constraint_violations']['ci95']:.2f} | {p_str} |"
            )
        if avg_vs_nmpc:
            md_sections.append("")
            for res_lbl, vs_info in avg_vs_nmpc.items():
                md_sections.append(
                    f"- **5-Seed {res_lbl} > NMPC-only (EE):** {vs_info['wins']}/30 maps (ties={vs_info['ties']}, losses={vs_info['losses']}, "
                    f"median ΔEE={vs_info['median_delta_ee']:+.3f}, max ΔEE={vs_info['max_delta_ee']:+.3f} on Seed {vs_info['max_delta_seed']})"
                )
        md_sections.append(f"- **15-Map Validation NMPC-only (v4) Mean EE:** {results['nmpc_only_val15_ee']:.4f} Mbit/kJ")
        md_sections.append("")

    out_json = odir / "residual_eval_results.json"
    out_md = odir / "residual_eval_summary.md"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    md_text = "\n".join(md_sections)
    out_md.write_text(md_text + "\n", encoding="utf-8")
    print(md_text)
    print(f"Saved {out_json} and {out_md}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 Residual QiER-SAC-NMPC")
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--out-dir", type=str, default="experiments")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    evaluate_all(
        weights_dir=args.weights_dir,
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        device=args.device,
    )


if __name__ == "__main__":
    main()
