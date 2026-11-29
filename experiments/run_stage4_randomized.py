"""
Module: experiments.run_stage4_randomized
Stage 4 Multi-Seed 6-Jammer Training & 30-Scenario Paired Statistical Benchmark
matching Wang et al. (IEEE IoT J., 2026) Tables II & V:
  - Trains 6-jammer models across 3 seeds [42, 2032, 2033] (80 episodes each):
      1. Wang PPO-NMPC      -> weights/wang_ppo_nmpc_6j.pt (Seed 42 primary)
      2. Energy-SAC-Uniform -> weights/energy_sac_uniform_6j.pt (Seed 42 primary)
      3. Proposed QiER-SAC  -> weights/proposed_qier_sac_6j.pt (Seed 42 primary)
  - Evaluates all 7 methods across the exact 30 paired randomized 6-jammer scenarios
    (seeds 500-529) using solver_mode="projected" for all NMPC-based methods.
  - Reports Mean +- 95% Student-t CI and Holm-Bonferroni corrected paired t-test
    p-values comparing Proposed (QiER-SAC-NMPC) against every competitor.
  - Exports experiments/stage4_randomized_results.json,
    paper/tables/table_30scenarios.tex, and experiments/stage4_figures/table_30scenarios.md.
"""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from agents.ppo_agent import ActorCritic
from agents.sac_agent import SACAgent
from baselines.wang_baselines import (
    NMPCOnlyBaseline,
    PSOBaseline,
    IBURBaseline,
    SPOCBaseline,
)
from train_baseline_ppo import train_single_baseline
from train_proposed_sac import train_single_sac


METHOD_ORDER_7 = [
    "Proposed (QiER-SAC-NMPC)",
    "Energy-SAC-Uniform",
    "Wang PPO-NMPC",
    "NMPC-only",
    "PSO",
    "IBUR",
    "SPOC",
]

SEEDS_MULTI = [42, 2032, 2033]
SCENARIO_SEEDS_30 = list(range(500, 530))


def train_6j_single_worker(
    method: str,
    seed: int,
    episodes: int = 120,
    max_steps: int = 600,
    randomize_train: bool = False,
    curriculum: bool = True,
    utd: int = 2,
    lr: float = 4.0e-4,
    tau: float = 0.008,
    det_every_ep: int = 4,
    out_log_path: str | None = None,
) -> dict:
    """
    Trains one method (ppo_nmpc, uniform_sac, or proposed_qier_sac) on the
    6-jammer setup using fast projected NMPC and progressive domain-randomization
    curriculum (15% nominal lock-in, 20% linear ramp, 65% full randomization).
    """
    torch.set_num_threads(1)
    assert method in ("ppo_nmpc", "uniform_sac", "proposed_qier_sac")

    if seed == 42:
        ckpt_map = {
            "ppo_nmpc": "weights/wang_ppo_nmpc_6j.pt",
            "uniform_sac": "weights/energy_sac_uniform_6j.pt",
            "proposed_qier_sac": "weights/proposed_qier_sac_6j.pt",
        }
        save_path = ckpt_map[method]
    else:
        save_path = f"weights/_multiseed/{method}_6j_s{seed}.pt"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if method == "ppo_nmpc":
        hist = train_single_baseline(
            mode="ppo_nmpc",
            num_episodes=episodes,
            seed=seed,
            save_path=save_path,
            num_jammers=6,
            max_steps=max_steps,
            solver_mode="projected",
            randomize_train=randomize_train,
            curriculum=curriculum,
            det_every_ep=det_every_ep,
        )
    else:
        hist = train_single_sac(
            mode=method,
            num_episodes=episodes,
            seed=seed,
            save_path=save_path,
            num_jammers=6,
            max_steps=max_steps,
            randomize_train=randomize_train,
            curriculum=curriculum,
            lr=lr,
            tau=tau,
            utd=utd,
            w_du=0.08,
            det_every_ep=det_every_ep,
        )

    if out_log_path is not None:
        os.makedirs(os.path.dirname(out_log_path) or ".", exist_ok=True)
        with open(out_log_path, "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=2)
    return hist


def _compute_rms_jerk(acc_list: list[np.ndarray], dt: float) -> float:
    if len(acc_list) < 2:
        return 0.0
    acc_arr = np.asarray(acc_list, dtype=np.float64)
    jerks = np.diff(acc_arr, axis=0) / dt
    return float(np.sqrt(np.mean(np.sum(jerks ** 2, axis=1))))


def evaluate_method_on_scenario(
    method_name: str,
    scen_seed: int,
    sac_models: dict[str, tuple[SACAgent, NMPCTracker]],
    ppo_model: tuple[ActorCritic, NMPCTracker],
    cfg_sac: SimConfig,
    cfg_base: SimConfig,
    max_steps: int = 600,
) -> dict:
    """Runs one deterministic rollout on randomized 6-jammer scenario `scen_seed`."""
    is_sac = method_name in ("Proposed (QiER-SAC-NMPC)", "Energy-SAC-Uniform")
    cfg = cfg_sac if is_sac else cfg_base

    env = UAVTrajectoryEnv(
        cfg=cfg,
        include_battery_obs=is_sac,
        enforce_battery_limit=is_sac,
        randomize_scenario=True,
        seed=scen_seed,
    )
    obs, _ = env.reset(seed=scen_seed, options={"randomize_scenario": True})

    # Assert Wang et al. Table V randomized scenario distribution bounds
    assert 259.5 <= env.p_iot[0] <= 378.6 and 332.5 <= env.p_iot[1] <= 475.4
    j_speeds = np.linalg.norm(env.jammer_fleet.velocities, axis=1)
    assert np.all((j_speeds >= 0.7 - 1e-6) & (j_speeds <= 1.5 + 1e-6))

    competitor = None
    if method_name == "NMPC-only":
        competitor = NMPCOnlyBaseline(cfg=cfg_base, seed=scen_seed, solver_mode="projected")
    elif method_name == "PSO":
        competitor = PSOBaseline(cfg=cfg_base, seed=scen_seed)
    elif method_name == "IBUR":
        competitor = IBURBaseline(cfg=cfg_base, seed=scen_seed)
    elif method_name == "SPOC":
        competitor = SPOCBaseline(cfg=cfg_base, seed=scen_seed)

    compute_times_ms = []
    acc_list = []
    done = False
    last_info = {}

    while not done:
        if is_sac:
            agent, tracker = sac_models[method_name]
            t0 = time.perf_counter()
            u_act = agent.get_action(obs, deterministic=True)
            p_cur = env.uav.pos
            v_cur = env.uav.vel
            p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
            p_ref[:, 0] = p_cur
            for k in range(1, cfg.n_mpc + 1):
                p_ref[:, k] = p_cur + k * cfg.l_step * u_act
            a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
            compute_ms = (time.perf_counter() - t0) * 1000.0
        elif method_name == "Wang PPO-NMPC":
            agent, tracker = ppo_model
            t0 = time.perf_counter()
            u_act, _, _ = agent.get_action(obs, deterministic=True)
            p_cur = env.uav.pos
            v_cur = env.uav.vel
            p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
            p_ref[:, 0] = p_cur
            for k in range(1, cfg.n_mpc + 1):
                p_ref[:, k] = p_cur + k * cfg.l_step * u_act
            a_cmd, _, _ = tracker.solve(p_cur, v_cur, p_ref)
            compute_ms = (time.perf_counter() - t0) * 1000.0
        else:
            a_cmd, compute_ms = competitor.select_acceleration(env)

        compute_times_ms.append(float(compute_ms))
        obs, _, term, trunc, last_info = env.step_with_acc(a_cmd)
        acc_list.append(last_info["acc"])
        done = term or trunc

    tot_data = float(last_info.get("total_data_mbit", 0.0))
    tot_energy = float(last_info.get("total_energy_kj", 0.0))
    return {
        "scenario_seed": scen_seed,
        "success_pct": 100.0 if last_info.get("reached_dest", False) else 0.0,
        "total_data_mbit": tot_data,
        "total_energy_kj": tot_energy,
        "ee_mbit_per_kj": tot_data / max(1e-6, tot_energy),
        "e_poly_m": float(last_info.get("e_poly_mean", 0.0)),
        "mission_time_s": float(last_info.get("step", 0)) * cfg.dt,
        "rms_jerk_mps3": _compute_rms_jerk(acc_list, cfg.dt),
        "constraint_violations": int(last_info.get("violation_count", 0)),
        "avg_compute_ms": float(np.mean(compute_times_ms)) if compute_times_ms else 0.0,
    }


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
    """Step-down Holm-Bonferroni family-wise error correction over competitors."""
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


def evaluate_30_scenarios(
    max_steps: int = 600,
    out_json: str = "experiments/stage4_randomized_results.json",
    out_tex: str = "paper/tables/table_30scenarios.tex",
    out_md: str = "experiments/stage4_figures/table_30scenarios.md",
) -> dict:
    torch.set_num_threads(1)

    cfg_sac = SimConfig(
        num_jammers=6,
        max_steps=max_steps,
        w_e=0.12,
        w_ee=2.0,
        ee_norm=120.0,
        ee_data_cap_mbit=34.0,
    )
    cfg_base = SimConfig(num_jammers=6, max_steps=max_steps, w_e=0.0)

    # Load 6-jammer Seed-42 checkpoints cleanly
    sac_paths = {
        "Proposed (QiER-SAC-NMPC)": "weights/proposed_qier_sac_6j.pt",
        "Energy-SAC-Uniform": "weights/energy_sac_uniform_6j.pt",
    }
    sac_models = {}
    for m_name, ckpt in sac_paths.items():
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing 6-jammer SAC checkpoint: {ckpt}")
        ag = SACAgent(state_dim=46, action_dim=3, hidden_dim=128)
        ag.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        ag.eval()
        tr = NMPCTracker(NMPCParams.from_sim_config(cfg_sac), solver_mode="projected")
        sac_models[m_name] = (ag, tr)

    ppo_ckpt = "weights/wang_ppo_nmpc_6j.pt"
    if not os.path.exists(ppo_ckpt):
        raise FileNotFoundError(f"Missing 6-jammer PPO checkpoint: {ppo_ckpt}")
    ppo_ag = ActorCritic(state_dim=45, action_dim=3, hidden1=128, hidden2=64)
    ppo_ag.load_state_dict(torch.load(ppo_ckpt, map_location="cpu", weights_only=True))
    ppo_ag.eval()
    ppo_tr = NMPCTracker(NMPCParams.from_sim_config(cfg_base), solver_mode="projected")
    ppo_model = (ppo_ag, ppo_tr)

    per_method_records: dict[str, list[dict]] = {m: [] for m in METHOD_ORDER_7}

    print("=" * 114)
    print(f"STAGE 4 BENCHMARK: 30 Paired Randomized 6-Jammer Scenarios (Seeds 500-529, max_steps={max_steps}, solver='projected')")
    print("=" * 114, flush=True)

    for idx_s, s_seed in enumerate(SCENARIO_SEEDS_30, start=1):
        for m_name in METHOD_ORDER_7:
            rec = evaluate_method_on_scenario(
                m_name, s_seed, sac_models, ppo_model, cfg_sac, cfg_base, max_steps=max_steps
            )
            per_method_records[m_name].append(rec)
        if idx_s % 5 == 0 or idx_s == len(SCENARIO_SEEDS_30):
            print(f"Completed scenario {idx_s:02d}/30 (seed={s_seed})", flush=True)

    metrics_keys = [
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
    summary_stats: dict[str, dict] = {}
    for m_name in METHOD_ORDER_7:
        summary_stats[m_name] = {
            k: _mean_ci95([r[k] for r in per_method_records[m_name]])
            for k in metrics_keys
        }

    # Paired Student-t tests vs Proposed (QiER-SAC-NMPC) + Holm-Bonferroni adjustment
    test_metrics = ["ee_mbit_per_kj", "total_data_mbit", "mission_time_s"]
    paired_tests: dict[str, dict] = {}
    prop_recs = per_method_records["Proposed (QiER-SAC-NMPC)"]

    for mk in test_metrics:
        prop_arr = np.array([r[mk] for r in prop_recs], dtype=np.float64)
        p_raw_map = {}
        t_stat_map = {}
        for comp in METHOD_ORDER_7[1:]:
            comp_arr = np.array([r[mk] for r in per_method_records[comp]], dtype=np.float64)
            diff = prop_arr - comp_arr
            if np.allclose(diff, 0.0):
                t_val, p_val = 0.0, 1.0
            else:
                res = stats.ttest_rel(prop_arr, comp_arr)
                t_val = float(res.statistic)
                p_val = float(res.pvalue)
            t_stat_map[comp] = t_val
            p_raw_map[comp] = p_val
        p_holm_map = _holm_bonferroni(p_raw_map)
        paired_tests[mk] = {
            comp: {
                "t_stat": round(t_stat_map[comp], 4),
                "p_raw": p_raw_map[comp],
                "p_holm": p_holm_map[comp],
            }
            for comp in METHOD_ORDER_7[1:]
        }

    # Build Markdown & Booktabs LaTeX tables matching Wang et al. Table V
    md_lines = [
        "# Stage 4 Benchmark: 30 Randomized 6-Jammer Scenarios (Mean ± 95% Student-t CI)",
        "",
        "| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | E_poly (m) | Time (s) | RMS Jerk (m/s^3) | Viols | p_Holm (EE) | p_Holm (Data) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    safe_keys_30 = [
        k for k in METHOD_ORDER_7
        if summary_stats[k]["success_pct"]["mean"] >= 95.0 and summary_stats[k]["constraint_violations"]["mean"] <= 0.1
    ] or METHOD_ORDER_7
    best_data_m = max(round(summary_stats[k]["total_data_mbit"]["mean"], 2) for k in safe_keys_30)
    best_ee_m = max(round(summary_stats[k]["ee_mbit_per_kj"]["mean"], 3) for k in safe_keys_30)
    best_epoly_m = max(round(summary_stats[k]["e_poly_m"]["mean"], 2) for k in safe_keys_30)
    best_time_m = min(round(summary_stats[k]["mission_time_s"]["mean"], 1) for k in safe_keys_30)
    best_energy_m = min(round(summary_stats[k]["total_energy_kj"]["mean"], 2) for k in safe_keys_30)
    best_jerk_m = min(round(summary_stats[k]["rms_jerk_mps3"]["mean"], 2) for k in safe_keys_30)

    def _bold_if(s_tex: str, flag: bool) -> str:
        return rf"\mathbf{{{s_tex}}}" if flag else s_tex

    tex_rows = []
    for m_name in METHOD_ORDER_7:
        st = summary_stats[m_name]
        if m_name == "Proposed (QiER-SAC-NMPC)":
            p_ee_str = "--"
            p_da_str = "--"
        else:
            p_ee_str = _fmt_p(paired_tests["ee_mbit_per_kj"][m_name]["p_holm"])
            p_da_str = _fmt_p(paired_tests["total_data_mbit"][m_name]["p_holm"])

        def _ci_md(k: str, dec: int = 2) -> str:
            return f"{st[k]['mean']:.{dec}f} +- {st[k]['ci95']:.{dec}f}"

        def _ci_tex(k: str, dec: int = 2) -> str:
            return rf"{st[k]['mean']:.{dec}f} \pm {st[k]['ci95']:.{dec}f}"

        md_lines.append(
            f"| {m_name} | {_ci_md('success_pct', 1)} | {_ci_md('total_data_mbit', 2)} | "
            f"{_ci_md('total_energy_kj', 2)} | {_ci_md('ee_mbit_per_kj', 3)} | "
            f"{_ci_md('e_poly_m', 2)} | {_ci_md('mission_time_s', 1)} | "
            f"{_ci_md('rms_jerk_mps3', 2)} | {_ci_md('constraint_violations', 2)} | "
            f"{p_ee_str} | {p_da_str} |"
        )

        safe_name = m_name.replace("_", r"\_")
        is_prop = m_name.startswith("Proposed")
        is_safe = st["success_pct"]["mean"] >= 95.0 and st["constraint_violations"]["mean"] <= 0.1
        name_tex = rf"\textbf{{{safe_name}}}" if is_prop else safe_name
        data_tex = _bold_if(_ci_tex("total_data_mbit", 2), is_safe and abs(round(st["total_data_mbit"]["mean"], 2) - best_data_m) < 1e-9)
        ee_tex = _bold_if(_ci_tex("ee_mbit_per_kj", 3), is_safe and abs(round(st["ee_mbit_per_kj"]["mean"], 3) - best_ee_m) < 1e-9)
        epoly_tex = _bold_if(_ci_tex("e_poly_m", 2), is_safe and abs(round(st["e_poly_m"]["mean"], 2) - best_epoly_m) < 1e-9)
        time_tex = _bold_if(_ci_tex("mission_time_s", 1), is_safe and abs(round(st["mission_time_s"]["mean"], 1) - best_time_m) < 1e-9)
        en_tex = _bold_if(_ci_tex("total_energy_kj", 2), is_safe and abs(round(st["total_energy_kj"]["mean"], 2) - best_energy_m) < 1e-9)
        jerk_tex = _bold_if(_ci_tex("rms_jerk_mps3", 2), is_safe and abs(round(st["rms_jerk_mps3"]["mean"], 2) - best_jerk_m) < 1e-9)
        p_ee_tex = r"--" if p_ee_str == "--" else (r"$<10^{-4}$" if p_ee_str == "<1e-4" else p_ee_str)
        tex_rows.append(
            f"{name_tex} & ${_ci_tex('success_pct', 1)}$ & ${data_tex}$ & "
            f"${en_tex}$ & ${ee_tex}$ & ${epoly_tex}$ & "
            f"${time_tex}$ & ${jerk_tex}$ & "
            f"${_ci_tex('constraint_violations', 2)}$ & {p_ee_tex} \\\\"
        )

    md_text = "\n".join(md_lines)
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(md_text + "\n", encoding="utf-8")

    tex_content = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Statistical Generalization Across 30 Paired Randomized 6-Jammer Scenarios (Mean $\pm$ 95\% CI)}",
            r"\label{tab:randomized_30scenarios}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\textbf{Method} & \textbf{Succ.} & \textbf{Data} & \textbf{Energy} & \textbf{EE} & \textbf{$E_{\mathrm{poly}}$} & \textbf{Time} & \textbf{RMS Jerk} & \textbf{Viol.} & \textbf{$p_{\mathrm{Holm}}$ (EE)} \\",
            r" & (\%) & (Mbit) & (kJ) & (Mbit/kJ) & (m) & (s) & (m/s$^3$) & & vs.\ Prop. \\",
            r"\midrule",
            *tex_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    Path(out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(out_tex).write_text(tex_content + "\n", encoding="utf-8")

    payload = {
        "scenario_seeds": SCENARIO_SEEDS_30,
        "max_steps": max_steps,
        "solver_mode": "projected",
        "methods": summary_stats,
        "paired_tests": paired_tests,
        "raw_records": per_method_records,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + md_text)
    print(f"\nSaved {out_json}, {out_tex}, and {out_md}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Stage 4 6-Jammer Trainer & 30-Scenario Benchmark")
    parser.add_argument(
        "--phase",
        type=str,
        default="eval_30",
        choices=["train_6j", "eval_30"],
    )
    parser.add_argument("--method", type=str, default="proposed_qier_sac", choices=["ppo_nmpc", "uniform_sac", "proposed_qier_sac"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--randomize-train", action="store_true")
    parser.add_argument("--out-log", type=str, default=None)
    args = parser.parse_args()

    if args.phase == "train_6j":
        out_log = args.out_log or f"experiments/multiseed_{args.method}_s{args.seed}.json"
        train_6j_single_worker(
            method=args.method,
            seed=args.seed,
            episodes=args.episodes,
            max_steps=args.max_steps,
            randomize_train=args.randomize_train,
            out_log_path=out_log,
        )
    elif args.phase == "eval_30":
        evaluate_30_scenarios(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
