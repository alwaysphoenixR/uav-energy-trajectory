"""
Module: experiments.plot_residual_phase1
Generates the 3 publication-ready IEEE figures (300 DPI PNG + vector PDF) for
Phase 1 Confidence-Gated Residual QiER-SAC-NMPC using the extracted 5-seed
Kaggle results as the single source of truth:
  1. fig_residual_learning_curves
  2. fig_residual_30map_comparison
  3. fig_residual_beta_trajectory
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from utils.ieee_plot_style import (
    apply_ieee_style,
    save_ieee_fig,
    DOUBLE_COL_W,
    IEEE_COLORS,
)
from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from controllers.geometric_prior import u_nom, build_horizon_p_ref
from baselines.wang_baselines import NMPCOnlyBaseline
from experiments.eval_residual import (
    SCENARIO_SEEDS_30,
    load_residual_checkpoint,
    rollout_residual_checkpoint,
)
from train_residual_sac import make_residual_config, combine_gated_action


SEEDS_5 = [42, 2032, 2033, 2034, 2035]
COL_QIER = "#009E73"     # Colorblind-safe bluish-green
COL_UNIF = "#0072B2"     # Colorblind-safe blue
COL_NMPC = "#4D4D4D"     # Neutral dark gray
COL_ORANGE = "#D55E00"   # Colorblind-safe vermilion
COL_PURPLE = "#CC79A7"   # Colorblind-safe reddish purple


def _mean_ci95_t(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes column-wise mean and 95% Student-t CI across seeds (rows)."""
    n = mat.shape[0]
    mean = np.mean(mat, axis=0)
    sd = np.std(mat, axis=0, ddof=1)
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci = t_crit * sd / np.sqrt(max(1, n))
    return mean, ci


def _export_dirs() -> list[Path]:
    return [Path("paper/figures"), Path("experiments/residual_figures")]


def plot_fig_learning_curves(out_dirs: list[Path], val15_ref_ee: float = 3.0434) -> dict:
    """
    Fig 1: 5-seed Mean +- 95% CI validation EE (Mbit/kJ) and trust-gate activation
    (det_mean_beta, det_max_beta) on the randomized 6-jammer benchmark.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.15))

    stats_out = {}
    ep_axis = None
    specs = [
        ("qier", "Residual QiER-SAC-NMPC", COL_QIER, "-", "o"),
        ("uniform", "Residual Uniform-SAC-NMPC", COL_UNIF, "-.", "s"),
    ]

    for vkey, label, col, ls, mk in specs:
        ee_rows, mb_rows, xb_rows = [], [], []
        for s in SEEDS_5:
            d = json.loads(Path(f"experiments/residual_{vkey}_sac_6j_s{s}.json").read_text(encoding="utf-8"))
            if ep_axis is None:
                ep_axis = np.asarray(d["det_episodes"], dtype=np.int64)
            ee_rows.append(np.asarray(d["det_ee"], dtype=np.float64))
            mb_rows.append(np.asarray(d["det_mean_beta"], dtype=np.float64))
            xb_rows.append(np.asarray(d["det_max_beta"], dtype=np.float64))

        ee_m, ee_ci = _mean_ci95_t(np.vstack(ee_rows))
        mb_m, mb_ci = _mean_ci95_t(np.vstack(mb_rows))
        xb_m, xb_ci = _mean_ci95_t(np.vstack(xb_rows))

        ax1.plot(ep_axis, ee_m, color=col, linestyle=ls, linewidth=1.8, marker=mk, markevery=3, markersize=3.8, label=label)
        ax1.fill_between(ep_axis, ee_m - ee_ci, ee_m + ee_ci, color=col, alpha=0.16)

        ax2.plot(ep_axis, mb_m, color=col, linestyle=ls, linewidth=1.8, marker=mk, markevery=3, markersize=3.8, label=f"{label} (mean $\\beta_t$)")
        ax2.fill_between(ep_axis, np.maximum(0.0, mb_m - mb_ci), mb_m + mb_ci, color=col, alpha=0.16)
        ax2.plot(ep_axis, xb_m, color=col, linestyle=":", linewidth=1.35, alpha=0.90, label=f"{label} (max $\\beta_t$)")

        stats_out[vkey] = {
            "final_mean_beta_mean": float(mb_m[-1]),
            "final_max_beta_mean": float(xb_m[-1]),
            "peak_det_ee_mean": float(np.max(ee_m)),
        }

    # Live v4 15-map validation-set NMPC-only horizontal reference + Critic Warmup shading
    ax1.axhline(val15_ref_ee, color=COL_NMPC, linestyle="--", linewidth=1.4, label="NMPC-only Validation Prior (v4)")
    ax1.axvspan(0, 20, color="#bbbbbb", alpha=0.22)
    ax1.set_ylim(2.40, 3.92)
    ax1.text(
        10,
        3.65,
        "Warmup",
        rotation=90,
        va="center",
        ha="center",
        fontsize=7.5,
        color="#444444",
        bbox={"facecolor": "#ebebeb", "edgecolor": "none", "alpha": 0.90, "pad": 1.2},
        zorder=6,
    )

    ax2.axvspan(0, 20, color="#bbbbbb", alpha=0.22)
    ax2.text(
        10,
        0.52,
        "Warmup",
        rotation=90,
        va="center",
        ha="center",
        fontsize=7.5,
        color="#444444",
        bbox={"facecolor": "#ebebeb", "edgecolor": "none", "alpha": 0.90, "pad": 1.2},
        zorder=6,
    )

    ax1.set_xlabel("Training Episode (6 Jammers)")
    ax1.set_ylabel("Validation EE (Mbit/kJ)")
    ax1.set_title(r"(a) Validation EE (5 Seeds, Mean $\pm$ 95% CI)")
    ax1.set_xlim(0, 252)

    ax2.set_xlabel("Training Episode (6 Jammers)")
    ax2.set_ylabel(r"Trust-Gate Activation $\beta_t \in [0, 1]$")
    ax2.set_title(r"(b) Selective Trust-Gate Profile ($\bar{\beta}_t$ & $\max\,\beta_t$)")
    ax2.set_xlim(0, 252)
    ax2.set_ylim(-0.02, 1.05)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # Clean unified bottom legend
    handles = [h1[0], h1[1], h1[2], h2[1], h2[3]]
    labels = [
        r"Residual QiER-SAC-NMPC ($\bar{\beta}_t$ / EE)",
        r"Residual Uniform-SAC-NMPC ($\bar{\beta}_t$ / EE)",
        f"NMPC-only Validation Prior (v4, {val15_ref_ee:.3f})",
        r"QiER Peak Gate ($\max\,\beta_t$)",
        r"Uniform Peak Gate ($\max\,\beta_t$)",
    ]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.3)
    fig.tight_layout()
    for d in out_dirs:
        save_ieee_fig(fig, d / "fig_residual_learning_curves")
    plt.close(fig)
    return stats_out


def _get_5seed_per_map_ee(eval_data: dict) -> tuple[dict[str, np.ndarray], dict[str, tuple[float, float]], list[float], list[float]]:
    """
    Computes exact 5-seed per-map mean EE arrays across seeds 500-529 for
    Residual QiER and Residual Uniform, using cached JSON if present or running
    the 4 non-s42 seeds once (~30s) so Figure 2 matches Table (d) 100%.
    """
    cache_path = Path("experiments/residual_5seed_30map_cache.json")
    s42_raw = eval_data["randomized_30_6j"]["raw_records"]

    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        q_mat = np.asarray(cache["qier_seed_x_map_ee"], dtype=np.float64)
        u_mat = np.asarray(cache["uniform_seed_x_map_ee"], dtype=np.float64)
        all_q_betas = list(cache["all_qier_mean_betas"])
        all_q_max_betas = list(cache["all_qier_max_betas"])
    else:
        q_rows = [[r["ee_mbit_per_kj"] for r in s42_raw["Residual QiER-SAC-NMPC"]]]
        u_rows = [[r["ee_mbit_per_kj"] for r in s42_raw["Residual Uniform-SAC-NMPC"]]]
        all_q_betas = [r["mean_beta"] for r in s42_raw["Residual QiER-SAC-NMPC"]]
        all_q_max_betas = []
        for s in [2032, 2033, 2034, 2035]:
            recs_q = [
                rollout_residual_checkpoint(
                    Path(f"weights/residual_qier_sac_6j_s{s}.pt"), num_jammers=6, scen_seed=sc, randomize=True, max_steps=600
                )
                for sc in SCENARIO_SEEDS_30
            ]
            recs_u = [
                rollout_residual_checkpoint(
                    Path(f"weights/residual_uniform_sac_6j_s{s}.pt"), num_jammers=6, scen_seed=sc, randomize=True, max_steps=600
                )
                for sc in SCENARIO_SEEDS_30
            ]
            q_rows.append([r["ee_mbit_per_kj"] for r in recs_q])
            u_rows.append([r["ee_mbit_per_kj"] for r in recs_u])
            all_q_betas.extend([r["mean_beta"] for r in recs_q])
        q_mat = np.asarray(q_rows, dtype=np.float64)
        u_mat = np.asarray(u_rows, dtype=np.float64)
        cache_path.write_text(
            json.dumps(
                {
                    "seeds": [42, 2032, 2033, 2034, 2035],
                    "qier_seed_x_map_ee": q_mat.tolist(),
                    "uniform_seed_x_map_ee": u_mat.tolist(),
                    "all_qier_mean_betas": all_q_betas,
                    "all_qier_max_betas": all_q_max_betas,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    per_map = {
        "Residual QiER (5-Seed)": np.mean(q_mat, axis=0),
        "Residual Uniform (5-Seed)": np.mean(u_mat, axis=0),
    }
    stats_meta = {
        "Residual QiER (5-Seed)": (
            eval_data["seed_averaged_30_6j"]["summary"]["Residual QiER-SAC-NMPC"]["success_pct"]["mean"],
            eval_data["seed_averaged_30_6j"]["summary"]["Residual QiER-SAC-NMPC"]["constraint_violations"]["mean"],
        ),
        "Residual Uniform (5-Seed)": (
            eval_data["seed_averaged_30_6j"]["summary"]["Residual Uniform-SAC-NMPC"]["success_pct"]["mean"],
            eval_data["seed_averaged_30_6j"]["summary"]["Residual Uniform-SAC-NMPC"]["constraint_violations"]["mean"],
        ),
    }
    for m_disp in ["NMPC-only", "PSO", "IBUR", "SPOC", "Direct QiER-SAC-NMPC", "Direct Uniform-SAC-NMPC", "Wang PPO-NMPC"]:
        recs = s42_raw[m_disp]
        short = {
            "Direct QiER-SAC-NMPC": "Direct QiER",
            "Direct Uniform-SAC-NMPC": "Direct Uniform",
            "Wang PPO-NMPC": "Wang PPO-NMPC",
        }.get(m_disp, m_disp)
        per_map[short] = np.asarray([r["ee_mbit_per_kj"] for r in recs], dtype=np.float64)
        sm = eval_data["randomized_30_6j"]["summary"][m_disp]
        stats_meta[short] = (sm["success_pct"]["mean"], sm["constraint_violations"]["mean"])
    return per_map, stats_meta, all_q_betas, all_q_max_betas


def plot_fig_30map_comparison(eval_data: dict, out_dirs: list[Path]) -> tuple[list[float], list[float]]:
    """
    Fig 2: Horizontal paired box + strip plot of Energy Efficiency across all 30 unseen
    randomized 6-jammer maps (Seeds 500-529), annotated with success rates and violations.
    """
    per_map, stats_meta, all_q_betas, all_q_max_betas = _get_5seed_per_map_ee(eval_data)

    order = [
        "Wang PPO-NMPC",
        "Direct QiER",
        "Direct Uniform",
        "IBUR",
        "PSO",
        "SPOC",
        "NMPC-only",
        "Residual Uniform (5-Seed)",
        "Residual QiER (5-Seed)",
    ]
    colors = [
        "#999999",
        COL_ORANGE,
        "#E69F00",
        COL_PURPLE,
        "#8c564b",
        "#666666",
        COL_NMPC,
        COL_UNIF,
        COL_QIER,
    ]

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.85))
    y_pos = np.arange(len(order))
    data_list = [per_map[m] for m in order]

    bp = ax.boxplot(
        data_list,
        positions=y_pos,
        vert=False,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"color": "#444444", "linewidth": 1.0},
        capprops={"color": "#444444", "linewidth": 1.0},
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.2)

    rng = np.random.default_rng(42)
    for idx, (m, col) in enumerate(zip(order, colors)):
        vals = per_map[m]
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(vals, np.full_like(vals, y_pos[idx]) + jitter, color=col, s=13, alpha=0.68, linewidths=0.0, zorder=4)
        mean_v = float(np.mean(vals))
        ax.plot(mean_v, y_pos[idx], marker="D", color="#111111", markersize=4.2, zorder=5)

    nmpc_mean = float(np.mean(per_map["NMPC-only"]))
    ax.axvline(nmpc_mean, color=COL_NMPC, linestyle="--", linewidth=1.25, alpha=0.85, label=f"NMPC-only Mean ({nmpc_mean:.3f})")

    max_x = max(float(np.max(v)) for v in data_list)
    annot_x = max_x + 0.35
    ax.set_xlim(0.2, annot_x + 2.60)
    ax.set_ylim(-0.65, len(order) + 0.15)
    annot_bbox = {"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.3}
    ax.text(
        annot_x,
        len(order) - 0.35,
        "Succ% | Viols/ep | Mean EE",
        fontsize=7.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#222222",
        bbox=annot_bbox,
        zorder=6,
    )
    for idx, m in enumerate(order):
        succ_m, viol_m = stats_meta[m]
        ee_m = float(np.mean(per_map[m]))
        fw = "bold" if "Residual" in m else "normal"
        col_txt = COL_QIER if "QiER" in m and "Residual" in m else "#222222"
        ax.text(
            annot_x,
            y_pos[idx],
            f"{succ_m:5.1f}% | {viol_m:4.2f} | {ee_m:5.3f}",
            fontsize=7.6,
            fontweight=fw,
            va="center",
            ha="left",
            color=col_txt,
            bbox=annot_bbox,
            zorder=6,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(order, fontsize=8.3)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_xlabel("Mission Energy Efficiency (Mbit/kJ)")
    ax.set_title("Paired 30-Scenario Unseen 6-Jammer Generalization (Seeds 500–529)", pad=10)
    fig.tight_layout()
    for d in out_dirs:
        save_ieee_fig(fig, d / "fig_residual_30map_comparison")
    plt.close(fig)
    return all_q_betas, all_q_max_betas


def _select_highest_gain_seed(eval_data: dict) -> int:
    """Picks the highest-EE-gain unseen 6j map for s42 Residual QiER vs live v4 NMPC-only."""
    raw = eval_data["randomized_30_6j"]["raw_records"]
    q_recs = raw["Residual QiER-SAC-NMPC"]
    b_recs = raw["NMPC-only"]
    best = max(zip(q_recs, b_recs), key=lambda pair: pair[0]["ee_mbit_per_kj"] - pair[1]["ee_mbit_per_kj"])
    return int(best[0]["scenario_seed"])


def plot_fig_beta_trajectory(out_dirs: list[Path], target_seed: int = 523) -> dict:
    """
    Fig 3: Detailed rollout of weights/residual_qier_sac_6j_s42.pt vs live v4 NMPC-only
    on the highest-EE-gain unseen 6-jammer map, showing (a) 2D trajectory with
    directional jammers and IoT node, and (b) beta_t vs instantaneous throughput.
    """
    cfg_res = make_residual_config(num_jammers=6, max_steps=600)
    cfg_base = SimConfig(num_jammers=6, max_steps=600, w_e=0.0)

    # 1. Rollout Residual QiER s42
    env_r = UAVTrajectoryEnv(cfg=cfg_res, include_battery_obs=True, enforce_battery_limit=True, include_prior_obs=True, randomize_scenario=True, seed=target_seed)
    obs, _ = env_r.reset(seed=target_seed, options={"randomize_scenario": True})
    agent, _, _, _ = load_residual_checkpoint(Path("weights/residual_qier_sac_6j_s42.pt"), default_obs_dim=52)
    tr_r = NMPCTracker(NMPCParams.from_sim_config(cfg_res), solver_mode="projected")

    pos_r = [env_r.uav.pos.copy()]
    t_r, beta_r, mbps_r = [], [], []
    done = False
    while not done:
        act = agent.get_action(obs, deterministic=True)
        u_tot, b_t, _ = combine_gated_action(u_nom(env_r), act)
        a_cmd, _, _ = tr_r.solve(env_r.uav.pos, env_r.uav.vel, build_horizon_p_ref(env_r.uav.pos, u_tot, cfg_res.n_mpc, cfg_res.l_step))
        obs, _, term, trunc, info = env_r.step_with_acc(a_cmd)
        pos_r.append(info["pos"].copy())
        t_r.append(info["step"] * cfg_res.dt)
        beta_r.append(b_t)
        mbps_r.append(info["data_mbit"] / cfg_res.dt)
        done = term or trunc
    res_data = float(info["total_data_mbit"])
    res_ee = res_data / max(1e-6, float(info["total_energy_kj"]))
    j_pos = env_r.jammer_fleet.positions.copy()
    j_beams = env_r.jammer_fleet.beams.copy()
    p_iot = env_r.p_iot.copy()

    # 2. Rollout NMPC-only
    env_b = UAVTrajectoryEnv(cfg=cfg_base, include_battery_obs=False, enforce_battery_limit=False, randomize_scenario=True, seed=target_seed)
    env_b.reset(seed=target_seed, options={"randomize_scenario": True})
    base = NMPCOnlyBaseline(cfg=cfg_base, seed=target_seed, solver_mode="projected")
    pos_b = [env_b.uav.pos.copy()]
    done = False
    while not done:
        a_cmd, _ = base.select_acceleration(env_b)
        _, _, term, trunc, info_b = env_b.step_with_acc(a_cmd)
        pos_b.append(info_b["pos"].copy())
        done = term or trunc
    base_data = float(info_b["total_data_mbit"])
    base_ee = base_data / max(1e-6, float(info_b["total_energy_kj"]))

    pos_r_arr = np.asarray(pos_r)
    pos_b_arr = np.asarray(pos_b)
    t_arr = np.asarray(t_r)
    beta_arr = np.asarray(beta_r)
    mbps_arr = np.asarray(mbps_r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.25))

    # Panel (a): Top-down XY geometry + high-beta overlay
    ax1.plot(pos_b_arr[:, 0], pos_b_arr[:, 1], color=COL_NMPC, linestyle="--", linewidth=1.7, label=f"NMPC-only ({base_ee:.2f} Mbit/kJ)")
    ax1.plot(pos_r_arr[:, 0], pos_r_arr[:, 1], color=COL_QIER, linestyle="-", linewidth=2.0, label=f"Residual QiER ({res_ee:.2f} Mbit/kJ)")
    beta_thresh = 0.25
    hi_mask = beta_arr >= beta_thresh
    if np.any(hi_mask):
        hi_pts = pos_r_arr[1:][hi_mask]
        ax1.scatter(hi_pts[:, 0], hi_pts[:, 1], color=COL_ORANGE, s=24, zorder=8, label=r"High-Gate Dip ($\beta_t \geq 0.25$)")

    ax1.scatter(cfg_res.p_start[0], cfg_res.p_start[1], color="#2ca02c", s=50, marker="o", zorder=8, label=r"Start $p_0$")
    ax1.scatter(cfg_res.p_dest[0], cfg_res.p_dest[1], color="#d62728", s=80, marker="*", zorder=8, label=r"Dest $p_f$")
    ax1.scatter(p_iot[0], p_iot[1], color=COL_UNIF, s=52, marker="^", zorder=9, label="IoT Node")
    ax1.scatter(j_pos[:, 0], j_pos[:, 1], color="#d62728", s=38, marker="v", zorder=8, label="Jammers (6)")

    # Draw 25 deg beam sectors around final jammer positions
    half_th = np.radians(cfg_res.theta_th_deg)
    for m in range(len(j_pos)):
        ang = float(np.arctan2(j_beams[m, 1], j_beams[m, 0]))
        thetas = np.linspace(ang - half_th, ang + half_th, 16)
        poly_x = [j_pos[m, 0]] + list(j_pos[m, 0] + 150.0 * np.cos(thetas))
        poly_y = [j_pos[m, 1]] + list(j_pos[m, 1] + 150.0 * np.sin(thetas))
        ax1.fill(poly_x, poly_y, color="#d62728", alpha=0.11, edgecolor="#d62728", linewidth=0.5)

    ax1.set_xlabel("X Position (m)")
    ax1.set_ylabel("Y Position (m)")
    ax1.set_xlim(0, 1020)
    ax1.set_ylim(0, 1040)
    ax1.set_title(f"(a) Seed {target_seed} Deconfliction & IoT Pass")
    ax1.legend(loc="lower right", fontsize=6.7, ncol=1, framealpha=0.95)

    # Panel (b): beta_t vs instantaneous throughput Mbps
    l1 = ax2.plot(t_arr, beta_arr, color=COL_QIER, linewidth=1.8, label=r"Trust Gate $\beta_t$")
    ax2.fill_between(t_arr, 0.0, beta_arr, color=COL_QIER, alpha=0.15)
    ax2.set_xlabel("Mission Time $t$ (s)")
    ax2.set_ylabel(r"Trust Gate $\beta_t \in [0, 1]$", color=COL_QIER)
    ax2.tick_params(axis="y", labelcolor=COL_QIER)
    beta_top = max(0.35, float(np.max(beta_arr)) * 1.22)
    ax2.set_ylim(-0.02, beta_top)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    l2 = ax2_r.plot(t_arr, mbps_arr, color=COL_UNIF, linestyle="--", linewidth=1.45, label="Instantaneous Rate (Mbps)")
    ax2_r.fill_between(t_arr, 0.0, mbps_arr, color=COL_UNIF, alpha=0.12)
    ax2_r.set_ylabel("Uplink Rate (Mbps)", color=COL_UNIF)
    ax2_r.tick_params(axis="y", labelcolor=COL_UNIF)
    mbps_top = max(1.0, float(np.max(mbps_arr)) * 1.22)
    ax2_r.set_ylim(0.0, mbps_top)

    ax2.set_title(f"(b) Selective Gating Over IoT Hotspot (Seed {target_seed})")
    lines = l1 + l2
    lbls = [ln.get_label() for ln in lines]
    ax2.legend(lines, lbls, loc="upper left", fontsize=7.3)

    fig.tight_layout()
    for d in out_dirs:
        save_ieee_fig(fig, d / "fig_residual_beta_trajectory")
    plt.close(fig)
    return {
        "target_seed": target_seed,
        "res_data_mbit": res_data,
        "res_ee": res_ee,
        "base_data_mbit": base_data,
        "base_ee": base_ee,
        "mean_beta": float(np.mean(beta_arr)),
        "max_beta": float(np.max(beta_arr)),
        "high_gate_steps": int(np.sum(hi_mask)),
        "max_mbps": float(np.max(mbps_arr)),
    }


def main():
    apply_ieee_style()
    eval_data = json.loads(Path("experiments/residual_eval_results.json").read_text(encoding="utf-8"))
    out_dirs = _export_dirs()
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    val15_ref_ee = float(eval_data.get("nmpc_only_val15_ee", 3.0434))
    best_seed = _select_highest_gain_seed(eval_data)

    s1 = plot_fig_learning_curves(out_dirs, val15_ref_ee=val15_ref_ee)
    all_q_betas, _ = plot_fig_30map_comparison(eval_data, out_dirs)
    s3 = plot_fig_beta_trajectory(out_dirs, target_seed=best_seed)

    print("Generated Phase 1 Residual IEEE figures in paper/figures/ and experiments/residual_figures/:")
    for stem in ["fig_residual_learning_curves", "fig_residual_30map_comparison", "fig_residual_beta_trajectory"]:
        for ext in [".pdf", ".png"]:
            p = Path("paper/figures") / f"{stem}{ext}"
            print(f"  - {p.as_posix()} ({p.stat().st_size / 1024:.1f} KB)")
    print("Learning curve summary:", json.dumps(s1, indent=2))
    print(f"5-seed 150-rollout QiER mean_beta range: [{min(all_q_betas):.3f}, {max(all_q_betas):.3f}], mean={np.mean(all_q_betas):.3f}")
    print(f"Seed {best_seed} rollout summary:", json.dumps(s3, indent=2))


if __name__ == "__main__":
    main()
