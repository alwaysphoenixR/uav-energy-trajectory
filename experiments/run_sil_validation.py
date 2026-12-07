"""
Module: experiments.run_sil_validation
Deployment-Oriented Closed-Loop SIL Impairment-Injection Validation (Wang et al. 2026 Scenario A)
on the 6-jammer benchmark (Nominal 6j Seed 42 + 10-map OOD sweep Seeds 500-509), zero retraining.

Injected impairments per slot (paired identically across controllers via seeded RNG):
  1. Localization noise: additive Gaussian (std = 2.5 m) + random-walk bias drift (std = 0.02 m/step)
  2. Communication packet drop: 10% Bernoulli drop (Zero-Order Hold on last valid acceleration command)
  3. Actuation pipeline: 2-step control delay FIFO + 1st-order actuator lag (alpha = 0.65, scale = 0.92)
  4. Extended horizon: max_steps = 1200 (240.0 s)

Saves:
  - experiments/sil_validation_results.json
  - experiments/sil_validation_summary.md
  - paper/figures/fig_sil_validation.{pdf,png}
  - experiments/thesis_figures/fig_sil_validation.{pdf,png}
"""
from collections import deque
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from controllers.geometric_prior import nominal_target, build_horizon_p_ref
from agents.sac_agent import SACAgent
from experiments.eval_residual import load_residual_checkpoint, _mean_ci95
from train_residual_sac import make_residual_config, combine_gated_action
from utils.ieee_plot_style import apply_ieee_style, save_ieee_fig, DOUBLE_COL_W


SIL_SEEDS_10 = list(range(500, 510))
SIL_SEEDS_5_AGENTS = [42, 2032, 2033, 2034, 2035]


def _compute_sensed_obs_and_prior(env: UAVTrajectoryEnv, p_meas: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Reconstructs the Markovian observation and geometric nominal direction using
    sensor-corrupted UAV position p_meas instead of ground-truth env.uav.pos.
    """
    cfg = env.cfg
    v_norm = env.uav.vel / cfg.v_max
    rel_iot = (p_meas - env.p_iot) / env.d_mis
    rel_dest = (p_meas - cfg.p_dest_arr) / env.d_mis

    jam_indices = range(cfg.num_jammers)
    if env.include_prior_obs:
        jam_dists = [float(np.linalg.norm(p_meas - env.jammer_fleet.positions[m])) for m in jam_indices]
        jam_indices = list(np.argsort(jam_dists))

    jam_parts = []
    for m in jam_indices:
        jam_parts.append((p_meas - env.jammer_fleet.positions[m]) / env.d_mis)
        jam_parts.append(env.jammer_fleet.beams[m])

    obs_parts = [v_norm, rel_iot, rel_dest, *jam_parts]
    if env.include_battery_obs:
        obs_parts.append(np.array([env.uav.remaining_battery_ratio], dtype=np.float64))

    target = nominal_target(env)
    vec_nom = target - p_meas
    dist_nom = float(np.linalg.norm(vec_nom))
    u_nom_meas = np.clip(vec_nom / max(1e-6, dist_nom), -1.0, 1.0).astype(np.float64)

    if env.include_prior_obs:
        quota_ratio = min(env.total_data_mbit / max(1e-6, cfg.r_required_mbit), 1.0)
        unclipped_data = min(env.total_data_mbit / 50.0, 2.0)
        dist_iot = float(np.linalg.norm(p_meas - env.p_iot))
        iot_prox = float(np.exp(-dist_iot / 150.0))
        obs_parts.append(u_nom_meas)
        obs_parts.append(np.array([quota_ratio, unclipped_data, iot_prox], dtype=np.float64))

    obs_meas = np.concatenate(obs_parts).astype(np.float32)
    return obs_meas, u_nom_meas, dist_nom


def _load_direct_qier_6j(ckpt_path: Path) -> SACAgent:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    obs_dim = int(sd["actor.net.0.weight"].shape[1])
    hidden_dim = int(sd["actor.net.0.weight"].shape[0])
    act_dim = int(sd["actor.mean_head.bias"].shape[0])
    agent = SACAgent(state_dim=obs_dim, action_dim=act_dim, hidden_dim=hidden_dim, device="cpu")
    agent.load_state_dict(sd)
    agent.eval()
    return agent


def rollout_sil_episode(
    controller_kind: str,
    scen_seed: int,
    randomize: bool,
    impair_seed: int,
    agent: SACAgent | None = None,
    max_steps: int = 1200,
    pos_noise_std: float = 2.5,
    bias_drift_std: float = 0.02,
    packet_drop_prob: float = 0.10,
    control_delay_steps: int = 2,
    actuator_alpha: float = 0.65,
    actuator_scale: float = 0.92,
    record_trace: bool = False,
) -> dict:
    """Executes one closed-loop SIL impairment episode without retraining."""
    if controller_kind == "residual_qier":
        cfg = make_residual_config(num_jammers=6, max_steps=max_steps)
        env = UAVTrajectoryEnv(
            cfg=cfg, include_battery_obs=True, enforce_battery_limit=True, include_prior_obs=True,
            randomize_scenario=randomize, seed=scen_seed,
        )
    elif controller_kind == "direct_qier":
        cfg = SimConfig(num_jammers=6, max_steps=max_steps, w_e=0.12, w_ee=2.0, ee_norm=120.0, ee_data_cap_mbit=34.0)
        env = UAVTrajectoryEnv(
            cfg=cfg, include_battery_obs=True, enforce_battery_limit=True, include_prior_obs=False,
            randomize_scenario=randomize, seed=scen_seed,
        )
    elif controller_kind == "nmpc_only":
        cfg = SimConfig(num_jammers=6, max_steps=max_steps, w_e=0.0)
        env = UAVTrajectoryEnv(
            cfg=cfg, include_battery_obs=False, enforce_battery_limit=False, include_prior_obs=False,
            randomize_scenario=randomize, seed=scen_seed,
        )
    else:
        raise ValueError(f"Unknown controller_kind: {controller_kind}")

    env.reset(seed=scen_seed, options={"randomize_scenario": randomize})
    tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode="projected")
    rng = np.random.default_rng(impair_seed)

    bias = np.zeros(3, dtype=np.float64)
    last_valid_a = np.zeros(3, dtype=np.float64)
    delay_fifo = deque([np.zeros(3, dtype=np.float64) for _ in range(control_delay_steps)], maxlen=control_delay_steps)
    a_act = np.zeros(3, dtype=np.float64)

    drops = 0
    steps = 0
    betas = []
    speeds = [float(np.linalg.norm(env.uav.vel))]
    acc_norms = []
    z_vals = [float(env.uav.pos[2])]

    trace = None
    if record_trace:
        trace = {
            "t": [0.0],
            "pos": [env.uav.pos.copy()],
            "data_cum_mbit": [0.0],
            "mbps": [0.0],
            "sinr_db": [float(env.channel.compute_slot_throughput(
                env.uav.pos, env.p_iot, env.jammer_fleet.positions, env.jammer_fleet.beams, cfg.dt
            )[1])],
            "beta_t": [0.0],
        }

    done = False
    last_info = {}
    while not done:
        steps += 1
        # 1. Localization sensor impairment: Gaussian noise + random-walk drift bias
        bias = bias + rng.normal(0.0, bias_drift_std, size=3)
        p_meas = env.uav.pos + bias + rng.normal(0.0, pos_noise_std, size=3)
        obs_meas, u_nom_meas, dist_nom = _compute_sensed_obs_and_prior(env, p_meas)

        # 2. High-level policy + low-level live v4 projected-gradient NMPC tracker
        if controller_kind == "residual_qier":
            assert agent is not None
            act4 = agent.get_action(obs_meas, deterministic=True)
            u_tot, b_t, _ = combine_gated_action(u_nom_meas, act4)
            betas.append(float(b_t))
            p_ref = build_horizon_p_ref(p_meas, u_tot, cfg.n_mpc, cfg.l_step)
            a_cmd, _, _ = tracker.solve(p_meas, env.uav.vel, p_ref)
        elif controller_kind == "direct_qier":
            assert agent is not None
            u_dir = agent.get_action(obs_meas, deterministic=True)
            b_t = 1.0
            p_ref = build_horizon_p_ref(p_meas, u_dir, cfg.n_mpc, cfg.l_step)
            a_cmd, _, _ = tracker.solve(p_meas, env.uav.vel, p_ref)
        else:
            b_t = 0.0
            p_ref = build_horizon_p_ref(p_meas, u_nom_meas, cfg.n_mpc, cfg.l_step, dist_cap=dist_nom)
            a_cmd, _, _ = tracker.solve(p_meas, env.uav.vel, p_ref)

        # 3. Packet drop (10% ZOH last valid command)
        if rng.random() < packet_drop_prob:
            drops += 1
            a_rx = last_valid_a.copy()
        else:
            a_rx = a_cmd.copy()
            last_valid_a = a_cmd.copy()

        # 4. 2-step control delay FIFO
        a_delayed = delay_fifo[0].copy()
        delay_fifo.append(a_rx)

        # 5. First-order actuator lag (alpha=0.65, scale=0.92)
        a_act = actuator_alpha * (actuator_scale * a_delayed) + (1.0 - actuator_alpha) * a_act

        obs_true, _, term, trunc, last_info = env.step_with_acc(a_act)
        _ = obs_true
        speeds.append(float(np.linalg.norm(last_info["vel"])))
        acc_norms.append(float(np.linalg.norm(last_info["acc"])))
        z_vals.append(float(last_info["pos"][2]))

        if record_trace and trace is not None:
            trace["t"].append(float(last_info["step"]) * cfg.dt)
            trace["pos"].append(last_info["pos"].copy())
            trace["data_cum_mbit"].append(float(last_info["total_data_mbit"]))
            trace["mbps"].append(float(last_info["data_mbit"]) / cfg.dt)
            trace["sinr_db"].append(float(last_info["sinr_db"]))
            trace["beta_t"].append(float(b_t))

        done = term or trunc

    tot_data = float(last_info.get("total_data_mbit", 0.0))
    tot_energy = float(last_info.get("total_energy_kj", 0.0))
    res = {
        "scenario_seed": int(scen_seed),
        "success_pct": 100.0 if last_info.get("reached_dest", False) else 0.0,
        "total_data_mbit": tot_data,
        "total_energy_kj": tot_energy,
        "ee_mbit_per_kj": tot_data / max(1e-6, tot_energy),
        "steps": int(steps),
        "mission_time_s": float(steps) * cfg.dt,
        "measured_pkt_loss_pct": 100.0 * drops / max(1, steps),
        "constraint_violations": int(last_info.get("violation_count", 0)),
        "min_z_m": float(min(z_vals)),
        "max_z_m": float(max(z_vals)),
        "peak_speed_mps": float(max(speeds)),
        "peak_acc_mps2": float(max(acc_norms)) if acc_norms else 0.0,
        "mean_beta": float(np.mean(betas)) if betas else 0.0,
        "max_beta": float(np.max(betas)) if betas else 0.0,
    }
    if record_trace and trace is not None:
        res["trace"] = {k: np.asarray(v) for k, v in trace.items()}
        res["p_iot"] = env.p_iot.copy()
        res["j_pos"] = env.jammer_fleet.positions.copy()
        res["j_beams"] = env.jammer_fleet.beams.copy()
        res["cfg"] = cfg
    return res


def _summarize_sweep(records: list[dict]) -> dict:
    keys = [
        "success_pct", "total_data_mbit", "total_energy_kj", "ee_mbit_per_kj",
        "steps", "measured_pkt_loss_pct", "constraint_violations",
        "min_z_m", "max_z_m", "peak_speed_mps", "peak_acc_mps2", "mean_beta", "max_beta",
    ]
    return {k: _mean_ci95([r[k] for r in records]) for k in keys}


def _draw_jammer_cone(ax, p_jam: np.ndarray, d_beam: np.ndarray, theta_deg: float = 25.0, height: float = 100.0):
    d_unit = np.asarray(d_beam, dtype=np.float64)
    d_unit = d_unit / max(1e-6, float(np.linalg.norm(d_unit)))
    if abs(d_unit[2]) < 0.25:
        d_unit = np.array([d_unit[0], d_unit[1], 0.65], dtype=np.float64)
        d_unit /= np.linalg.norm(d_unit)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d_unit[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d_unit, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d_unit, e1)
    tan_th = np.tan(np.radians(theta_deg))
    s_max = min(135.0, height / max(0.3, abs(d_unit[2])))
    S, Phi = np.meshgrid(np.linspace(0.0, s_max, 12), np.linspace(0.0, 2.0 * np.pi, 22))
    R = S * tan_th
    X = p_jam[0] + S * d_unit[0] + R * (np.cos(Phi) * e1[0] + np.sin(Phi) * e2[0])
    Y = p_jam[1] + S * d_unit[1] + R * (np.cos(Phi) * e1[1] + np.sin(Phi) * e2[1])
    Z = np.clip(p_jam[2] + S * d_unit[2] + R * (np.cos(Phi) * e1[2] + np.sin(Phi) * e2[2]), 0.0, 108.0)
    ax.plot_surface(X, Y, Z, color="#d62728", alpha=0.10, linewidth=0, shade=False)


def plot_sil_figure(nom_traces: dict[str, dict], out_dirs: list[Path]) -> None:
    apply_ieee_style()
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.30))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.22, 1.0], hspace=0.38, wspace=0.32)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1])

    rep = nom_traces["Residual QiER (Seed 42)"]
    cfg = rep["cfg"]
    ax3d.scatter(*cfg.p_start, color="#2ca02c", s=65, marker="o", label=r"Start $p_0$", zorder=10)
    ax3d.scatter(*cfg.p_dest, color="#d62728", s=95, marker="*", label=r"Dest $p_f$", zorder=10)
    ax3d.scatter(*rep["p_iot"], color="#0072B2", s=70, marker="^", label="IoT Node", zorder=10)
    j_pos = rep["j_pos"]
    j_beams = rep["j_beams"]
    ax3d.scatter(j_pos[:, 0], j_pos[:, 1], j_pos[:, 2], color="#d62728", marker="v", s=38, label="Jammers (6)")
    for m in range(len(j_pos)):
        _draw_jammer_cone(ax3d, j_pos[m], j_beams[m], theta_deg=cfg.theta_th_deg)

    styles = {
        "Residual QiER (Seed 42)": ("#009E73", "-", 2.1, "Residual QiER (SIL)"),
        "NMPC-only (v4)": ("#4D4D4D", "--", 1.6, "NMPC-only (SIL)"),
        "Direct QiER (6j)": ("#D55E00", "-.", 1.5, "Direct QiER (SIL)"),
    }
    for k, (col, ls, lw, lbl) in styles.items():
        if k not in nom_traces:
            continue
        pos = nom_traces[k]["trace"]["pos"]
        ax3d.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax3d.set_xlabel("X (m)", labelpad=4)
    ax3d.set_ylabel("Y (m)", labelpad=4)
    ax3d.set_zlabel("Altitude Z (m)", labelpad=5)
    ax3d.set_xlim(0, 1000)
    ax3d.set_ylim(0, 1020)
    ax3d.set_zlim(0, 108)
    ax3d.view_init(elev=24, azim=-122)
    ax3d.set_title("(a) 3D SIL Trajectory Under Impairments", pad=6)
    ax3d.legend(loc="upper center", bbox_to_anchor=(0.50, -0.02), ncol=2, fontsize=6.6, frameon=True)

    # Panel (b) top: Cumulative Data (Mbit) + Residual Instantaneous Rate (Mbps)
    t_res = rep["trace"]["t"]
    max_cum_d = max(float(np.max(nom_traces[k]["trace"]["data_cum_mbit"])) for k in styles if k in nom_traces)
    for k, (col, ls, lw, lbl) in styles.items():
        if k not in nom_traces:
            continue
        tr = nom_traces[k]["trace"]
        ax_top.plot(tr["t"], tr["data_cum_mbit"], color=col, linestyle=ls, linewidth=lw, label=lbl.replace(" (SIL)", ""))
    ax_top.axhline(cfg.r_required_mbit, color="#d62728", linestyle=":", linewidth=1.1, label=r"$R_{\mathrm{req}}=4$ Mbit")
    ax_top.set_ylabel("Cum. Data (Mbit)")
    ax_top.set_ylim(0.0, max_cum_d * 1.15)
    ax_top.set_title("(b) Cumulative Data & Instantaneous Rate")
    ax_top.tick_params(labelbottom=False)
    ax_top_r = ax_top.twinx()
    ax_top_r.grid(False)
    l_rate = ax_top_r.plot(
        t_res, rep["trace"]["mbps"], color="#0072B2", linestyle=":", linewidth=1.35, alpha=0.85, label="QiER Rate (Mbps)"
    )
    ax_top_r.set_ylabel("Rate (Mbps)", color="#0072B2")
    ax_top_r.tick_params(axis="y", labelcolor="#0072B2")
    ax_top_r.set_ylim(0.0, max(2.0, float(np.max(rep["trace"]["mbps"])) * 1.25))

    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_top_r.get_legend_handles_labels()
    ax_top.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.985, 0.54), fontsize=6.0, ncol=1, framealpha=0.95)

    # Panel (c) bottom: Trust gate beta_t + Instantaneous SINR (dB)
    l_beta = ax_bot.plot(t_res, rep["trace"]["beta_t"], color="#009E73", linewidth=1.7, label=r"Trust Gate $\beta_t$")
    ax_bot.fill_between(t_res, 0.0, rep["trace"]["beta_t"], color="#009E73", alpha=0.14)
    ax_bot.set_xlabel("Mission Time $t$ (s)")
    ax_bot.set_ylabel(r"Gate $\beta_t \in [0, 1]$", color="#009E73")
    ax_bot.tick_params(axis="y", labelcolor="#009E73")
    ax_bot.set_ylim(-0.02, max(0.35, float(np.max(rep["trace"]["beta_t"])) * 1.25))

    ax_bot_r = ax_bot.twinx()
    ax_bot_r.grid(False)
    sinr_vals = rep["trace"]["sinr_db"]
    l_sinr = ax_bot_r.plot(t_res, sinr_vals, color="#7570b3", linestyle="--", linewidth=1.25, alpha=0.88, label="SINR (dB)")
    ax_bot_r.set_ylabel("SINR (dB)", color="#7570b3")
    ax_bot_r.tick_params(axis="y", labelcolor="#7570b3")
    s_min, s_max = float(np.min(sinr_vals)), float(np.max(sinr_vals))
    ax_bot_r.set_ylim(s_min - 3.0, s_max + 0.25 * max(5.0, s_max - s_min))
    ax_bot.set_title(r"(c) Trust Gate $\beta_t$ & Instantaneous SINR")
    ax_bot.legend(l_beta + l_sinr, [l_beta[0].get_label(), l_sinr[0].get_label()], loc="upper left", fontsize=6.6, framealpha=0.92)

    fig.subplots_adjust(bottom=0.22, top=0.93, left=0.095, right=0.93)
    for d in out_dirs:
        save_ieee_fig(fig, d / "fig_sil_validation")
    plt.close(fig)


def _format_summary_md(nom_rows: dict, sweep_rows: dict) -> str:
    lines = [
        "# Closed-Loop Impairment-Injection SIL Validation Summary (6 Jammers)",
        "",
        "Injected SIL impairments: pos Gaussian noise (std=2.5 m) + random-walk drift (std=0.02 m/step), "
        "10% packet drop (ZOH), 2-step control delay, 1st-order actuator lag (alpha=0.65, scale=0.92), horizon <= 1200 steps.",
        "",
        "## (a) Nominal 6-Jammer Scenario (Seed 42)",
        "",
        "| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Steps | Pkt Loss (%) | Viols | Alt. Env (m) | Peak v / a | mean / max beta |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in nom_rows.items():
        alt = f"[{r['min_z_m']:.1f}, {r['max_z_m']:.1f}]"
        pva = f"{r['peak_speed_mps']:.2f} / {r['peak_acc_mps2']:.2f}"
        bstr = f"{r['mean_beta']:.3f} / {r['max_beta']:.3f}" if "Residual" in name else "--"
        lines.append(
            f"| {name} | {r['success_pct']:.1f}% | {r['total_data_mbit']:.2f} | {r['total_energy_kj']:.2f} | "
            f"{r['ee_mbit_per_kj']:.3f} | {r['steps']} | {r['measured_pkt_loss_pct']:.1f}% | "
            f"{r['constraint_violations']} | {alt} | {pva} | {bstr} |"
        )
    lines.extend(
        [
            "",
            "## (b) 10-Map Unseen Randomized 6-Jammer Sweep (Seeds 500-509, Mean +- 95% CI)",
            "",
            "| Method | Succ. (%) | Data (Mbit) | Energy (kJ) | EE (Mbit/kJ) | Steps | Pkt Loss (%) | Viols | Alt. Env (m) | Peak v / a | mean / max beta |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for name, st in sweep_rows.items():
        alt = f"[{st['min_z_m']['mean']:.1f}, {st['max_z_m']['mean']:.1f}]"
        pva = f"{st['peak_speed_mps']['mean']:.2f} / {st['peak_acc_mps2']['mean']:.2f}"
        bstr = f"{st['mean_beta']['mean']:.3f} / {st['max_beta']['mean']:.3f}" if "Residual" in name else "--"
        lines.append(
            f"| {name} | {st['success_pct']['mean']:.1f} +- {st['success_pct']['ci95']:.1f} | "
            f"{st['total_data_mbit']['mean']:.2f} +- {st['total_data_mbit']['ci95']:.2f} | "
            f"{st['total_energy_kj']['mean']:.2f} +- {st['total_energy_kj']['ci95']:.2f} | "
            f"{st['ee_mbit_per_kj']['mean']:.3f} +- {st['ee_mbit_per_kj']['ci95']:.3f} | "
            f"{st['steps']['mean']:.1f} | {st['measured_pkt_loss_pct']['mean']:.1f}% | "
            f"{st['constraint_violations']['mean']:.2f} | {alt} | {pva} | {bstr} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="Regenerate fig_sil_validation from nominal traces only")
    args = parser.parse_args()

    wdir = Path("weights")
    res_agents = {}
    for s in ([42] if args.plot_only else SIL_SEEDS_5_AGENTS):
        ag, _, _, _ = load_residual_checkpoint(wdir / f"residual_qier_sac_6j_s{s}.pt", default_obs_dim=52)
        res_agents[s] = ag
    direct_ckpt = wdir / "proposed_qier_sac_6j.pt"
    direct_agent = _load_direct_qier_6j(direct_ckpt) if direct_ckpt.exists() else None

    # 1. Nominal 6-jammer Seed 42 SIL
    nom_traces = {}
    nom_rows = {}
    nom_traces["Residual QiER (Seed 42)"] = rollout_sil_episode(
        "residual_qier", scen_seed=42, randomize=False, impair_seed=9042, agent=res_agents[42], record_trace=True
    )
    nom_rows["Residual QiER (Seed 42)"] = {k: v for k, v in nom_traces["Residual QiER (Seed 42)"].items() if k not in ("trace", "p_iot", "j_pos", "j_beams", "cfg")}
    if args.plot_only:
        nom_traces["NMPC-only (v4)"] = rollout_sil_episode(
            "nmpc_only", scen_seed=42, randomize=False, impair_seed=9042, record_trace=True
        )
        if direct_agent is not None:
            nom_traces["Direct QiER (6j)"] = rollout_sil_episode(
                "direct_qier", scen_seed=42, randomize=False, impair_seed=9042, agent=direct_agent, record_trace=True
            )
        plot_sil_figure(nom_traces, [Path("paper/figures"), Path("experiments/thesis_figures")])
        print("Regenerated fig_sil_validation in paper/figures/ and experiments/thesis_figures/")
        return

    # 5-seed nominal 6-jammer SIL average
    nom_5_recs = [
        nom_rows["Residual QiER (Seed 42)"] if s == 42 else rollout_sil_episode(
            "residual_qier", scen_seed=42, randomize=False, impair_seed=9042, agent=res_agents[s]
        )
        for s in SIL_SEEDS_5_AGENTS
    ]
    nom_rows["Residual QiER (5-Seed Mean)"] = {
        "scenario_seed": 42,
        "success_pct": float(np.mean([r["success_pct"] for r in nom_5_recs])),
        "total_data_mbit": float(np.mean([r["total_data_mbit"] for r in nom_5_recs])),
        "total_energy_kj": float(np.mean([r["total_energy_kj"] for r in nom_5_recs])),
        "ee_mbit_per_kj": float(np.mean([r["ee_mbit_per_kj"] for r in nom_5_recs])),
        "steps": int(round(float(np.mean([r["steps"] for r in nom_5_recs])))),
        "mission_time_s": float(np.mean([r["mission_time_s"] for r in nom_5_recs])),
        "measured_pkt_loss_pct": float(np.mean([r["measured_pkt_loss_pct"] for r in nom_5_recs])),
        "constraint_violations": float(np.mean([r["constraint_violations"] for r in nom_5_recs])),
        "min_z_m": float(np.min([r["min_z_m"] for r in nom_5_recs])),
        "max_z_m": float(np.max([r["max_z_m"] for r in nom_5_recs])),
        "peak_speed_mps": float(np.max([r["peak_speed_mps"] for r in nom_5_recs])),
        "peak_acc_mps2": float(np.max([r["peak_acc_mps2"] for r in nom_5_recs])),
        "mean_beta": float(np.mean([r["mean_beta"] for r in nom_5_recs])),
        "max_beta": float(np.max([r["max_beta"] for r in nom_5_recs])),
    }

    nom_traces["NMPC-only (v4)"] = rollout_sil_episode(
        "nmpc_only", scen_seed=42, randomize=False, impair_seed=9042, record_trace=True
    )
    nom_rows["NMPC-only (v4)"] = {k: v for k, v in nom_traces["NMPC-only (v4)"].items() if k not in ("trace", "p_iot", "j_pos", "j_beams", "cfg")}

    if direct_agent is not None:
        nom_traces["Direct QiER (6j)"] = rollout_sil_episode(
            "direct_qier", scen_seed=42, randomize=False, impair_seed=9042, agent=direct_agent, record_trace=True
        )
        nom_rows["Direct QiER (6j)"] = {k: v for k, v in nom_traces["Direct QiER (6j)"].items() if k not in ("trace", "p_iot", "j_pos", "j_beams", "cfg")}

    # 2. 10-map unseen sweep (seeds 500-509)
    sweep_raw = {}
    sweep_raw["Residual QiER (Seed 42)"] = [
        rollout_sil_episode("residual_qier", scen_seed=sc, randomize=True, impair_seed=9000 + sc, agent=res_agents[42])
        for sc in SIL_SEEDS_10
    ]
    # 5-seed Residual QiER across seeds 500-509 (averaged per map across 5 seeds for paired sweep)
    per_seed_10 = {}
    for s in SIL_SEEDS_5_AGENTS:
        if s == 42:
            per_seed_10[s] = sweep_raw["Residual QiER (Seed 42)"]
        else:
            per_seed_10[s] = [
                rollout_sil_episode("residual_qier", scen_seed=sc, randomize=True, impair_seed=9000 + sc, agent=res_agents[s])
                for sc in SIL_SEEDS_10
            ]
    avg_5_10 = []
    metric_names = [
        "success_pct", "total_data_mbit", "total_energy_kj", "ee_mbit_per_kj",
        "steps", "mission_time_s", "measured_pkt_loss_pct", "constraint_violations",
        "min_z_m", "max_z_m", "peak_speed_mps", "peak_acc_mps2", "mean_beta", "max_beta",
    ]
    for idx_m, sc in enumerate(SIL_SEEDS_10):
        rec = {"scenario_seed": sc}
        for mk in metric_names:
            vals = [per_seed_10[s][idx_m][mk] for s in SIL_SEEDS_5_AGENTS]
            if mk == "min_z_m":
                rec[mk] = float(np.min(vals))
            elif mk in ("max_z_m", "peak_speed_mps", "peak_acc_mps2", "max_beta"):
                rec[mk] = float(np.max(vals))
            else:
                rec[mk] = float(np.mean(vals))
        avg_5_10.append(rec)
    sweep_raw["Residual QiER (5-Seed)"] = avg_5_10

    sweep_raw["NMPC-only (v4)"] = [
        rollout_sil_episode("nmpc_only", scen_seed=sc, randomize=True, impair_seed=9000 + sc)
        for sc in SIL_SEEDS_10
    ]
    if direct_agent is not None:
        sweep_raw["Direct QiER (6j)"] = [
            rollout_sil_episode("direct_qier", scen_seed=sc, randomize=True, impair_seed=9000 + sc, agent=direct_agent)
            for sc in SIL_SEEDS_10
        ]

    sweep_summary = {name: _summarize_sweep(recs) for name, recs in sweep_raw.items()}

    out_payload = {
        "impairment_config": {
            "pos_noise_std_m": 2.5,
            "bias_drift_std_m_per_step": 0.02,
            "packet_drop_prob": 0.10,
            "control_delay_steps": 2,
            "actuator_alpha": 0.65,
            "actuator_scale": 0.92,
            "max_steps": 1200,
            "num_jammers": 6,
            "sweep_seeds": SIL_SEEDS_10,
        },
        "nominal_6j_s42": nom_rows,
        "sweep_10map_summary": sweep_summary,
        "sweep_10map_raw": sweep_raw,
    }
    json_path = Path("experiments/sil_validation_results.json")
    md_path = Path("experiments/sil_validation_summary.md")
    json_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    md_txt = _format_summary_md(nom_rows, sweep_summary)
    md_path.write_text(md_txt, encoding="utf-8")

    out_dirs = [Path("paper/figures"), Path("experiments/thesis_figures")]
    plot_sil_figure(nom_traces, out_dirs)
    print(md_txt)
    print(f"Saved {json_path}, {md_path}, and fig_sil_validation in paper/figures/ and experiments/thesis_figures/")


if __name__ == "__main__":
    main()
