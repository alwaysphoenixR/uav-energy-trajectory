"""
Module: experiments.plot_stage3_comparison
Generates IEEEtran publication figures (.pdf vector + 300 DPI .png) exported to both
paper/figures/ and experiments/stage3_figures/, auto-generates paper/tables/table_nominal_comparison.tex,
and prints the Markdown 8-method comparison table.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from utils.ieee_plot_style import (
    apply_ieee_style,
    save_ieee_fig,
    SINGLE_COL_W,
    DOUBLE_COL_W,
    IEEE_COLORS,
)


STYLES_8 = {
    "Proposed (QiER-SAC-NMPC)": {"color": IEEE_COLORS[1], "ls": "-", "lw": 2.3, "zorder": 8},
    "Ablation (Energy-SAC-NMPC, Uniform)": {"color": "#17becf", "ls": (0, (5, 1.5)), "lw": 1.8, "zorder": 7},
    "Wang et al. Repro (PPO-NMPC)": {"color": IEEE_COLORS[0], "ls": "--", "lw": 1.8, "zorder": 6},
    "NMPC-only": {"color": IEEE_COLORS[3], "ls": "-.", "lw": 1.5, "zorder": 5},
    "PPO-direct": {"color": IEEE_COLORS[2], "ls": ":", "lw": 1.7, "zorder": 3},
    "PSO": {"color": "#8c564b", "ls": (0, (3, 1, 1, 1)), "lw": 1.4, "zorder": 4},
    "IBUR": {"color": IEEE_COLORS[4], "ls": (0, (2, 1)), "lw": 1.3, "zorder": 2},
    "SPOC": {"color": IEEE_COLORS[5], "ls": (0, (6, 2)), "lw": 1.3, "zorder": 2},
}


def _export_both(fig, stem_name: str, out_dirs: list[Path]) -> None:
    for d in out_dirs:
        save_ieee_fig(fig, d / stem_name)
    plt.close(fig)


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
    S, Phi = np.meshgrid(np.linspace(0.0, s_max, 12), np.linspace(0.0, 2.0 * np.pi, 24))
    R = S * tan_th
    X = p_jam[0] + S * d_unit[0] + R * (np.cos(Phi) * e1[0] + np.sin(Phi) * e2[0])
    Y = p_jam[1] + S * d_unit[1] + R * (np.cos(Phi) * e1[1] + np.sin(Phi) * e2[1])
    Z = np.clip(p_jam[2] + S * d_unit[2] + R * (np.cos(Phi) * e1[2] + np.sin(Phi) * e2[2]), 0.0, 110.0)
    ax.plot_surface(X, Y, Z, color="#d62728", alpha=0.10, linewidth=0, shade=False)


def plot_fig_3d_trajectories(data: dict, out_dirs: list[Path]) -> None:
    cfg = data["config"]
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.9))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(*cfg["p_start"], color="#2ca02c", s=75, marker="o", label="Start $p_0$", zorder=10)
    ax.scatter(*cfg["p_dest"], color="#d62728", s=100, marker="*", label="Destination $p_f$", zorder=10)
    ax.scatter(*cfg["p_iot"], color="#1f77b4", s=80, marker="^", label="IoT Node", zorder=10)

    rep = data["methods"]["Proposed (QiER-SAC-NMPC)"]["telemetry"]
    j_pos = np.array(rep["jammer_final_positions"])
    j_beams = np.array(rep["jammer_final_beams"])
    ax.scatter(j_pos[:, 0], j_pos[:, 1], j_pos[:, 2], color="#d62728", marker="v", s=50, label="Predictive Jammers")
    for m in range(len(j_pos)):
        _draw_jammer_cone(ax, j_pos[m], j_beams[m], theta_deg=cfg["theta_th_deg"])

    keys_to_plot = [
        "Proposed (QiER-SAC-NMPC)",
        "Wang et al. Repro (PPO-NMPC)",
        "NMPC-only",
        "PSO",
        "SPOC",
    ]
    for k in keys_to_plot:
        pos = np.array(data["methods"][k]["telemetry"]["pos"])
        st = STYLES_8[k]
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label=k, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Altitude Z (m)")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1050)
    ax.set_zlim(0, 110)
    ax.set_title("3D Flight Trajectories Under Predictive Jamming (Seed 42)", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=7.5)
    ax.view_init(elev=25, azim=-122)
    _export_both(fig, "fig_3d_trajectories", out_dirs)


def plot_fig_velocity_profiles(data: dict, out_dirs: list[Path]) -> None:
    v_max = data["config"]["v_max"]
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.7))
    gs = GridSpec(3, 2, figure=fig, hspace=0.25, wspace=0.26)
    ax_tot = fig.add_subplot(gs[:, 0])
    ax_xyz = [fig.add_subplot(gs[i, 1]) for i in range(3)]
    comp_labels = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"$v_z$ (m/s)"]

    focus_methods = [
        "Proposed (QiER-SAC-NMPC)",
        "Ablation (Energy-SAC-NMPC, Uniform)",
        "Wang et al. Repro (PPO-NMPC)",
        "PSO",
        "SPOC",
        "PPO-direct",
    ]
    for m_name in focus_methods:
        tel = data["methods"][m_name]["telemetry"]
        t = np.array(tel["t"])
        vel = np.array(tel["vel"])
        spd = np.linalg.norm(vel, axis=1)
        st = STYLES_8[m_name]
        ax_tot.plot(t, spd, label=m_name, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])
        for c in range(3):
            ax_xyz[c].plot(t, vel[:, c], color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax_tot.axhline(v_max, color="#d62728", linestyle="--", linewidth=1.1, label=rf"$V_{{\max}}={v_max:.0f}$ m/s")
    ax_tot.set_xlabel("Mission Time (s)")
    ax_tot.set_ylabel(r"Total Speed $\|\mathbf{v}\|_2$ (m/s)")
    ax_tot.set_title("(a) Total Flight Speed")
    ax_tot.set_ylim(0, v_max + 2.2)

    for c in range(3):
        ax_xyz[c].set_ylabel(comp_labels[c])
        if c < 2:
            ax_xyz[c].tick_params(labelbottom=False)
    ax_xyz[0].set_title("(b) Velocity Components ($v_x, v_y, v_z$)")
    ax_xyz[-1].set_xlabel("Mission Time (s)")

    handles, labels = ax_tot.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=7.0)
    _export_both(fig, "fig_velocity_profiles", out_dirs)


def plot_fig_acceleration_profiles(data: dict, out_dirs: list[Path]) -> None:
    a_max = data["config"]["a_max"]
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.7))
    gs = GridSpec(3, 2, figure=fig, hspace=0.25, wspace=0.26)
    ax_tot = fig.add_subplot(gs[:, 0])
    ax_xyz = [fig.add_subplot(gs[i, 1]) for i in range(3)]
    comp_labels = [r"$a_x$ (m/s$^2$)", r"$a_y$ (m/s$^2$)", r"$a_z$ (m/s$^2$)"]

    focus_methods = [
        "Proposed (QiER-SAC-NMPC)",
        "Ablation (Energy-SAC-NMPC, Uniform)",
        "Wang et al. Repro (PPO-NMPC)",
        "PSO",
        "SPOC",
        "PPO-direct",
    ]
    for m_name in focus_methods:
        tel = data["methods"][m_name]["telemetry"]
        t = np.array(tel["t"])[1:]
        acc = np.array(tel["acc"])[1:]
        anorm = np.linalg.norm(acc, axis=1)
        st = STYLES_8[m_name]
        ax_tot.plot(t, anorm, label=m_name, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])
        for c in range(3):
            ax_xyz[c].plot(t, acc[:, c], color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax_tot.axhline(a_max, color="#d62728", linestyle="--", linewidth=1.1, label=rf"$A_{{\max}}={a_max:.0f}$ m/s$^2$")
    ax_tot.set_xlabel("Mission Time (s)")
    ax_tot.set_ylabel(r"Total Acceleration $\|\mathbf{a}\|_2$ (m/s$^2$)")
    ax_tot.set_title("(a) Total Control Acceleration")
    ax_tot.set_ylim(-0.2, a_max + 0.6)

    for c in range(3):
        ax_xyz[c].set_ylabel(comp_labels[c])
        if c < 2:
            ax_xyz[c].tick_params(labelbottom=False)
    ax_xyz[0].set_title("(b) Acceleration Components ($a_x, a_y, a_z$)")
    ax_xyz[-1].set_xlabel("Mission Time (s)")

    handles, labels = ax_tot.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=7.0)
    _export_both(fig, "fig_acceleration_profiles", out_dirs)


def plot_fig_data_and_energy(data: dict, out_dirs: list[Path]) -> None:
    fig, (ax_d, ax_e) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.0))
    r_req = data["config"]["r_required_mbit"]

    focus_methods = [
        "Proposed (QiER-SAC-NMPC)",
        "Ablation (Energy-SAC-NMPC, Uniform)",
        "Wang et al. Repro (PPO-NMPC)",
        "NMPC-only",
        "SPOC",
        "PPO-direct",
    ]
    for m_name in focus_methods:
        tel = data["methods"][m_name]["telemetry"]
        t = np.array(tel["t"])
        d_cum = np.array(tel["data_cum_mbit"])
        e_cum = np.array(tel["energy_cum_kj"])
        st = STYLES_8[m_name]
        ax_d.plot(t, d_cum, label=m_name, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])
        ax_e.plot(t, e_cum, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax_d.axhline(r_req, color="#d62728", linestyle="--", linewidth=1.1, label=rf"Quota $R_{{\mathrm{{req}}}}={r_req:.0f}$ Mbit")
    ax_d.set_xlabel("Mission Time (s)")
    ax_d.set_ylabel("Cumulative Data (Mbit)")
    ax_d.set_title("(a) Harvested IoT Uplink Data")

    ax_p = ax_e.twinx()
    tel_prop = data["methods"]["Proposed (QiER-SAC-NMPC)"]["telemetry"]
    ax_p.plot(
        np.array(tel_prop["t"]),
        np.array(tel_prop["power_w"]),
        color="#2ca02c",
        linestyle=":",
        alpha=0.55,
        linewidth=1.3,
        label="Proposed Power $P(t)$",
    )
    ax_p.set_ylabel("Instantaneous Power (W)", color="#2ca02c")
    ax_p.tick_params(axis="y", labelcolor="#2ca02c")
    ax_p.set_ylim(100, 185)
    ax_p.grid(False)

    ax_e.set_xlabel("Mission Time (s)")
    ax_e.set_ylabel("Cumulative Energy (kJ)")
    ax_e.set_title("(b) Propulsion Energy & Power")

    handles_d, labels_d = ax_d.get_legend_handles_labels()
    handles_p, labels_p = ax_p.get_legend_handles_labels()
    fig.legend(
        handles_d + handles_p,
        labels_d + labels_p,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        fontsize=6.9,
    )
    fig.tight_layout()
    _export_both(fig, "fig_data_and_energy", out_dirs)


def plot_fig_radar_comparison(data: dict, out_dirs: list[Path]) -> None:
    methods = [
        "Proposed (QiER-SAC-NMPC)",
        "Ablation (Energy-SAC-NMPC, Uniform)",
        "Wang et al. Repro (PPO-NMPC)",
        "NMPC-only",
        "PSO",
        "IBUR",
        "SPOC",
    ]
    axes_spec = [
        ("total_data_mbit", "Data (Mbit)", False),
        ("energy_efficiency_mbit_per_kj", "EE (Mbit/kJ)", False),
        ("e_poly_m", r"$E_{\mathrm{poly}}$ (m)", False),
        ("flight_distance_m", "Flight Eff.", True),
        ("avg_compute_ms", "CPU Speed", True),
        ("rms_jerk_mps3", "Smoothness", True),
    ]

    raw = np.zeros((len(methods), len(axes_spec)), dtype=np.float64)
    for i, m in enumerate(methods):
        s = data["methods"][m]["summary"]
        for j, (k, _, invert) in enumerate(axes_spec):
            val = s[k]
            raw[i, j] = -val if invert else val

    cmin = np.min(raw, axis=0)
    cmax = np.max(raw, axis=0)
    span = np.where(cmax - cmin > 1e-8, cmax - cmin, 1.0)
    norm_mat = 0.20 + 0.80 * (raw - cmin) / span

    angles = np.linspace(0.0, 2.0 * np.pi, len(axes_spec), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(SINGLE_COL_W * 1.5, 4.4))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)

    for i, m in enumerate(methods):
        vals = norm_mat[i].tolist() + [norm_mat[i, 0]]
        st = STYLES_8[m]
        ax.plot(angles, vals, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=m)
        ax.fill(angles, vals, color=st["color"], alpha=0.07 if "Proposed" in m else 0.03)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([lbl for _, lbl, _ in axes_spec], fontsize=8)
    ax.tick_params(axis="x", pad=16)
    ax.set_ylim(0.0, 1.08)
    ax.set_rgrids([0.2, 0.4, 0.6, 0.8, 1.0], labels=["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.set_title("Normalized Multi-Metric Comparison (Higher = Better)", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=6.9)
    _export_both(fig, "fig_radar_comparison", out_dirs)


def _moving_avg(arr: list[float], window: int = 8) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.mean(x[max(0, i - window + 1) : i + 1])
    return out


def plot_fig_training_convergence(out_dirs: list[Path]) -> None:
    base_logs = json.load(open("experiments/baseline_train_logs.json", "r", encoding="utf-8"))
    prop_logs = json.load(open("experiments/proposed_train_logs.json", "r", encoding="utf-8"))

    ppo_log = base_logs["ppo_nmpc"]
    uni_log = prop_logs["uniform_sac"]
    qier_log = prop_logs["proposed_qier_sac"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.0))

    curves = [
        ("Wang PPO-NMPC", ppo_log, IEEE_COLORS[0], "--"),
        ("Energy-SAC-NMPC (Uniform)", uni_log, "#17becf", "-."),
        ("Proposed QiER-SAC-NMPC", qier_log, IEEE_COLORS[1], "-"),
    ]
    for label, log, color, ls in curves:
        eps = np.array(log["episodes"])
        rews = np.array(log["episode_rewards"])
        if "energy_efficiency_mbit_per_kj" in log:
            ee = np.array(log["energy_efficiency_mbit_per_kj"])
        else:
            ee = np.array(log["collected_data_mbit"]) / np.maximum(1e-6, np.array(log["energy_kj"]))

        ax1.plot(eps, rews, color=color, alpha=0.18, linewidth=0.8)
        ax1.plot(eps, _moving_avg(rews, 8), color=color, linestyle=ls, linewidth=1.8, label=label)

        ax2.plot(eps, ee, color=color, alpha=0.18, linewidth=0.8)
        ax2.plot(eps, _moving_avg(ee, 8), color=color, linestyle=ls, linewidth=1.8)

    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Episode Reward")
    ax1.set_title("(a) Episodic Return Convergence")

    ax2.set_xlabel("Training Episode")
    ax2.set_ylabel("Energy Efficiency (Mbit/kJ)")
    ax2.set_title("(b) Harvested Energy Efficiency Over Training")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.5)
    fig.tight_layout()
    _export_both(fig, "fig_training_convergence", out_dirs)


def generate_stage3_tables(data: dict, tex_path: Path, md_path: Path) -> str:
    methods = data["methods"]
    headers = [
        "Method",
        "Succ. (%)",
        "Data (Mbit)",
        "E_poly (m)",
        "Dist. (m)",
        "Time (s)",
        "CPU (ms)",
        "Avg Accel (m/s^2)",
        "RMS Jerk (m/s^3)",
        "Viols",
        "Energy (kJ)",
        "EE (Mbit/kJ)",
    ]

    md_lines = [
        "# Stage 3 Unified Comparison (Seed 42, 4 Moving Predictive Jammers)",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    tex_rows = []

    # Identify per-column best values among strictly safe, 100%-successful methods
    safe_keys = [
        k for k, v in methods.items()
        if v["summary"]["mission_success_pct"] >= 99.9 and v["summary"]["constraint_violations"] == 0
    ]
    best_data = max(round(methods[k]["summary"]["total_data_mbit"], 2) for k in safe_keys)
    best_epoly = max(round(methods[k]["summary"]["e_poly_m"], 2) for k in safe_keys)
    best_dist = min(round(methods[k]["summary"]["flight_distance_m"], 1) for k in safe_keys)
    best_time = min(round(methods[k]["summary"]["mission_time_s"], 1) for k in safe_keys)
    best_cpu = min(round(methods[k]["summary"]["avg_compute_ms"], 2) for k in safe_keys)
    best_acc = min(round(methods[k]["summary"]["avg_acceleration_mps2"], 2) for k in safe_keys)
    best_jerk = min(round(methods[k]["summary"]["rms_jerk_mps3"], 2) for k in safe_keys)
    best_energy = min(round(methods[k]["summary"]["total_energy_kj"], 2) for k in safe_keys)
    best_ee = max(round(methods[k]["summary"]["energy_efficiency_mbit_per_kj"], 3) for k in safe_keys)

    def _fmt(val_str: str, is_best: bool) -> str:
        return rf"\textbf{{{val_str}}}" if is_best else val_str

    for m_name, m_data in methods.items():
        s = m_data["summary"]
        md_lines.append(
            f"| {m_name} | {s['mission_success_pct']:.1f}% | {s['total_data_mbit']:.2f} | "
            f"{s['e_poly_m']:.2f} | {s['flight_distance_m']:.1f} | {s['mission_time_s']:.1f} | "
            f"{s['avg_compute_ms']:.2f} | {s['avg_acceleration_mps2']:.2f} | {s['rms_jerk_mps3']:.2f} | "
            f"{s['constraint_violations']} | {s['total_energy_kj']:.2f} | {s['energy_efficiency_mbit_per_kj']:.3f} |"
        )

        safe_name = m_name.replace("_", r"\_")
        is_prop = m_name.startswith("Proposed")
        is_safe = s["mission_success_pct"] >= 99.9 and s["constraint_violations"] == 0
        row_label = rf"\textbf{{{safe_name}}}" if is_prop else safe_name
        succ_str = _fmt(rf"{s['mission_success_pct']:.0f}\%", is_prop)
        viol_str = _fmt(f"{s['constraint_violations']}", is_prop)
        c_data = _fmt(f"{s['total_data_mbit']:.2f}", is_safe and abs(round(s["total_data_mbit"], 2) - best_data) < 1e-9)
        c_epoly = _fmt(f"{s['e_poly_m']:.2f}", is_safe and abs(round(s["e_poly_m"], 2) - best_epoly) < 1e-9)
        c_dist = _fmt(f"{s['flight_distance_m']:.1f}", is_safe and abs(round(s["flight_distance_m"], 1) - best_dist) < 1e-9)
        c_time = _fmt(f"{s['mission_time_s']:.1f}", is_safe and abs(round(s["mission_time_s"], 1) - best_time) < 1e-9)
        c_cpu = _fmt(f"{s['avg_compute_ms']:.2f}", is_safe and abs(round(s["avg_compute_ms"], 2) - best_cpu) < 1e-9)
        c_acc = _fmt(f"{s['avg_acceleration_mps2']:.2f}", is_safe and abs(round(s["avg_acceleration_mps2"], 2) - best_acc) < 1e-9)
        c_jerk = _fmt(f"{s['rms_jerk_mps3']:.2f}", is_safe and abs(round(s["rms_jerk_mps3"], 2) - best_jerk) < 1e-9)
        c_energy = _fmt(f"{s['total_energy_kj']:.2f}", is_safe and abs(round(s["total_energy_kj"], 2) - best_energy) < 1e-9)
        c_ee = _fmt(f"{s['energy_efficiency_mbit_per_kj']:.3f}", is_safe and abs(round(s["energy_efficiency_mbit_per_kj"], 3) - best_ee) < 1e-9)
        tex_rows.append(
            f"{row_label} & {succ_str} & {c_data} & {c_epoly} & {c_dist} & {c_time} & "
            f"{c_cpu} & {c_acc} & {c_jerk} & {viol_str} & {c_energy} & {c_ee} \\\\"
        )

    md_text = "\n".join(md_lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text + "\n", encoding="utf-8")

    tex_content = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Unified Performance Comparison on Nominal Seed-42 Four-Jammer Scenario}",
            r"\label{tab:nominal_comparison}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.2pt}",
            r"\begin{tabular}{@{}lccccccccccc@{}}",
            r"\toprule",
            r"\textbf{Method} & \textbf{Succ.} & \textbf{Data} & \textbf{$E_{\mathrm{poly}}$} & \textbf{Dist.} & \textbf{Time} & \textbf{CPU} & \textbf{Avg Acc.} & \textbf{RMS Jerk} & \textbf{Viol.} & \textbf{Energy} & \textbf{EE} \\",
            r" & (\%) & (Mbit) & (m) & (m) & (s) & (ms) & (m/s$^2$) & (m/s$^3$) & & (kJ) & (Mbit/kJ) \\",
            r"\midrule",
            *tex_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_content + "\n", encoding="utf-8")
    return md_text


def plot_all_stage3(results_path: str = "experiments/stage3_comparison_results.json") -> None:
    apply_ieee_style()
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dirs = [Path("paper/figures"), Path("experiments/stage3_figures")]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    plot_fig_3d_trajectories(data, out_dirs)
    plot_fig_velocity_profiles(data, out_dirs)
    plot_fig_acceleration_profiles(data, out_dirs)
    plot_fig_data_and_energy(data, out_dirs)
    plot_fig_radar_comparison(data, out_dirs)
    plot_fig_training_convergence(out_dirs)

    md_text = generate_stage3_tables(
        data,
        tex_path=Path("paper/tables/table_nominal_comparison.tex"),
        md_path=Path("experiments/stage3_figures/summary_table.md"),
    )
    print("\nSaved Stage 3 IEEE figures (.pdf + 300 DPI .png) to paper/figures/ and experiments/stage3_figures/")
    print("Saved paper/tables/table_nominal_comparison.tex\n")
    print(md_text)


if __name__ == "__main__":
    plot_all_stage3()
