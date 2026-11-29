"""
Module: experiments.plot_stage2_baseline
Generates Wang et al. (IEEE IoT J., 2026) Figs. 3-9 in IEEEtran publication styling
(.pdf vector + 300 DPI .png) under experiments/baseline_repro/, auto-generates
paper/tables/table_baseline_repro.tex, and prints the Markdown comparison table.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from utils.ieee_plot_style import (
    apply_ieee_style,
    save_ieee_fig,
    SINGLE_COL_W,
    DOUBLE_COL_W,
    IEEE_COLORS,
)


METHOD_STYLES = {
    "DRL-NMPC (Wang et al. Repro)": {"color": IEEE_COLORS[1], "ls": "-", "lw": 2.1, "zorder": 6},
    "NMPC-only": {"color": IEEE_COLORS[0], "ls": "--", "lw": 1.6, "zorder": 5},
    "PPO-direct": {"color": IEEE_COLORS[2], "ls": ":", "lw": 1.6, "zorder": 3},
    "PSO": {"color": IEEE_COLORS[3], "ls": "-.", "lw": 1.5, "zorder": 4},
    "IBUR": {"color": IEEE_COLORS[4], "ls": (0, (3, 1, 1, 1)), "lw": 1.4, "zorder": 3},
    "SPOC": {"color": IEEE_COLORS[5], "ls": (0, (5, 2)), "lw": 1.3, "zorder": 2},
}


def _draw_jammer_cone(ax, p_jam: np.ndarray, d_beam: np.ndarray, theta_deg: float = 25.0, height: float = 100.0):
    """Plots a translucent 3D directional beam cone anchored at p_jam oriented along d_beam."""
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
    s_grid = np.linspace(0.0, s_max, 12)
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 24)
    S, Phi = np.meshgrid(s_grid, phi_grid)
    R = S * tan_th

    X = p_jam[0] + S * d_unit[0] + R * (np.cos(Phi) * e1[0] + np.sin(Phi) * e2[0])
    Y = p_jam[1] + S * d_unit[1] + R * (np.cos(Phi) * e1[1] + np.sin(Phi) * e2[1])
    Z = np.clip(p_jam[2] + S * d_unit[2] + R * (np.cos(Phi) * e1[2] + np.sin(Phi) * e2[2]), 0.0, 110.0)

    ax.plot_surface(X, Y, Z, color="#d62728", alpha=0.11, linewidth=0, shade=False)


def plot_fig3_3d_trajectories(data: dict, out_dir: Path) -> None:
    cfg = data["config"]
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.6))
    ax = fig.add_subplot(111, projection="3d")

    p_start = np.array(cfg["p_start"])
    p_dest = np.array(cfg["p_dest"])
    p_iot = np.array(cfg["p_iot"])

    ax.scatter(*p_start, color="#2ca02c", s=70, marker="o", label="Start $p_0$", zorder=10)
    ax.scatter(*p_dest, color="#d62728", s=95, marker="*", label="Destination $p_f$", zorder=10)
    ax.scatter(*p_iot, color="#1f77b4", s=75, marker="^", label="IoT Node", zorder=10)

    # Plot jammer final positions and directional cones from representative DRL-NMPC run
    rep_key = "DRL-NMPC (Wang et al. Repro)"
    rep_tel = data["methods"][rep_key]["telemetry"]
    j_pos = np.array(rep_tel["jammer_final_positions"])
    j_beams = np.array(rep_tel["jammer_final_beams"])
    ax.scatter(j_pos[:, 0], j_pos[:, 1], j_pos[:, 2], color="#d62728", marker="v", s=50, label="Predictive Jammers")
    for m in range(len(j_pos)):
        _draw_jammer_cone(ax, j_pos[m], j_beams[m], theta_deg=cfg["theta_th_deg"])

    for m_name, m_data in data["methods"].items():
        pos = np.array(m_data["telemetry"]["pos"])
        st = METHOD_STYLES[m_name]
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label=m_name, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Altitude Z (m)")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1050)
    ax.set_zlim(0, 110)
    ax.set_title("3D Flight Trajectories Under Moving Predictive Jammers (Seed 42)", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=7.5)
    ax.view_init(elev=25, azim=-122)
    save_ieee_fig(fig, out_dir / "fig3_3d_trajectories")
    plt.close(fig)


def plot_fig4_total_velocity(data: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.35, 2.7))
    v_max = data["config"]["v_max"]

    for m_name, m_data in data["methods"].items():
        t = np.array(m_data["telemetry"]["t"])
        vel = np.array(m_data["telemetry"]["vel"])
        spd = np.linalg.norm(vel, axis=1)
        st = METHOD_STYLES[m_name]
        ax.plot(t, spd, label=m_name, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax.axhline(v_max, color="#d62728", linestyle="--", linewidth=1.1, label=rf"$V_{{\max}}={v_max:.0f}$ m/s")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel(r"Total Speed $\|\mathbf{v}\|_2$ (m/s)")
    ax.set_title("UAV Speed Profiles")
    ax.set_ylim(0, v_max + 2.5)
    ax.legend(loc="lower right", ncol=2, fontsize=6.8)
    save_ieee_fig(fig, out_dir / "fig4_total_velocity")
    plt.close(fig)


def plot_fig5_velocity_components(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(SINGLE_COL_W * 1.45, 4.8), sharex=True)
    labels = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"$v_z$ (m/s)"]

    for m_name, m_data in data["methods"].items():
        t = np.array(m_data["telemetry"]["t"])
        vel = np.array(m_data["telemetry"]["vel"])
        st = METHOD_STYLES[m_name]
        for idx in range(3):
            axes[idx].plot(t, vel[:, idx], label=m_name if idx == 0 else None, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    for idx in range(3):
        axes[idx].set_ylabel(labels[idx])
    axes[0].set_title("3D Velocity Components vs. Time", pad=8)
    axes[-1].set_xlabel("Mission Time (s)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.54, 0.01), ncol=3, fontsize=6.8)
    fig.tight_layout()
    save_ieee_fig(fig, out_dir / "fig5_velocity_components")
    plt.close(fig)


def plot_fig6_total_acceleration(data: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.35, 3.05))
    a_max = data["config"]["a_max"]

    for m_name, m_data in data["methods"].items():
        t = np.array(m_data["telemetry"]["t"])
        acc = np.array(m_data["telemetry"]["acc"])
        a_norm = np.linalg.norm(acc, axis=1)
        st = METHOD_STYLES[m_name]
        ax.plot(t[1:], a_norm[1:], label=m_name, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax.axhline(a_max, color="#d62728", linestyle="--", linewidth=1.1, label=rf"$A_{{\max}}={a_max:.0f}$ m/s$^2$")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel(r"Total Acceleration $\|\mathbf{a}\|_2$ (m/s$^2$)")
    ax.set_title("Control Acceleration Magnitudes", pad=8)
    ax.set_ylim(-0.2, a_max + 0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.6)
    save_ieee_fig(fig, out_dir / "fig6_total_acceleration")
    plt.close(fig)


def plot_fig7_acceleration_components(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(SINGLE_COL_W * 1.45, 5.0), sharex=True)
    labels = [r"$a_x$ (m/s$^2$)", r"$a_y$ (m/s$^2$)", r"$a_z$ (m/s$^2$)"]

    for m_name, m_data in data["methods"].items():
        t = np.array(m_data["telemetry"]["t"])
        acc = np.array(m_data["telemetry"]["acc"])
        st = METHOD_STYLES[m_name]
        for idx in range(3):
            axes[idx].plot(t[1:], acc[1:, idx], label=m_name if idx == 0 else None, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    for idx in range(3):
        axes[idx].set_ylabel(labels[idx])
    axes[0].set_title("3D Acceleration Components vs. Time", pad=8)
    axes[-1].set_xlabel("Mission Time (s)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.54, 0.01), ncol=3, fontsize=6.8)
    fig.tight_layout()
    save_ieee_fig(fig, out_dir / "fig7_acceleration_components")
    plt.close(fig)


def plot_fig8_cumulative_data(data: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.35, 2.7))
    r_req = data["config"]["r_required_mbit"]

    for m_name, m_data in data["methods"].items():
        t = np.array(m_data["telemetry"]["t"])
        d_cum = np.array(m_data["telemetry"]["data_cum_mbit"])
        st = METHOD_STYLES[m_name]
        ax.plot(t, d_cum, label=m_name, color=st["color"], linestyle=st["ls"], linewidth=st["lw"])

    ax.axhline(r_req, color="#d62728", linestyle="--", linewidth=1.2, label=rf"Quota $R_{{\mathrm{{req}}}}={r_req:.1f}$ Mbit")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel("Cumulative Harvested Data (Mbit)")
    ax.set_title("IoT Uplink Data Accumulation")
    ax.legend(loc="lower right", ncol=2, fontsize=6.6)
    save_ieee_fig(fig, out_dir / "fig8_cumulative_data")
    plt.close(fig)


def plot_fig9_radar_comparison(data: dict, out_dir: Path) -> None:
    methods = list(data["methods"].keys())
    metric_keys = [
        ("total_data_mbit", "Data (Mbit)"),
        ("e_poly_m", r"$E_{\mathrm{poly}}$ (m)"),
        ("flight_distance_m", "Flight Dist. (m)"),
        ("avg_compute_ms", "Compute Time (ms)"),
        ("avg_acceleration_mps2", r"Avg Accel. (m/s$^2$)"),
    ]

    raw_mat = np.zeros((len(methods), len(metric_keys)), dtype=np.float64)
    for i, m_name in enumerate(methods):
        s = data["methods"][m_name]["summary"]
        for j, (k, _) in enumerate(metric_keys):
            raw_mat[i, j] = s[k]

    # Normalize each axis cleanly to [0.15, 1.0] for multi-metric radar inspection
    col_min = np.min(raw_mat, axis=0)
    col_max = np.max(raw_mat, axis=0)
    span = np.where(col_max - col_min > 1e-8, col_max - col_min, 1.0)
    norm_mat = 0.15 + 0.85 * (raw_mat - col_min) / span

    angles = np.linspace(0.0, 2.0 * np.pi, len(metric_keys), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(SINGLE_COL_W * 1.45, 4.2))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)

    for i, m_name in enumerate(methods):
        vals = norm_mat[i].tolist() + [norm_mat[i, 0]]
        st = METHOD_STYLES[m_name]
        ax.plot(angles, vals, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=m_name)
        ax.fill(angles, vals, color=st["color"], alpha=0.06)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([lbl for _, lbl in metric_keys], fontsize=8)
    ax.tick_params(axis="x", pad=16)
    ax.set_ylim(0.0, 1.08)
    ax.set_rgrids([0.2, 0.4, 0.6, 0.8, 1.0], labels=["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.set_title("Normalized Multi-Metric Comparison (Seed 42)", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.2)
    save_ieee_fig(fig, out_dir / "fig9_radar_comparison")
    plt.close(fig)


def generate_markdown_and_latex_tables(data: dict, tex_path: Path, md_path: Path) -> str:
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
        "# Stage 2 Baseline Reproduction Comparison (Seed 42, 4 Predictive Jammers)",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]

    tex_rows = []
    for m_name, m_data in methods.items():
        s = m_data["summary"]
        md_lines.append(
            f"| {m_name} | {s['mission_success_pct']:.1f}% | {s['total_data_mbit']:.2f} | "
            f"{s['e_poly_m']:.2f} | {s['flight_distance_m']:.1f} | {s['mission_time_s']:.1f} | "
            f"{s['avg_compute_ms']:.2f} | {s['avg_acceleration_mps2']:.2f} | {s['rms_jerk_mps3']:.2f} | "
            f"{s['constraint_violations']} | {s['total_energy_kj']:.2f} | {s['energy_efficiency_mbit_per_kj']:.3f} |"
        )

        safe_name = m_name.replace("_", r"\_")
        if m_name.startswith("DRL-NMPC"):
            safe_name = r"\textbf{" + safe_name + "}"
        tex_rows.append(
            rf"{safe_name} & {s['mission_success_pct']:.0f}\% & {s['total_data_mbit']:.2f} & "
            rf"{s['e_poly_m']:.2f} & {s['flight_distance_m']:.1f} & {s['mission_time_s']:.1f} & "
            rf"{s['avg_compute_ms']:.2f} & {s['avg_acceleration_mps2']:.2f} & {s['rms_jerk_mps3']:.2f} & "
            rf"{s['constraint_violations']} & {s['total_energy_kj']:.2f} & {s['energy_efficiency_mbit_per_kj']:.3f} \\"
        )

    md_text = "\n".join(md_lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text + "\n", encoding="utf-8")

    tex_content = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Stage 2 Baseline Reproduction on Nominal Seed-42 Four-Jammer Scenario (Table VII + Propulsion Energy)}",
            r"\label{tab:baseline_repro}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.5pt}",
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


def plot_all_stage2_baseline(results_path: str = "experiments/baseline_results.json") -> None:
    apply_ieee_style()
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = Path("experiments/baseline_repro")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_fig3_3d_trajectories(data, out_dir)
    plot_fig4_total_velocity(data, out_dir)
    plot_fig5_velocity_components(data, out_dir)
    plot_fig6_total_acceleration(data, out_dir)
    plot_fig7_acceleration_components(data, out_dir)
    plot_fig8_cumulative_data(data, out_dir)
    plot_fig9_radar_comparison(data, out_dir)

    md_text = generate_markdown_and_latex_tables(
        data,
        tex_path=Path("paper/tables/table_baseline_repro.tex"),
        md_path=out_dir / "summary_table.md",
    )
    print(f"\nSaved Figs. 3-9 (.pdf and 300 DPI .png) under {out_dir}")
    print("Saved paper/tables/table_baseline_repro.tex\n")
    print(md_text)


if __name__ == "__main__":
    plot_all_stage2_baseline()
