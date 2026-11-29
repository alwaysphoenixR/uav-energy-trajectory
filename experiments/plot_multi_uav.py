"""
Module: experiments.plot_multi_uav
Generates IEEEtran publication figure paper/figures/fig_dual_uav_swarm.{pdf,png}
and table paper/tables/table_multi_uav.tex from experiments/multi_uav_swarm_results.json.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from utils.ieee_plot_style import (
    apply_ieee_style,
    save_ieee_fig,
    DOUBLE_COL_W,
    IEEE_COLORS,
)


def plot_dual_uav_swarm(
    results_path: str = "experiments/multi_uav_swarm_results.json",
    tex_path: str = "paper/tables/table_multi_uav.tex",
    md_path: str = "experiments/stage4_figures/table_multi_uav.md",
) -> None:
    apply_ieee_style()
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))

    traj1 = np.asarray(data["traj_uav1"], dtype=np.float64)
    traj2 = np.asarray(data["traj_uav2"], dtype=np.float64)
    t = np.asarray(data["t"], dtype=np.float64)
    sep = np.asarray(data["sep_history"], dtype=np.float64)

    fig, (ax_xy, ax_sep) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.15))

    # Left: 2D Top-Down Crossing Trajectory with APF Deconfliction
    ax_xy.plot(traj1[:, 0], traj1[:, 1], color=IEEE_COLORS[1], linewidth=2.1, label="UAV 1 (APF + Projected NMPC)")
    ax_xy.plot(traj2[:, 0], traj2[:, 1], color=IEEE_COLORS[0], linestyle="--", linewidth=2.1, label="UAV 2 (APF + Projected NMPC)")
    ax_xy.scatter(*data["uav1_start"][:2], color=IEEE_COLORS[1], marker="o", s=55, label="Starts")
    ax_xy.scatter(*data["uav2_start"][:2], color=IEEE_COLORS[0], marker="o", s=55)
    ax_xy.scatter(*data["uav1_dest"][:2], color=IEEE_COLORS[1], marker="*", s=95, label="Destinations")
    ax_xy.scatter(*data["uav2_dest"][:2], color=IEEE_COLORS[0], marker="*", s=95)
    ax_xy.scatter(*data["iot1_pos"][:2], color="#2ca02c", marker="^", s=70, label="IoT Nodes")
    ax_xy.scatter(*data["iot2_pos"][:2], color="#2ca02c", marker="^", s=70)
    ax_xy.scatter(*data["jammer_pos"][:2], color="#d62728", marker="v", s=80, label="Shared Jammer")

    ax_xy.set_xlabel("X Position (m)")
    ax_xy.set_ylabel("Y Position (m)")
    ax_xy.set_xlim(50, 960)
    ax_xy.set_ylim(220, 780)
    ax_xy.set_title("(a) Decentralized APF Crossing Deconfliction")

    # Right: Inter-UAV Separation vs Mission Time
    ax_sep.plot(t, sep, color=IEEE_COLORS[1], linewidth=2.0, label="Inter-UAV Separation $d_{12}(t)$")
    ax_sep.axhline(70.0, color="#ff7f0e", linestyle="-.", linewidth=1.2, label="APF Engagement ($d_{\\mathrm{safe}}=70$ m)")
    ax_sep.axhline(15.0, color="#d62728", linestyle="--", linewidth=1.2, label="Safety Threshold ($15$ m)")
    min_idx = int(np.argmin(sep))
    ax_sep.scatter([t[min_idx]], [np.min(sep)], color="#d62728", zorder=6, s=40)
    ax_sep.annotate(
        f"Min: {data['min_separation_m']:.1f} m",
        xy=(t[min_idx], np.min(sep)),
        xytext=(min(t[-1] - 18.0, t[min_idx] + 3.0), 96.0),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.9},
        fontsize=8,
    )
    ax_sep.set_xlabel("Mission Time (s)")
    ax_sep.set_ylabel("Separation Distance $d_{12}$ (m)")
    ax_sep.set_title("(b) Inter-UAV Minimum Separation")

    h1, l1 = ax_xy.get_legend_handles_labels()
    h2, l2 = ax_sep.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        fontsize=6.9,
    )
    fig.tight_layout()

    for d in [Path("paper/figures"), Path("experiments/stage4_figures")]:
        d.mkdir(parents=True, exist_ok=True)
        save_ieee_fig(fig, d / "fig_dual_uav_swarm")
    plt.close(fig)

    # Export LaTeX & Markdown Summary Table
    tex = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Synced Dual-UAV APF Swarm Crossing Metrics (SimConfig Bounds, Projected NMPC)}",
            r"\label{tab:multi_uav}",
            r"\footnotesize",
            r"\begin{tabular}{@{}lc@{}}",
            r"\toprule",
            r"\textbf{Metric} & \textbf{Dual-UAV APF-NMPC Swarm} \\",
            r"\midrule",
            rf"Mission Completion ($t$) & 100\% ({data['mission_time_s']:.1f}~s) \\",
            rf"Joint Harvested Data & {data['joint_data_mbit']:.2f}~Mbit ({data['uav1_data_mbit']:.2f} + {data['uav2_data_mbit']:.2f}) \\",
            rf"Total Joint Energy & {data['joint_energy_kj']:.2f}~kJ \\",
            rf"Joint Energy Efficiency & {data['joint_ee_mbit_per_kj']:.3f}~Mbit/kJ \\",
            rf"Min Inter-UAV Separation & {data['min_separation_m']:.2f}~m ($>15.0$~m safe) \\",
            rf"Structural Collisions / Viol. & {data['collisions']} / {data['violations']} \\",
            rf"Concurrent Projected NMPC Latency & {data['concurrent_nmpc_ms']:.2f}~ms/step \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    Path(tex_path).parent.mkdir(parents=True, exist_ok=True)
    Path(tex_path).write_text(tex + "\n", encoding="utf-8")

    md = "\n".join(
        [
            "# Synced Dual-UAV APF Swarm Crossing Metrics (`SimConfig` Bounds, Projected NMPC)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Completion / Mission Time | 100% ({data['mission_time_s']:.1f} s) |",
            f"| Joint Harvested Data | {data['joint_data_mbit']:.2f} Mbit (UAV1: {data['uav1_data_mbit']:.2f}, UAV2: {data['uav2_data_mbit']:.2f}) |",
            f"| Total Joint Energy | {data['joint_energy_kj']:.2f} kJ |",
            f"| Joint Energy Efficiency | {data['joint_ee_mbit_per_kj']:.3f} Mbit/kJ |",
            f"| Minimum Inter-UAV Separation | {data['min_separation_m']:.2f} m |",
            f"| Collisions / Violations | {data['collisions']} / {data['violations']} |",
            f"| Concurrent Projected NMPC CPU | {data['concurrent_nmpc_ms']:.2f} ms/step (avg {data['avg_nmpc_ms']:.2f} ms) |",
        ]
    )
    Path(md_path).parent.mkdir(parents=True, exist_ok=True)
    Path(md_path).write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    plot_dual_uav_swarm()
