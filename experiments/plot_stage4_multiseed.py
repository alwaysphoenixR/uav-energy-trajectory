"""
Module: experiments.plot_stage4_multiseed
Aggregates the 3-seed (42, 2032, 2033) 6-jammer training logs across:
  1. Wang PPO-NMPC
  2. Energy-SAC-Uniform
  3. Proposed QiER-SAC-NMPC
and exports IEEE-styled Mean +- 1 SD shaded convergence plots
(paper/figures/fig_multiseed_convergence.{pdf,png}) plus summary stats.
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


SEEDS = [42, 2032, 2033]
METHOD_SPECS = [
    ("ppo_nmpc", "Wang PPO-NMPC", IEEE_COLORS[0], "--"),
    ("uniform_sac", "Energy-SAC-Uniform", "#17becf", "-."),
    ("proposed_qier_sac", "Proposed QiER-SAC-NMPC", IEEE_COLORS[1], "-"),
]


def _smooth_series(arr: np.ndarray, window: int = 5) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(len(arr)):
        out[i] = np.mean(arr[max(0, i - window + 1) : i + 1])
    return out


def plot_multiseed_convergence(log_dir: str = "experiments") -> dict:
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.1))

    summary = {"seeds": SEEDS, "methods": {}}

    for m_key, label, color, ls in METHOD_SPECS:
        rew_runs = []
        det_ee_runs = []
        det_data_runs = []
        ep_axis = None
        det_ep_axis = None

        for s in SEEDS:
            p = Path(log_dir) / f"multiseed_{m_key}_s{s}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing multiseed log file: {p}")
            data = json.loads(p.read_text(encoding="utf-8"))
            if ep_axis is None:
                ep_axis = np.array(data["episodes"], dtype=np.int64)
            if det_ep_axis is None:
                det_ep_axis = np.array(data["det_episodes"], dtype=np.int64)
            rew_runs.append(_smooth_series(np.array(data["episode_rewards"], dtype=np.float64), window=5))
            det_ee_runs.append(_smooth_series(np.array(data["det_ee"], dtype=np.float64), window=3))
            det_data_runs.append(np.array(data["det_data_mbit"], dtype=np.float64))

        rew_mat = np.vstack(rew_runs)
        ee_mat = np.vstack(det_ee_runs)
        raw_final_ee = np.array([r[-1] for r in det_ee_runs])
        raw_final_data = np.array([np.mean(r[-5:]) for r in det_data_runs])

        rew_mean, rew_sd = np.mean(rew_mat, axis=0), np.std(rew_mat, axis=0, ddof=1)
        ee_mean, ee_sd = np.mean(ee_mat, axis=0), np.std(ee_mat, axis=0, ddof=1)

        ax1.plot(ep_axis, rew_mean, color=color, linestyle=ls, linewidth=1.9, label=label)
        ax1.fill_between(ep_axis, rew_mean - rew_sd, rew_mean + rew_sd, color=color, alpha=0.17)

        ax2.plot(det_ep_axis, ee_mean, color=color, linestyle=ls, linewidth=1.9)
        ax2.fill_between(det_ep_axis, np.maximum(0.0, ee_mean - ee_sd), ee_mean + ee_sd, color=color, alpha=0.17)

        # Last-10 episode Mean +- SD across the 3 seeds (raw per-episode deterministic eval)
        last10_ee_per_seed = [
            float(np.mean(json.loads((Path(log_dir) / f"multiseed_{m_key}_s{s}.json").read_text())["det_ee"][-10:]))
            for s in SEEDS
        ]
        last10_data_per_seed = [
            float(np.mean(json.loads((Path(log_dir) / f"multiseed_{m_key}_s{s}.json").read_text())["det_data_mbit"][-10:]))
            for s in SEEDS
        ]

        summary["methods"][label] = {
            "final_det_ee_mean": float(np.mean(last10_ee_per_seed)),
            "final_det_ee_sd": float(np.std(last10_ee_per_seed, ddof=1)),
            "final_det_data_mean": float(np.mean(last10_data_per_seed)),
            "final_det_data_sd": float(np.std(last10_data_per_seed, ddof=1)),
            "per_seed_last10_ee": last10_ee_per_seed,
            "per_seed_last10_data": last10_data_per_seed,
            "ep80_smoothed_ee_mean": float(ee_mean[-1]),
            "ep80_smoothed_ee_sd": float(ee_sd[-1]),
        }

    ax1.set_xlabel("Training Episode (6 Jammers)")
    ax1.set_ylabel("Episode Reward")
    ax1.set_title(r"(a) Episodic Return (Mean $\pm$ 1 SD)")

    ax2.set_xlabel("Training Episode (6 Jammers)")
    ax2.set_ylabel("Deterministic EE (Mbit/kJ)")
    ax2.set_title(r"(b) Deterministic EE (Mean $\pm$ 1 SD)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.6)
    fig.tight_layout()

    for d in [Path("paper/figures"), Path("experiments/stage4_figures")]:
        d.mkdir(parents=True, exist_ok=True)
        save_ieee_fig(fig, d / "fig_multiseed_convergence")
    plt.close(fig)

    sum_path = Path(log_dir) / "multiseed_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 86)
    print("3-SEED CONVERGENCE SUMMARY (Seeds 42, 2032, 2033 | Last-10 Deterministic Mean +- SD)")
    print("=" * 86)
    for lbl, st in summary["methods"].items():
        print(
            f"{lbl:<28s} | EE: {st['final_det_ee_mean']:.3f} +- {st['final_det_ee_sd']:.3f} Mbit/kJ | "
            f"Data: {st['final_det_data_mean']:.2f} +- {st['final_det_data_sd']:.2f} Mbit"
        )
    return summary


if __name__ == "__main__":
    plot_multiseed_convergence()
