"""
Module: experiments.plot_thesis_diagnostics
Generates 4 publication-ready IEEE diagnostic figures (vector PDF + 300 DPI PNG) in both
paper/figures/ and experiments/thesis_figures/ using the exact live v4 a_z-priority
safety filter, weights/residual_qier_sac_4j.pt, and 5-seed cache experiments/residual_5seed_30map_cache.json:

  1. fig_nominal_3d_trajectories
  2. fig_nominal_kinematics
  3. fig_nominal_data_energy_radar
  4. fig_6j_per_map_delta
"""
import json
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from controllers.geometric_prior import u_nom, build_horizon_p_ref
from baselines.wang_baselines import NMPCOnlyBaseline, PSOBaseline, IBURBaseline
from agents.sac_agent import SACAgent
from experiments.eval_residual import SCENARIO_SEEDS_30, load_residual_checkpoint, _compute_rms_jerk
from train_residual_sac import make_residual_config, combine_gated_action
from utils.ieee_plot_style import apply_ieee_style, save_ieee_fig, DOUBLE_COL_W


STYLES_5 = {
    "Residual QiER": {"color": "#009E73", "ls": "-", "lw": 2.1, "zorder": 9},
    "Direct QiER": {"color": "#0072B2", "ls": "--", "lw": 1.8, "zorder": 7},
    "NMPC-only": {"color": "#4D4D4D", "ls": "-.", "lw": 1.65, "zorder": 6},
    "PSO": {"color": "#8c564b", "ls": (0, (3, 1, 1, 1)), "lw": 1.45, "zorder": 5},
    "IBUR": {"color": "#CC79A7", "ls": ":", "lw": 1.45, "zorder": 4},
}


def _export(fig, stem: str, out_dirs: list[Path]) -> None:
    for d in out_dirs:
        save_ieee_fig(fig, d / stem)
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
    S, Phi = np.meshgrid(np.linspace(0.0, s_max, 12), np.linspace(0.0, 2.0 * np.pi, 22))
    R = S * tan_th
    X = p_jam[0] + S * d_unit[0] + R * (np.cos(Phi) * e1[0] + np.sin(Phi) * e2[0])
    Y = p_jam[1] + S * d_unit[1] + R * (np.cos(Phi) * e1[1] + np.sin(Phi) * e2[1])
    Z = np.clip(p_jam[2] + S * d_unit[2] + R * (np.cos(Phi) * e1[2] + np.sin(Phi) * e2[2]), 0.0, 108.0)
    ax.plot_surface(X, Y, Z, color="#d62728", alpha=0.10, linewidth=0, shade=False)


def _load_direct_4j(ckpt_path: Path) -> SACAgent:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    obs_dim = int(sd["actor.net.0.weight"].shape[1])
    hidden_dim = int(sd["actor.net.0.weight"].shape[0])
    act_dim = int(sd["actor.mean_head.bias"].shape[0])
    agent = SACAgent(state_dim=obs_dim, action_dim=act_dim, hidden_dim=hidden_dim, device="cpu")
    agent.load_state_dict(sd)
    agent.eval()
    return agent


def _run_nominal_4j_rollout(kind: str) -> dict:
    seed = 42
    if kind == "Residual QiER":
        cfg = make_residual_config(num_jammers=4, max_steps=600)
        env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=True, enforce_battery_limit=True, include_prior_obs=True, randomize_scenario=False, seed=seed)
        obs, _ = env.reset(seed=seed, options={"randomize_scenario": False})
        agent, _, _, _ = load_residual_checkpoint(Path("weights/residual_qier_sac_4j.pt"), default_obs_dim=int(env.observation_space.shape[0]))
        tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode="projected")
    elif kind == "Direct QiER":
        cfg = SimConfig(num_jammers=4, max_steps=600, w_e=0.12, w_ee=2.0, ee_norm=120.0, ee_data_cap_mbit=34.0)
        env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=True, enforce_battery_limit=True, include_prior_obs=False, randomize_scenario=False, seed=seed)
        obs, _ = env.reset(seed=seed, options={"randomize_scenario": False})
        agent = _load_direct_4j(Path("weights/proposed_qier_sac_nmpc.pt"))
        tracker = NMPCTracker(NMPCParams.from_sim_config(cfg), solver_mode="projected")
    elif kind == "NMPC-only":
        cfg = SimConfig(num_jammers=4, max_steps=600, w_e=0.0)
        env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=False, enforce_battery_limit=False, randomize_scenario=False, seed=seed)
        obs, _ = env.reset(seed=seed, options={"randomize_scenario": False})
        comp = NMPCOnlyBaseline(cfg=cfg, seed=seed, solver_mode="projected")
    elif kind == "PSO":
        cfg = SimConfig(num_jammers=4, max_steps=600, w_e=0.0)
        env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=False, enforce_battery_limit=False, randomize_scenario=False, seed=seed)
        obs, _ = env.reset(seed=seed, options={"randomize_scenario": False})
        comp = PSOBaseline(cfg=cfg, seed=seed)
    elif kind == "IBUR":
        cfg = SimConfig(num_jammers=4, max_steps=600, w_e=0.0)
        env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=False, enforce_battery_limit=False, randomize_scenario=False, seed=seed)
        obs, _ = env.reset(seed=seed, options={"randomize_scenario": False})
        comp = IBURBaseline(cfg=cfg, seed=seed)
    else:
        raise ValueError(f"Unknown method: {kind}")

    t_list = [0.0]
    pos_list = [env.uav.pos.copy()]
    vel_list = [env.uav.vel.copy()]
    acc_list = []
    power_w = [float(cfg.p_hover)]
    data_cum = [0.0]
    energy_cum = [0.0]
    cpu_ms = []

    done = False
    last_info = {}
    while not done:
        t0 = time.perf_counter()
        if kind == "Residual QiER":
            act4 = agent.get_action(obs, deterministic=True)
            u_tot, _, _ = combine_gated_action(u_nom(env), act4)
            p_ref = build_horizon_p_ref(env.uav.pos, u_tot, cfg.n_mpc, cfg.l_step)
            a_cmd, _, _ = tracker.solve(env.uav.pos, env.uav.vel, p_ref)
            dt_ms = (time.perf_counter() - t0) * 1000.0
        elif kind == "Direct QiER":
            u_dir = agent.get_action(obs, deterministic=True)
            p_ref = build_horizon_p_ref(env.uav.pos, u_dir, cfg.n_mpc, cfg.l_step)
            a_cmd, _, _ = tracker.solve(env.uav.pos, env.uav.vel, p_ref)
            dt_ms = (time.perf_counter() - t0) * 1000.0
        else:
            a_cmd, dt_ms = comp.select_acceleration(env)
        cpu_ms.append(float(dt_ms))

        obs, _, term, trunc, last_info = env.step_with_acc(a_cmd)
        t_list.append(float(last_info["step"]) * cfg.dt)
        pos_list.append(last_info["pos"].copy())
        vel_list.append(last_info["vel"].copy())
        acc_list.append(last_info["acc"].copy())
        power_w.append(float(last_info["power_w"]))
        data_cum.append(float(last_info["total_data_mbit"]))
        energy_cum.append(float(last_info["total_energy_kj"]))
        done = term or trunc

    tot_d = float(last_info["total_data_mbit"])
    tot_e = float(last_info["total_energy_kj"])
    return {
        "cfg": cfg,
        "p_iot": env.p_iot.copy(),
        "j_pos": env.jammer_fleet.positions.copy(),
        "j_beams": env.jammer_fleet.beams.copy(),
        "t": np.asarray(t_list, dtype=np.float64),
        "pos": np.asarray(pos_list, dtype=np.float64),
        "vel": np.asarray(vel_list, dtype=np.float64),
        "acc": np.asarray(acc_list, dtype=np.float64),
        "power_w": np.asarray(power_w, dtype=np.float64),
        "data_cum": np.asarray(data_cum, dtype=np.float64),
        "energy_cum": np.asarray(energy_cum, dtype=np.float64),
        "summary": {
            "ee": tot_d / max(1e-6, tot_e),
            "data": tot_d,
            "energy": tot_e,
            "rms_jerk": _compute_rms_jerk(acc_list, cfg.dt),
            "cpu_ms": float(np.mean(cpu_ms)) if cpu_ms else 1.0,
            "viols": int(last_info["violation_count"]),
        },
    }


def plot_fig_nominal_3d_trajectories(rollouts: dict[str, dict], out_dirs: list[Path]) -> None:
    rep = rollouts["Residual QiER"]
    cfg = rep["cfg"]
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.55))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(*cfg.p_start, color="#2ca02c", s=70, marker="o", label=r"Start $p_0$", zorder=10)
    ax.scatter(*cfg.p_dest, color="#d62728", s=95, marker="*", label=r"Dest $p_f$", zorder=10)
    ax.scatter(*rep["p_iot"], color="#0072B2", s=75, marker="^", label="IoT Node", zorder=10)
    ax.scatter(rep["j_pos"][:, 0], rep["j_pos"][:, 1], rep["j_pos"][:, 2], color="#d62728", marker="v", s=45, label="Jammers (4)")
    for m in range(len(rep["j_pos"])):
        _draw_jammer_cone(ax, rep["j_pos"][m], rep["j_beams"][m], theta_deg=cfg.theta_th_deg)

    for k, st in STYLES_5.items():
        pos = rollouts[k]["pos"]
        ee_v = rollouts[k]["summary"]["ee"]
        ax.plot(
            pos[:, 0], pos[:, 1], pos[:, 2],
            color=st["color"], linestyle=st["ls"], linewidth=st["lw"], zorder=st["zorder"],
            label=f"{k} ({ee_v:.3f} Mbit/kJ)",
        )

    ax.set_xlabel("X Position (m)", labelpad=6)
    ax.set_ylabel("Y Position (m)", labelpad=6)
    ax.set_zlabel("Altitude Z (m)", labelpad=5)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1040)
    ax.set_zlim(0, 108)
    ax.view_init(elev=25, azim=-122)
    ax.set_title("Nominal 4-Jammer 3D Trajectories (Seed 42)", pad=8)
    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=3,
        fontsize=6.6,
        columnspacing=0.9,
        handlelength=1.8,
        handletextpad=0.45,
    )
    extra = [leg, ax.zaxis.label, ax.xaxis.label, ax.yaxis.label, ax.title]
    for d in out_dirs:
        stem = d / "fig_nominal_3d_trajectories"
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight", pad_inches=0.08, bbox_extra_artists=extra)
        fig.savefig(stem.with_suffix(".png"), format="png", dpi=300, bbox_inches="tight", pad_inches=0.08, bbox_extra_artists=extra)
    plt.close(fig)


def plot_fig_nominal_kinematics(rollouts: dict[str, dict], out_dirs: list[Path]) -> None:
    cfg = rollouts["Residual QiER"]["cfg"]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL_W, 4.45), sharex=True)
    ax_v, ax_a = axes[0, 0], axes[0, 1]
    ax_z, ax_p = axes[1, 0], axes[1, 1]

    for k, st in STYLES_5.items():
        r = rollouts[k]
        t = r["t"]
        spd = np.linalg.norm(r["vel"], axis=1)
        acc_n = np.linalg.norm(r["acc"], axis=1)
        z = r["pos"][:, 2]
        pwr = r["power_w"]
        ax_v.plot(t, spd, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"], label=k)
        ax_a.plot(t[1:], acc_n, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"])
        ax_z.plot(t, z, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"])
        ax_p.plot(t, pwr, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"])

    ax_v.axhline(cfg.v_max, color="#d62728", ls="--", lw=1.1, label=rf"$V_{{\max}}={cfg.v_max:.0f}$ m/s")
    ax_v.set_ylabel(r"Speed $\|\mathbf{v}\|_2$ (m/s)")
    ax_v.set_title("(a) Flight Speed Profile")
    ax_v.set_ylim(0.0, cfg.v_max + 2.2)

    ax_a.axhline(cfg.a_max, color="#d62728", ls="--", lw=1.1, label=rf"$A_{{\max}}={cfg.a_max:.0f}$ m/s$^2$")
    ax_a.set_ylabel(r"Accel. $\|\mathbf{a}\|_2$ (m/s$^2$)")
    ax_a.set_title("(b) Acceleration Magnitude")
    ax_a.set_ylim(-0.2, cfg.a_max + 0.7)

    ax_z.axhline(cfg.z_min, color="#d62728", ls="--", lw=1.0, label=r"$[Z_{\min}, Z_{\max}]$")
    ax_z.axhline(cfg.z_max, color="#d62728", ls="--", lw=1.0)
    ax_z.set_xlabel("Mission Time $t$ (s)")
    ax_z.set_ylabel("Altitude $z$ (m)")
    ax_z.set_title("(c) Vertical Envelope ($[20, 100]$ m)")
    ax_z.set_ylim(14.0, 106.0)

    ax_p.set_xlabel("Mission Time $t$ (s)")
    ax_p.set_ylabel("Power $P(t)$ (W)")
    ax_p.set_title("(d) Instantaneous Propulsion Power")

    handles, labels = ax_v.get_legend_handles_labels()
    h_lim_a, l_lim_a = ax_a.get_legend_handles_labels()
    fig.legend(
        handles + [h_lim_a[-1]], labels + [l_lim_a[-1]],
        loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=7.2,
    )
    fig.tight_layout()
    _export(fig, "fig_nominal_kinematics", out_dirs)


def plot_fig_nominal_data_energy_radar(rollouts: dict[str, dict], out_dirs: list[Path]) -> None:
    cfg = rollouts["Residual QiER"]["cfg"]
    fig = plt.figure(figsize=(DOUBLE_COL_W, 3.25))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.25], wspace=0.38)
    ax_d = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[0, 2], polar=True)

    for k, st in STYLES_5.items():
        r = rollouts[k]
        ax_d.plot(r["t"], r["data_cum"], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"], label=k)
        ax_e.plot(r["t"], r["energy_cum"], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"])

    ax_d.axhline(cfg.r_required_mbit, color="#d62728", ls="--", lw=1.1, label=r"$R_{\mathrm{req}}=4$ Mbit")
    ax_d.set_xlabel("Time $t$ (s)")
    ax_d.set_ylabel("Cum. Data (Mbit)")
    ax_d.set_title("(a) Harvested Data")

    ax_e.set_xlabel("Time $t$ (s)")
    ax_e.set_ylabel("Cum. Energy (kJ)")
    ax_e.set_title("(b) Propulsion Energy")

    methods = list(STYLES_5.keys())
    raw = np.zeros((len(methods), 5), dtype=np.float64)
    for i, k in enumerate(methods):
        sm = rollouts[k]["summary"]
        raw[i, 0] = sm["ee"]
        raw[i, 1] = sm["data"]
        raw[i, 2] = 1.0 / max(1e-6, sm["energy"])
        raw[i, 3] = 1.0 / max(1e-6, sm["rms_jerk"])
        raw[i, 4] = 1.0 / max(1e-6, sm["cpu_ms"])

    cmin = np.min(raw, axis=0)
    cmax = np.max(raw, axis=0)
    span = np.where(cmax - cmin > 1e-9, cmax - cmin, 1.0)
    norm = 0.20 + 0.80 * (raw - cmin) / span

    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False).tolist()
    angles += angles[:1]
    ax_r.set_theta_offset(np.pi / 2.0)
    ax_r.set_theta_direction(-1)
    for i, k in enumerate(methods):
        st = STYLES_5[k]
        vals = norm[i].tolist() + [norm[i, 0]]
        ax_r.plot(angles, vals, color=st["color"], ls=st["ls"], lw=st["lw"])
        ax_r.fill(angles, vals, color=st["color"], alpha=0.09 if "Residual" in k else 0.03)

    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(["EE", "Data", "Energy\nSaving", "Smooth.\n(1/Jerk)", "Speed\n(1/CPU)"], fontsize=7.2)
    ax_r.tick_params(axis="x", pad=8)
    ax_r.set_ylim(0.0, 1.08)
    ax_r.set_rgrids([0.2, 0.5, 0.8, 1.0], labels=["0.2", "0.5", "0.8", "1.0"], fontsize=6.5)
    ax_r.set_title("(c) 5-Axis Radar", pad=14)

    handles, labels = ax_d.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.4)
    fig.subplots_adjust(bottom=0.20, top=0.86, left=0.07, right=0.96)
    _export(fig, "fig_nominal_data_energy_radar", out_dirs)


def plot_fig_6j_per_map_delta(out_dirs: list[Path]) -> dict:
    cache = json.loads(Path("experiments/residual_5seed_30map_cache.json").read_text(encoding="utf-8"))
    eval_data = json.loads(Path("experiments/residual_eval_results.json").read_text(encoding="utf-8"))

    res_5seed_ee = np.mean(np.asarray(cache["qier_seed_x_map_ee"], dtype=np.float64), axis=0)
    nmpc_recs = eval_data["randomized_30_6j"]["raw_records"]["NMPC-only"]
    nmpc_ee = np.asarray([r["ee_mbit_per_kj"] for r in nmpc_recs], dtype=np.float64)
    seeds = np.asarray(SCENARIO_SEEDS_30, dtype=np.int64)

    delta = res_5seed_ee - nmpc_ee
    order = np.argsort(-delta)  # Descending from max gain down to losses
    d_sorted = delta[order]
    s_sorted = seeds[order]

    wins = int(np.sum(delta > 1e-6))
    med_d = float(np.median(delta))
    max_d = float(np.max(delta))
    max_seed = int(seeds[int(np.argmax(delta))])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.05))
    x = np.arange(len(d_sorted))
    bar_cols = ["#009E73" if v > 0 else "#D55E00" for v in d_sorted]
    ax.bar(x, d_sorted, color=bar_cols, edgecolor="#222222", linewidth=0.45, width=0.76, zorder=4)
    ax.axhline(0.0, color="#222222", linewidth=1.0, zorder=5)
    ax.axhline(med_d, color="#0072B2", linestyle="--", linewidth=1.35, zorder=6, label=f"Median $\\Delta\\mathrm{{EE}} = {med_d:+.3f}$ Mbit/kJ")

    ax.annotate(
        f"Max Gain: Seed {max_seed} ($\\Delta\\mathrm{{EE}}={max_d:+.3f}$)",
        xy=(0, d_sorted[0]),
        xytext=(1.4, 0.59),
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.9},
        fontsize=7.4,
        fontweight="bold",
        color="#00664B",
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.95, "pad": 2.0},
        zorder=7,
    )

    ax.text(
        0.99, 0.96,
        f"Wins vs. NMPC-only: {wins}/30 ({100.0 * wins / 30:.1f}%)\nMedian $\\Delta\\mathrm{{EE}}$: {med_d:+.3f} Mbit/kJ | Max: {max_d:+.3f}",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=7.4,
        bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.96, "pad": 2.8},
        zorder=7,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}" for s in s_sorted], rotation=60, ha="right", fontsize=6.8)
    ax.set_xlabel("Unseen Randomized 6-Jammer Scenario Seed (Sorted by $\\Delta\\mathrm{EE}$)")
    ax.set_ylabel(r"$\Delta\mathrm{EE} = \mathrm{EE}_{\mathrm{Res\text{-}QiER}} - \mathrm{EE}_{\mathrm{NMPC\text{-}only}}$ (Mbit/kJ)")
    ax.set_title("Per-Scenario Paired EE Advantage of 5-Seed Residual QiER Over NMPC-only (Seeds 500–529)")
    ax.set_ylim(min(-0.22, float(np.min(d_sorted)) * 1.25), max_d * 1.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.96), fontsize=7.4, framealpha=0.95)

    fig.tight_layout()
    _export(fig, "fig_6j_per_map_delta", out_dirs)
    return {"wins": wins, "median_delta": med_d, "max_delta": max_d, "max_seed": max_seed}


def main():
    apply_ieee_style()
    out_dirs = [Path("paper/figures"), Path("experiments/thesis_figures")]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    methods = ["Residual QiER", "Direct QiER", "NMPC-only", "PSO", "IBUR"]
    rollouts = {m: _run_nominal_4j_rollout(m) for m in methods}

    print("Nominal 4-Jammer Seed-42 Matched NMPC Summary:")
    for m, r in rollouts.items():
        sm = r["summary"]
        print(f"  {m:16s} | EE={sm['ee']:.3f} | Data={sm['data']:.2f} | E={sm['energy']:.2f} | Jerk={sm['rms_jerk']:.2f} | CPU={sm['cpu_ms']:.2f}ms | Viols={sm['viols']}")

    plot_fig_nominal_3d_trajectories(rollouts, out_dirs)
    plot_fig_nominal_kinematics(rollouts, out_dirs)
    plot_fig_nominal_data_energy_radar(rollouts, out_dirs)
    d_stats = plot_fig_6j_per_map_delta(out_dirs)
    print("6-Jammer Per-Map Delta Summary:", json.dumps(d_stats))

    print("Generated 4 thesis diagnostic figures (PDF + 300 DPI PNG) in paper/figures/ and experiments/thesis_figures/:")
    for stem in ["fig_nominal_3d_trajectories", "fig_nominal_kinematics", "fig_nominal_data_energy_radar", "fig_6j_per_map_delta"]:
        for ext in [".pdf", ".png"]:
            p = Path("paper/figures") / f"{stem}{ext}"
            print(f"  - {p.as_posix()} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
