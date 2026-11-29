"""
Module: tests.test_stage1_physics
Comprehensive Stage 1 unit and integration verification suite:
1. Channel accuracy vs Wang et al. (2026) Table VI (5.27 Mbit at d=20 m, no jamming)
2. Observation dimensions (33/34 for M=4, 45/46 for M=6) + 6-jammer scenario generator
3. step_with_acc() step counter & truncation + pre-clipping violation checks
4. PredictiveJammerFleet motion, quadratic fitting, and E_poly (~2-6 m under sigma_obs=2.0 m)
5. Rotary-wing propulsion power U-curve (P(0) = 168.49 W, P(10) < P(0))
6. Parametric CasADi NMPCTracker 50-step closed-loop rollout (0 violations, 0 fallbacks, < 15 ms latency)
7. IEEE plotting theme & auto-generated LaTeX parameter table check
"""
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from configs.sim_config import SimConfig
from envs.uav_dynamics import UAVDynamics, UAVPhysicalParams
from envs.predictive_jammer import PredictiveJammerFleet
from envs.channel_model import WirelessChannel, ChannelParameters
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from utils.ieee_plot_style import apply_ieee_style, save_ieee_fig, SINGLE_COL_W
from paper.generate_tables import generate_params_table


def test_channel_matches_table_vi():
    cfg = SimConfig()
    channel = WirelessChannel(ChannelParameters.from_sim_config(cfg))

    # Zero-jamming reference case (jammer far away / zero power) at d = H_min = 20.0 m
    ch_nojam = WirelessChannel(ChannelParameters(
        p_iot_w=cfg.p_iot_w,
        p_jam_w=0.0,
        rho_0=cfg.rho_0,
        eta=cfg.eta,
        noise_w=cfg.noise_w,
        bandwidth_hz=cfg.bandwidth_hz,
        theta_th_deg=cfg.theta_th_deg,
        kappa_gain=cfg.kappa_gain,
    ))
    p_iot = cfg.p_iot_arr
    p_uav = p_iot + np.array([0.0, 0.0, cfg.z_min])
    data_mbit, sinr_db, _ = ch_nojam.compute_slot_throughput(
        p_uav=p_uav,
        p_iot=p_iot,
        jammer_positions=[np.array([0.0, 0.0, 0.0])],
        jammer_beams=[np.array([0.0, 0.0, 1.0])],
        dt=cfg.dt,
    )
    assert abs(data_mbit - cfg.r_slot_max_mbit) <= 0.05, (
        f"Expected ~{cfg.r_slot_max_mbit} Mbit at H_min=20m, got {data_mbit:.4f} Mbit"
    )

    # Verify directional beam gain suppresses throughput inside main beam vs sidelobe
    p_jam = np.array([300.0, 360.0, 0.0])
    d_to_uav = (p_uav - p_jam) / np.linalg.norm(p_uav - p_jam)
    d_away = np.array([-1.0, 0.0, 0.0])
    rate_in_beam, sinr_in, gains_in = channel.compute_slot_throughput(p_uav, p_iot, [p_jam], [d_to_uav], dt=cfg.dt)
    rate_out_beam, sinr_out, gains_out = channel.compute_slot_throughput(p_uav, p_iot, [p_jam], [d_away], dt=cfg.dt)
    assert gains_in[0] > 0.8 and gains_out[0] < 0.01
    assert rate_in_beam < rate_out_beam and sinr_in < sinr_out
    print(f"[PASS] Channel Table VI check: R(d=20m)={data_mbit:.4f} Mbit (ref {cfg.r_slot_max_mbit}), beam attenuation verified.")


def test_observation_dims_and_scenario_generator():
    for num_jammers, base_dim in [(4, 33), (6, 45)]:
        cfg_no_batt = SimConfig(num_jammers=num_jammers, max_steps=10)
        env_no_batt = UAVTrajectoryEnv(cfg=cfg_no_batt, include_battery_obs=False, seed=42)
        obs0, _ = env_no_batt.reset(seed=42)
        assert obs0.shape == (base_dim,), f"Expected ({base_dim},), got {obs0.shape}"

        env_batt = UAVTrajectoryEnv(cfg=cfg_no_batt, include_battery_obs=True, seed=42)
        obs1, _ = env_batt.reset(seed=42)
        assert obs1.shape == (base_dim + 1,), f"Expected ({base_dim + 1},), got {obs1.shape}"
        assert np.isclose(obs1[-1], 1.0, atol=1e-6), "Initial battery obs must be 1.0"

    # Seeded randomized 6-jammer scenario check
    cfg6 = SimConfig(num_jammers=6)
    fleet = PredictiveJammerFleet(cfg=cfg6, num_jammers=6, seed=7)
    nominal_pos, _ = fleet._build_nominal_fleet()
    p_iot_rand = fleet.reset(randomize=True, seed=7)
    assert 259.5 <= p_iot_rand[0] <= 378.6 and 332.5 <= p_iot_rand[1] <= 475.4
    speeds = np.linalg.norm(fleet.velocities, axis=1)
    assert np.all((speeds >= 0.7 - 1e-6) & (speeds <= 1.5 + 1e-6)), f"Invalid speeds: {speeds}"
    rms_disp = float(np.sqrt(np.mean(np.sum((fleet.positions - nominal_pos) ** 2, axis=1))))
    assert 40.0 <= rms_disp <= 140.0, f"Unexpected jammer perturbation RMS: {rms_disp:.2f}"
    print(f"[PASS] Obs dims (33/34, 45/46) and 6-jammer randomized scenario (RMS={rms_disp:.1f} m) verified.")


def test_step_counters_truncation_and_violations():
    cfg = SimConfig(max_steps=12)
    env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=False, seed=10)
    obs, _ = env.reset(seed=10)

    # Zero-acc damped trajectory stays feasible
    for step_idx in range(1, cfg.max_steps + 1):
        obs, reward, terminated, truncated, info = env.step_with_acc(np.zeros(3))
        assert env.current_step == step_idx
        assert info["step"] == step_idx
        assert not info["kinematic_violation"]
        if step_idx < cfg.max_steps:
            assert not truncated
        else:
            assert truncated

    # Overloaded Direct DRL command [1, 1, 1] -> a_cmd = [5, 5, 5] (norm 8.66 > 5.0) must flag pre-clipping violation
    env.reset(seed=11)
    _, _, _, _, info_viol = env.step(np.array([1.0, 1.0, 1.0]))
    assert info_viol["kinematic_violation"], "Expected pre-clipping violation when ||a|| = 8.66 > 5.0"
    assert info_viol["violation_flags"]["acc"] is True
    assert info_viol["violation_count"] == 1
    print("[PASS] step_with_acc() counter, truncation at max_steps, and pre-clipping violation flags verified.")


def test_predictive_jammer_e_poly():
    cfg = SimConfig(num_jammers=4, max_steps=100, sigma_obs=2.0)
    fleet = PredictiveJammerFleet(cfg=cfg, seed=123)
    dyn = UAVDynamics(
        params=UAVPhysicalParams.from_sim_config(cfg),
        initial_pos=cfg.p_start_arr,
        initial_vel=cfg.v_init_arr,
    )
    fleet.reset(uav_pos=dyn.pos, randomize=False, seed=123)

    for _ in range(80):
        fleet.step_and_predict(dyn.pos)
        a_smooth = np.array([1.2, 0.8, 0.15])
        pos_next, _, _ = dyn.step(a_smooth, cfg.dt, clip_constraints=True, space_bounds=cfg.space_bounds)
        fleet.record_actual_position(pos_next)

    e_poly = fleet.mean_e_poly
    assert np.isfinite(e_poly) and 1.5 <= e_poly <= 6.5, f"Expected E_poly in ~2-6 m, got {e_poly:.3f} m"
    print(f"[PASS] PredictiveJammerFleet quadratic E_poly = {e_poly:.3f} m (sigma_obs={cfg.sigma_obs} m).")


def test_rotary_wing_propulsion_curve():
    cfg = SimConfig()
    dyn = UAVDynamics(params=UAVPhysicalParams.from_sim_config(cfg))
    p_hover = dyn.compute_power(np.zeros(3))
    p_cruise_10 = dyn.compute_power(np.array([10.0, 0.0, 0.0]))
    p_max_15 = dyn.compute_power(np.array([15.0, 0.0, 0.0]))

    assert abs(p_hover - 168.49) <= 0.5, f"Expected P(0)=168.49 W, got {p_hover:.2f} W"
    assert p_cruise_10 < p_hover, f"Expected cruise P(10)={p_cruise_10:.2f} < hover P(0)={p_hover:.2f}"
    assert p_max_15 > p_cruise_10, f"Expected U-shaped drag rise: P(15)={p_max_15:.2f} > P(10)={p_cruise_10:.2f}"
    print(f"[PASS] Propulsion U-curve: P(0)={p_hover:.2f} W, P(10)={p_cruise_10:.2f} W, P(15)={p_max_15:.2f} W.")


def test_parametric_nmpc_closed_loop():
    cfg = SimConfig(num_jammers=4, max_steps=100)
    env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=True, seed=42)
    nmpc_params = NMPCParams.from_sim_config(cfg)
    tracker = NMPCTracker(params=nmpc_params)

    obs, _ = env.reset(seed=42)
    N = nmpc_params.N_mpc
    steps_to_run = 50

    for _ in range(steps_to_run):
        p_cur = env.uav.pos
        v_cur = env.uav.vel
        dir_dest = cfg.p_dest_arr - p_cur
        u_tactical = dir_dest / max(1e-6, float(np.linalg.norm(dir_dest)))

        p_ref = np.zeros((3, N + 1), dtype=np.float64)
        p_ref[:, 0] = p_cur
        for k in range(1, N + 1):
            p_ref[:, k] = p_cur + k * cfg.l_step * u_tactical
            p_ref[2, k] = np.clip(p_ref[2, k], cfg.z_min, cfg.z_max)

        a_opt, p_pred, dt_ms = tracker.solve(p_cur, v_cur, p_ref)
        assert not np.isnan(a_opt).any()
        assert p_pred.shape == (3, N + 1)

        obs, reward, terminated, truncated, info = env.step_with_acc(a_opt)
        assert not info["kinematic_violation"], f"Violation at step {info['step']}: {info['violation_flags']}"
        assert cfg.z_min - 1e-4 <= info["pos"][2] <= cfg.z_max + 1e-4
        assert np.linalg.norm(info["vel"]) <= cfg.v_max + 1e-4
        if terminated or truncated:
            break

    mean_ms = float(np.mean(tracker.solve_times_ms))
    p95_ms = float(np.percentile(tracker.solve_times_ms, 95))
    assert tracker.fallback_count == 0, f"Expected 0 NMPC fallbacks, got {tracker.fallback_count}"
    assert env.violation_count == 0, f"Expected 0 violations, got {env.violation_count}"
    assert len(env.telemetry) == steps_to_run
    assert mean_ms < 15.0, f"NMPC mean solve latency too high: {mean_ms:.2f} ms"
    print(
        f"[PASS] Parametric NMPC 50-step rollout: mean_latency={mean_ms:.2f} ms, "
        f"p95={p95_ms:.2f} ms, fallbacks={tracker.fallback_count}, violations={env.violation_count}."
    )


def test_ieee_plot_and_table_generation():
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W, 2.2))
    v = np.linspace(0.0, 15.0, 50)
    dyn = UAVDynamics(params=UAVPhysicalParams.from_sim_config(SimConfig()))
    p_vals = [dyn.compute_power(float(s)) for s in v]
    ax.plot(v, p_vals, label="Propulsion Power")
    ax.legend()

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_p, png_p = save_ieee_fig(fig, Path(tmpdir) / "power_curve")
        assert pdf_p.exists() and pdf_p.stat().st_size > 0
        assert png_p.exists() and png_p.stat().st_size > 0
        plt.close(fig)

        tex_p = generate_params_table(SimConfig(), Path(tmpdir) / "table_params.tex")
        tex_txt = tex_p.read_text(encoding="utf-8")
        assert "168.49" in tex_txt and "30.0" in tex_txt
    print("[PASS] IEEE plot styling (PDF + 300 DPI PNG) and LaTeX parameter table generation verified.")


if __name__ == "__main__":
    print("=" * 78)
    print("STAGE 1 VERIFICATION SUITE: Exact Wang et al. (2026) + Propulsion + NMPC")
    print("=" * 78)
    test_channel_matches_table_vi()
    test_observation_dims_and_scenario_generator()
    test_step_counters_truncation_and_violations()
    test_predictive_jammer_e_poly()
    test_rotary_wing_propulsion_curve()
    test_parametric_nmpc_closed_loop()
    test_ieee_plot_and_table_generation()
    print("=" * 78)
    print("ALL STAGE 1 PHYSICS & CONTROLLER TESTS PASSED!")
    print("=" * 78)
