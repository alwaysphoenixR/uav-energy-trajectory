"""
Module: tests.test_multi_uav_swarm
Closed-loop verification of Decentralized Multi-UAV Swarm aligned with SimConfig
(V_max=15.0 m/s, A_max=5.0 m/s^2, z in [20, 100] m, dt=0.2 s, Zeng et al. propulsion)
using Decentralized Projected-NMPC and APF Collision Avoidance Filter.
Introduces intentional diagonal crossing trajectories to test active deconfliction.
"""
import json
import os
import time
import numpy as np

from configs.sim_config import SimConfig
from envs.multi_uav_env import MultiUAVTrajectoryEnv, MultiAirspaceConfig
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from controllers.apf_planner import APFCollisionFilter, APFParams


def test_cooperative_multi_uav_rollout():
    print("=" * 84)
    print("STAGE 4 VALIDATION: Cooperative Dual-UAV Swarm (SimConfig Parity + Projected NMPC + APF)")
    print("=" * 84)

    sim_cfg = SimConfig()
    cfg = MultiAirspaceConfig(
        uav1_start=np.array([100.0, 300.0, 50.0]),
        uav1_dest=np.array([900.0, 700.0, 50.0]),
        iot1_pos=np.array([350.0, 425.0, 0.0]),
        uav2_start=np.array([100.0, 700.0, 50.0]),
        uav2_dest=np.array([900.0, 300.0, 50.0]),
        iot2_pos=np.array([350.0, 575.0, 0.0]),
        z_bounds=(sim_cfg.z_min, sim_cfg.z_max),
        v_max=sim_cfg.v_max,
        a_max=sim_cfg.a_max,
        k_d=sim_cfg.k_d,
        dt=sim_cfg.dt,
        max_steps=450,
    )

    env = MultiUAVTrajectoryEnv(cfg=cfg, sim_cfg=sim_cfg)

    # Two independent decentralized projected-NMPC trackers aligned with SimConfig
    nmpc_params = NMPCParams.from_sim_config(sim_cfg)
    tracker1 = NMPCTracker(params=nmpc_params, solver_mode="projected")
    tracker2 = NMPCTracker(params=nmpc_params, solver_mode="projected")

    # Calibrated 3D APF repulsion for 15 m/s swarm deconfliction at d_safe=70 m
    apf_filter = APFCollisionFilter(APFParams(d_safe=70.0, k_rep=2.0e6, a_rep_max=5.0, t_lead=1.8, k_swirl=0.45))

    obs, _ = env.reset()
    L_step = sim_cfg.l_step
    N = nmpc_params.N_mpc

    solve_times_1 = []
    solve_times_2 = []
    separation_distances = []

    step_count = 0
    done = False
    info = {}

    print("Running SimConfig-aligned crossing trajectory rollout (dt=0.2s, V_max=15 m/s)...")
    while not done and step_count < cfg.max_steps:
        step_count += 1

        p1, v1 = env.uav1.pos, env.uav1.vel
        p2, v2 = env.uav2.pos, env.uav2.vel

        # Harvest IoT node uplink cleanly up to quota (>=4 Mbit per UAV), then navigate to dest
        target1 = np.array([cfg.iot1_pos[0], cfg.iot1_pos[1], sim_cfg.z_min + 2.0]) if (env.total_bits_uav1 / 1e6) < 4.0 else cfg.uav1_dest
        target2 = np.array([cfg.iot2_pos[0], cfg.iot2_pos[1], sim_cfg.z_min + 2.0]) if (env.total_bits_uav2 / 1e6) < 4.0 else cfg.uav2_dest

        d1 = target1 - p1
        d2 = target2 - p2
        dist1 = float(np.linalg.norm(d1))
        dist2 = float(np.linalg.norm(d2))
        u1 = d1 / max(1e-3, dist1)
        u2 = d2 / max(1e-3, dist2)

        p_ref1 = np.zeros((3, N + 1), dtype=np.float64)
        p_ref2 = np.zeros((3, N + 1), dtype=np.float64)
        p_ref1[:, 0] = p1
        p_ref2[:, 0] = p2
        for k in range(1, N + 1):
            p_ref1[:, k] = p1 + min(dist1, k * L_step) * u1
            p_ref2[:, k] = p2 + min(dist2, k * L_step) * u2

        p_ref1_safe = apf_filter.filter_reference_horizon(p_ref1, p2, dt=cfg.dt)
        p_ref2_safe = apf_filter.filter_reference_horizon(p_ref2, p1, dt=cfg.dt)

        t_a = time.perf_counter()
        a_cmd1, _, _ = tracker1.solve(p1, v1, p_ref1_safe)
        t_b = time.perf_counter()
        a_cmd2, _, _ = tracker2.solve(p2, v2, p_ref2_safe)
        t_c = time.perf_counter()

        solve_times_1.append((t_b - t_a) * 1000.0)
        solve_times_2.append((t_c - t_b) * 1000.0)

        obs, rewards, terminated, truncated, info = env.step_with_acc(a_cmd1, a_cmd2)
        d_12 = float(info["d_12"])
        separation_distances.append(d_12)

        assert not np.isnan(a_cmd1).any() and not np.isnan(a_cmd2).any(), "NaN found in accelerations!"
        assert np.linalg.norm(a_cmd1) <= nmpc_params.A_max + 1e-2
        assert np.linalg.norm(a_cmd2) <= nmpc_params.A_max + 1e-2
        assert np.linalg.norm(env.uav1.vel) <= nmpc_params.V_max + 1e-2
        assert np.linalg.norm(env.uav2.vel) <= nmpc_params.V_max + 1e-2
        assert sim_cfg.z_min - 1e-2 <= env.uav1.pos[2] <= sim_cfg.z_max + 1e-2
        assert sim_cfg.z_min - 1e-2 <= env.uav2.pos[2] <= sim_cfg.z_max + 1e-2

        done = terminated or truncated

    min_sep = float(np.min(separation_distances))
    avg_solve_per_uav = float((np.mean(solve_times_1) + np.mean(solve_times_2)) / 2.0)
    concurrent_ms = float(max(np.mean(solve_times_1), np.mean(solve_times_2)))
    mission_time_s = float(step_count * cfg.dt)

    print("\n" + "-" * 84)
    print("DUAL-UAV SWARM EXECUTION METRICS (SimConfig Parity, solver_mode='projected'):")
    print("-" * 84)
    print(f"Total Steps Executed:             {step_count} ({mission_time_s:.1f} s)")
    print(f"Both Destinations Reached:        {info['succ1'] and info['succ2']}")
    print(f"Minimum Separation Distance:      {min_sep:.2f} m (Safety Threshold: >15.0 m)")
    print(f"Joint Harvested IoT Data:         {info['total_data_joint_mbit']:.2f} Mbit (UAV1={info['total_bits_uav1_mbit']:.2f}, UAV2={info['total_bits_uav2_mbit']:.2f})")
    print(f"Total Joint Propulsion Energy:    {info['total_energy_joint_kj']:.2f} kJ")
    print(f"Joint Energy Efficiency (EE):     {info['joint_ee_mbit_per_kj']:.3f} Mbit/kJ")
    print(f"Per-UAV / Concurrent NMPC CPU:    {avg_solve_per_uav:.2f} ms / {concurrent_ms:.2f} ms")
    print(f"Kinematic / Safety Violations:    {info['violation_count']} | Collisions: {int(info['collision_event'])}")
    print("-" * 84)

    assert min_sep > 15.0, f"Minimum separation {min_sep:.2f} m below 15.0 m safety threshold!"
    assert not info["collision_event"], "A structural collision occurred!"
    assert info["violation_count"] == 0, f"Expected 0 violations, got {info['violation_count']}"
    assert info["succ1"] and info["succ2"], "Expected both UAVs to reach destinations!"

    os.makedirs("experiments", exist_ok=True)
    np.save("experiments/swarm_traj_uav1.npy", np.array(env.traj_uav1))
    np.save("experiments/swarm_traj_uav2.npy", np.array(env.traj_uav2))

    swarm_summary = {
        "steps": int(step_count),
        "mission_time_s": round(mission_time_s, 2),
        "both_reached_dest": bool(info["succ1"] and info["succ2"]),
        "min_separation_m": round(min_sep, 2),
        "joint_data_mbit": round(float(info["total_data_joint_mbit"]), 2),
        "uav1_data_mbit": round(float(info["total_bits_uav1_mbit"]), 2),
        "uav2_data_mbit": round(float(info["total_bits_uav2_mbit"]), 2),
        "joint_energy_kj": round(float(info["total_energy_joint_kj"]), 2),
        "joint_ee_mbit_per_kj": round(float(info["joint_ee_mbit_per_kj"]), 3),
        "avg_nmpc_ms": round(avg_solve_per_uav, 2),
        "concurrent_nmpc_ms": round(concurrent_ms, 2),
        "collisions": 1 if info["collision_event"] else 0,
        "violations": int(info["violation_count"]),
        "uav1_start": cfg.uav1_start.tolist(),
        "uav1_dest": cfg.uav1_dest.tolist(),
        "uav2_start": cfg.uav2_start.tolist(),
        "uav2_dest": cfg.uav2_dest.tolist(),
        "iot1_pos": cfg.iot1_pos.tolist(),
        "iot2_pos": cfg.iot2_pos.tolist(),
        "jammer_pos": cfg.jammer_pos.tolist(),
        "t": [round(i * cfg.dt, 4) for i in range(1, step_count + 1)],
        "sep_history": [round(float(x), 3) for x in separation_distances],
        "traj_uav1": np.array(env.traj_uav1).tolist(),
        "traj_uav2": np.array(env.traj_uav2).tolist(),
    }
    with open("experiments/multi_uav_swarm_results.json", "w", encoding="utf-8") as f:
        json.dump(swarm_summary, f, indent=2)

    print(">>> DUAL-UAV APF SWARM VALIDATION TEST PASSED SUCCESSFULLY!")
    print("=" * 84)
    return min_sep, swarm_summary


if __name__ == "__main__":
    test_cooperative_multi_uav_rollout()
