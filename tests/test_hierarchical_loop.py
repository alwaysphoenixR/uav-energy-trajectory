"""
Module: tests.test_hierarchical_loop
Integration test for the full hierarchical DRL-NMPC execution loop:
1. High-level SAC/PPO Tactical Planner outputs u in [-1, 1]^3
2. Multi-step reference horizon p_ref(k) = p_current + k * L_step * u is generated
3. Projected & CasADi NMPC solve constrained quadratic program for a*_0
4. Environment executes step with a*_0
5. Kinematic invariants, battery ratio, and latency budgets are verified
"""
import numpy as np

from configs.sim_config import SimConfig
from envs.uav_env import UAVTrajectoryEnv
from controllers.nmpc_controller import NMPCTracker, NMPCParams
from agents.sac_agent import SACAgent
from agents.ppo_agent import ActorCritic


def test_closed_loop_hierarchical_rollout():
    print("=" * 75)
    print("HIERARCHICAL INTEGRATION TEST: Closed-Loop SAC/PPO-NMPC Rollouts")
    print("=" * 75)

    for solver_mode, is_sac, latency_limit_ms in [
        ("projected", True, 2.0),
        ("casadi", False, 20.0),
    ]:
        cfg = SimConfig(max_steps=50, w_e=0.12 if is_sac else 0.0)
        env = UAVTrajectoryEnv(
            cfg=cfg,
            include_battery_obs=is_sac,
            enforce_battery_limit=is_sac,
            seed=42,
        )
        nmpc_params = NMPCParams.from_sim_config(cfg)
        tracker = NMPCTracker(params=nmpc_params, solver_mode=solver_mode)
        obs_dim = env.observation_space.shape[0]
        agent = SACAgent(state_dim=obs_dim, action_dim=3, hidden_dim=128) if is_sac else ActorCritic(state_dim=obs_dim, action_dim=3)

        obs, _ = env.reset(seed=42)
        expected_dim = 34 if is_sac else 33
        assert obs.shape == (expected_dim,), f"Expected {expected_dim}-dim obs, got {obs.shape}"

        solve_times, velocities, accelerations = [], [], []
        done = False
        step_count = 0

        while not done and step_count < cfg.max_steps:
            step_count += 1
            u = agent.get_action(obs, deterministic=True)
            if not is_sac:
                u = u[0]
            assert not np.isnan(u).any(), "Policy output contains NaN!"
            assert (np.abs(u) <= 1.0 + 1e-5).all(), "Policy output exceeds [-1, 1]!"

            p_cur = env.uav.pos
            v_cur = env.uav.vel
            p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
            p_ref[:, 0] = p_cur
            for k in range(1, cfg.n_mpc + 1):
                p_ref[:, k] = p_cur + k * cfg.l_step * u

            a_opt, _, solve_time_ms = tracker.solve(p_cur, v_cur, p_ref)
            solve_times.append(solve_time_ms)
            accelerations.append(float(np.linalg.norm(a_opt)))

            assert not np.isnan(a_opt).any(), f"NMPC acceleration has NaN at step {step_count}!"
            assert np.linalg.norm(a_opt) <= nmpc_params.A_max + 1e-2

            obs, _, terminated, truncated, info = env.step_with_acc(a_opt)
            assert obs.shape == (expected_dim,)
            assert env.current_step == step_count
            assert 0.0 <= info["remaining_battery_ratio"] <= 1.0
            assert not info["kinematic_violation"], f"Violation at step {step_count}!"
            if step_count >= cfg.max_steps:
                assert truncated, "Environment did not truncate at max_steps!"

            speed = float(np.linalg.norm(env.uav.vel))
            altitude = float(env.uav.pos[2])
            velocities.append(speed)
            assert speed <= nmpc_params.V_max + 1e-2
            assert nmpc_params.Z_min - 1e-2 <= altitude <= nmpc_params.Z_max + 1e-2
            done = terminated or truncated

        avg_ms = float(np.mean(solve_times))
        print(
            f"[{solver_mode:9s} | {'SAC' if is_sac else 'PPO'}] steps={step_count}, "
            f"avg_nmpc={avg_ms:.2f} ms, max_v={np.max(velocities):.2f} m/s, "
            f"max_a={np.max(accelerations):.2f} m/s^2, viols={info['violation_count']}"
        )
        assert avg_ms < latency_limit_ms, f"{solver_mode} mean latency {avg_ms:.2f} ms exceeded {latency_limit_ms} ms"

    print(">>> ALL HIERARCHICAL INTEGRATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 75)


def test_projected_nmpc_adversarial_boundary_stress():
    """
    Adversarial boundary stress test: commands 1,000 randomized extreme boundary dives/climbs
    starting from z near z_min=20.05 m and z_max=99.95 m with speed near V_max=14.99 m/s,
    asserting strictly 0 raw pre-clipping kinematic/altitude/box violations across all 1,000 steps.
    """
    rng = np.random.default_rng(42)
    cfg = SimConfig(max_steps=1200)
    env = UAVTrajectoryEnv(cfg=cfg, include_battery_obs=True, include_prior_obs=True, seed=42)
    nmpc_params = NMPCParams.from_sim_config(cfg)
    tracker = NMPCTracker(params=nmpc_params, solver_mode="projected")

    # Test 500 steps near bottom floor + 500 steps near top ceiling with extreme commands
    scenarios = [
        ("floor", np.array([50.0, 50.0, cfg.z_min + 0.05]), -0.40),
        ("ceiling", np.array([950.0, 950.0, cfg.z_max - 0.05]), +0.40),
    ]
    total_steps = 0
    total_viols = 0
    for tag, p0, vz0 in scenarios:
        env.uav.pos = p0.copy()
        v_xy_mag = float(np.sqrt(14.99 ** 2 - vz0 ** 2)) / np.sqrt(2.0)
        sx = -1.0 if tag == "floor" else 1.0
        env.uav.vel = np.array([sx * v_xy_mag, sx * v_xy_mag, vz0], dtype=np.float64)
        for step in range(500):
            total_steps += 1
            if step % 20 == 0:
                u_ext = np.array([-1.0, -1.0, -1.0]) if tag == "floor" else np.array([1.0, 1.0, 1.0])
            else:
                u_ext = rng.uniform(-1.0, 1.0, size=3)
            p_cur = env.uav.pos
            v_cur = env.uav.vel
            p_ref = np.zeros((3, cfg.n_mpc + 1), dtype=np.float64)
            p_ref[:, 0] = p_cur
            for k in range(1, cfg.n_mpc + 1):
                p_ref[:, k] = p_cur + k * cfg.l_step * u_ext

            a_opt, _, _ = tracker.solve(p_cur, v_cur, p_ref)
            _, _, _, _, info = env.step_with_acc(a_opt)
            if info["kinematic_violation"]:
                total_viols += 1
            assert not info["kinematic_violation"], (
                f"Boundary stress violation ({tag}) at step {step}: flags={info['violation_flags']} "
                f"pos={info['pos']} vel={info['vel']} a={a_opt}"
            )
            assert np.linalg.norm(a_opt) <= cfg.a_max + 1e-6
            assert np.linalg.norm(info["vel"]) <= cfg.v_max + 1e-6
            assert cfg.z_min - 1e-6 <= info["pos"][2] <= cfg.z_max + 1e-6

    print(f"[PASS] Projected NMPC adversarial boundary stress test: {total_steps} extreme steps -> {total_viols} violations!")


if __name__ == "__main__":
    test_closed_loop_hierarchical_rollout()
    test_projected_nmpc_adversarial_boundary_stress()
