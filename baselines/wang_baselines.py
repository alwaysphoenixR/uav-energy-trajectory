"""
Module: baselines.wang_baselines
Implements the 4 non-DRL competitors from Wang et al. (IEEE IoT J., 2026) Section VII-A
and Table VII under identical UAVTrajectoryEnv physics, jammers, and stopping rules:
  1. NMPCOnlyBaseline: Pure NMPCTracker following a geometric mission waypoint reference
  2. PSOBaseline:      Receding-horizon vectorized Particle Swarm Optimization
  3. SPOCBaseline:     State-Unpredictable Optimal Control (stochastic/sinusoidal feints)
  4. IBURBaseline:     Intrinsic Belief Update Rule (beam-exposure-driven deceptive feints)
"""
import time
import numpy as np

from configs.sim_config import SimConfig
from controllers.nmpc_controller import NMPCTracker, NMPCParams


class BaseCompetitor:
    """Common interface for deterministic/seeded Table VII non-DRL baselines."""

    def __init__(self, cfg: SimConfig | None = None, seed: int = 42):
        self.cfg = cfg if cfg is not None else SimConfig()
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng(self.seed)

    def _current_waypoint(self, env) -> np.ndarray:
        if env.total_data_mbit < self.cfg.r_required_mbit:
            # Hover slightly above IoT ground node within legal altitude envelope
            return np.array([env.p_iot[0], env.p_iot[1], max(self.cfg.z_min + 2.0, 22.0)], dtype=np.float64)
        return self.cfg.p_dest_arr

    def select_acceleration(self, env) -> tuple[np.ndarray, float]:
        raise NotImplementedError


class NMPCOnlyBaseline(BaseCompetitor):
    """Pure NMPC tracker tracking geometric waypoints without any DRL planner."""

    def __init__(self, cfg: SimConfig | None = None, seed: int = 42, solver_mode: str = "casadi"):
        super().__init__(cfg=cfg, seed=seed)
        self.tracker = NMPCTracker(NMPCParams.from_sim_config(self.cfg), solver_mode=solver_mode)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed=seed)
        self.tracker.reset_stats()

    def select_acceleration(self, env) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        p_cur = env.uav.pos
        v_cur = env.uav.vel
        target = self._current_waypoint(env)

        vec = target - p_cur
        dist = float(np.linalg.norm(vec))
        u_dir = vec / max(1e-6, dist)

        n_mpc = self.cfg.n_mpc
        p_ref = np.zeros((3, n_mpc + 1), dtype=np.float64)
        p_ref[:, 0] = p_cur
        for k in range(1, n_mpc + 1):
            step_len = min(dist, k * self.cfg.l_step)
            p_ref[:, k] = p_cur + step_len * u_dir

        a_opt, _, _ = self.tracker.solve(p_cur, v_cur, p_ref)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        return a_opt, compute_ms


class PSOBaseline(BaseCompetitor):
    """
    Lightweight receding-horizon Particle Swarm Optimization over 3D accelerations,
    maximizing navigation progress, slot data rate, jammer beam evasion, and safety.
    """

    def __init__(
        self,
        cfg: SimConfig | None = None,
        seed: int = 42,
        num_particles: int = 24,
        num_iters: int = 12,
        horizon: int = 4,
    ):
        super().__init__(cfg=cfg, seed=seed)
        self.num_particles = num_particles
        self.num_iters = num_iters
        self.horizon = horizon

    @staticmethod
    def _clip_ball(acc: np.ndarray, limit: float) -> np.ndarray:
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
        scale = np.where(norms > limit, limit / np.maximum(norms, 1e-8), 1.0)
        return acc * scale

    def _evaluate_swarm(self, env, cand_accs: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        dt = cfg.dt
        k_d = cfg.k_d
        target = self._current_waypoint(env)

        pos = np.repeat(env.uav.pos[None, :], len(cand_accs), axis=0)
        vel = np.repeat(env.uav.vel[None, :], len(cand_accs), axis=0)
        init_dist = np.linalg.norm(pos - target[None, :], axis=1)

        p_jams = env.jammer_fleet.positions
        d_beams = env.jammer_fleet.beams
        p_iot = env.p_iot
        cos_th = float(np.cos(np.radians(cfg.theta_th_deg)))

        scores = np.zeros(len(cand_accs), dtype=np.float64)
        for _ in range(self.horizon):
            pos = pos + vel * dt + 0.5 * cand_accs * (dt ** 2)
            vel = vel + (cand_accs - k_d * vel) * dt

            speeds = np.linalg.norm(vel, axis=1)
            vel_viol = np.maximum(0.0, speeds - cfg.v_max)
            z_viol = np.maximum(0.0, cfg.z_min - pos[:, 2]) + np.maximum(0.0, pos[:, 2] - cfg.z_max)
            xy_viol = (
                np.maximum(0.0, -pos[:, 0])
                + np.maximum(0.0, pos[:, 0] - cfg.space_bounds[0])
                + np.maximum(0.0, -pos[:, 1])
                + np.maximum(0.0, pos[:, 1] - cfg.space_bounds[1])
            )

            # Data throughput and jammer beam penalty at rollout step
            d_iot = np.maximum(1.0, np.linalg.norm(pos - p_iot[None, :], axis=1))
            p_rx = cfg.p_iot_w * cfg.rho_0 * (d_iot ** (-cfg.eta))
            interf = np.zeros(len(cand_accs), dtype=np.float64)
            for m in range(len(p_jams)):
                rel_j = pos - p_jams[m][None, :]
                d_j = np.maximum(1.0, np.linalg.norm(rel_j, axis=1))
                cos_off = np.clip(np.sum((rel_j / d_j[:, None]) * d_beams[m][None, :], axis=1), -1.0, 1.0)
                g_beam = 1.0 / (1.0 + np.exp(np.clip(-cfg.kappa_gain * (cos_off - cos_th), -60.0, 60.0)))
                interf += cfg.p_jam_w * cfg.rho_0 * (d_j ** (-cfg.eta)) * g_beam

            sinr = p_rx / (cfg.noise_w + interf)
            data_slot = (cfg.bandwidth_hz * np.log2(1.0 + sinr) * dt) / 1.0e6
            data_weight = 1.2 if env.total_data_mbit < cfg.r_required_mbit else 0.05

            scores += data_weight * (data_slot / cfg.r_slot_max_mbit)
            scores -= 0.15 * np.sum(interf * 1e6) / max(1, len(cand_accs))
            scores -= 8.0 * (vel_viol + z_viol + xy_viol)

        final_dist = np.linalg.norm(pos - target[None, :], axis=1)
        progress = init_dist - final_dist
        scores += 0.6 * progress - 0.02 * np.linalg.norm(cand_accs, axis=1)
        return scores

    def select_acceleration(self, env) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        target = self._current_waypoint(env)
        p_cur = env.uav.pos
        v_cur = env.uav.vel

        dir_vec = target - p_cur
        u_dir = dir_vec / max(1e-6, float(np.linalg.norm(dir_vec)))
        v_des = u_dir * self.cfg.v_max
        a_nom = (v_des - (1.0 - self.cfg.k_d * self.cfg.dt) * v_cur) / self.cfg.dt

        # Initialize particle swarm around nominal guidance + diverse exploratory probes
        half = self.num_particles // 2
        p_pos = np.vstack(
            [
                a_nom[None, :] + self.rng.normal(0.0, 1.5, size=(half, 3)),
                self.rng.uniform(-self.cfg.a_max, self.cfg.a_max, size=(self.num_particles - half, 3)),
            ]
        )
        p_pos = self._clip_ball(p_pos, self.cfg.a_max)
        p_vel = self.rng.normal(0.0, 0.8, size=(self.num_particles, 3))

        p_best = p_pos.copy()
        p_best_scores = self._evaluate_swarm(env, p_pos)
        g_idx = int(np.argmax(p_best_scores))
        g_best = p_best[g_idx].copy()
        g_best_score = float(p_best_scores[g_idx])

        w_inertia, c1, c2 = 0.55, 1.35, 1.45
        for _ in range(self.num_iters):
            r1 = self.rng.random((self.num_particles, 1))
            r2 = self.rng.random((self.num_particles, 1))
            p_vel = w_inertia * p_vel + c1 * r1 * (p_best - p_pos) + c2 * r2 * (g_best[None, :] - p_pos)
            p_pos = self._clip_ball(p_pos + p_vel, self.cfg.a_max)

            scores = self._evaluate_swarm(env, p_pos)
            improved = scores > p_best_scores
            p_best[improved] = p_pos[improved]
            p_best_scores[improved] = scores[improved]

            cur_best_idx = int(np.argmax(p_best_scores))
            if p_best_scores[cur_best_idx] > g_best_score:
                g_best_score = float(p_best_scores[cur_best_idx])
                g_best = p_best[cur_best_idx].copy()

        compute_ms = (time.perf_counter() - t0) * 1000.0
        return g_best, compute_ms


class SPOCBaseline(BaseCompetitor):
    """
    State-Unpredictable Optimal Control (Wang et al. Section VII-A):
    PD target navigation superposed with multi-frequency sinusoidal + Gaussian
    unpredictability perturbations to degrade jammer polynomial extrapolation.
    """

    def __init__(self, cfg: SimConfig | None = None, seed: int = 42):
        super().__init__(cfg=cfg, seed=seed)
        self._step_idx = 0

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed=seed)
        self._step_idx = 0

    def select_acceleration(self, env) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        self._step_idx += 1
        t = self._step_idx * self.cfg.dt

        p_cur = env.uav.pos
        v_cur = env.uav.vel
        target = self._current_waypoint(env)

        vec = target - p_cur
        dist = float(np.linalg.norm(vec))
        u_dir = vec / max(1e-6, dist)
        target_speed = min(self.cfg.v_max * 0.90, max(4.0, dist / 2.5))
        v_des = u_dir * target_speed

        a_nav = 1.6 * (v_des - v_cur) + self.cfg.k_d * v_cur

        # High-frequency sinusoidal + Gaussian state-unpredictable perturbation
        pert_sin = np.array(
            [
                2.2 * np.sin(3.7 * t),
                2.2 * np.cos(4.3 * t + 0.8),
                1.1 * np.sin(5.1 * t + 1.4),
            ],
            dtype=np.float64,
        )
        pert_rand = self.rng.normal(0.0, 1.35, size=3)

        # Gentle altitude guard within [z_min + 3, z_max - 3]
        if p_cur[2] < self.cfg.z_min + 3.0 and v_cur[2] < 0.0:
            pert_sin[2] = abs(pert_sin[2]) + 1.5
            pert_rand[2] = abs(pert_rand[2])
        elif p_cur[2] > self.cfg.z_max - 3.0 and v_cur[2] > 0.0:
            pert_sin[2] = -abs(pert_sin[2]) - 1.5
            pert_rand[2] = -abs(pert_rand[2])

        a_cmd = a_nav + pert_sin + pert_rand
        norm_a = float(np.linalg.norm(a_cmd))
        if norm_a > self.cfg.a_max:
            a_cmd = (a_cmd / norm_a) * self.cfg.a_max

        compute_ms = (time.perf_counter() - t0) * 1000.0
        return a_cmd, compute_ms


class IBURBaseline(BaseCompetitor):
    """
    Intrinsic Belief Update Rule (Wang et al. Section VII-A):
    Maintains an exponential belief over directional jammer beam exposure and
    applies lateral/vertical deceptive feints perpendicular to aligned jammer rays.
    """

    def __init__(self, cfg: SimConfig | None = None, seed: int = 42):
        super().__init__(cfg=cfg, seed=seed)
        self.belief = np.zeros(self.cfg.num_jammers, dtype=np.float64)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed=seed)
        self.belief = np.zeros(self.cfg.num_jammers, dtype=np.float64)

    def select_acceleration(self, env) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        p_cur = env.uav.pos
        v_cur = env.uav.vel
        target = self._current_waypoint(env)

        vec = target - p_cur
        dist = float(np.linalg.norm(vec))
        u_dir = vec / max(1e-6, dist)
        v_des = u_dir * min(self.cfg.v_max * 0.92, max(4.0, dist / 2.2))
        a_nav = 1.5 * (v_des - v_cur) + self.cfg.k_d * v_cur

        # Update intrinsic threat belief from live jammer beam alignments
        a_feint = np.zeros(3, dtype=np.float64)
        p_jams = env.jammer_fleet.positions
        d_beams = env.jammer_fleet.beams

        for m in range(env.cfg.num_jammers):
            g_beam = env.channel.compute_beam_gain(p_cur, p_jams[m], d_beams[m])
            self.belief[m] = 0.65 * self.belief[m] + 0.35 * g_beam

            if self.belief[m] > 0.20:
                rel = p_cur - p_jams[m]
                d_jm = max(10.0, float(np.linalg.norm(rel)))
                ray = d_beams[m]
                perp = rel - np.dot(rel, ray) * ray
                perp_norm = float(np.linalg.norm(perp))
                if perp_norm < 1e-3:
                    # Deterministic cross-product side-step perpendicular to beam ray
                    perp = np.cross(ray, np.array([0.0, 0.0, 1.0]))
                    perp_norm = max(1e-3, float(np.linalg.norm(perp)))
                lat_dir = perp / perp_norm
                weight = 3.2 * self.belief[m] * min(1.0, 150.0 / d_jm)
                a_feint += weight * lat_dir

        # Soft altitude boundary spring
        if p_cur[2] < self.cfg.z_min + 2.5:
            a_feint[2] += 2.0
        elif p_cur[2] > self.cfg.z_max - 2.5:
            a_feint[2] -= 2.0

        a_cmd = a_nav + a_feint
        norm_a = float(np.linalg.norm(a_cmd))
        if norm_a > self.cfg.a_max:
            a_cmd = (a_cmd / norm_a) * self.cfg.a_max

        compute_ms = (time.perf_counter() - t0) * 1000.0
        return a_cmd, compute_ms
