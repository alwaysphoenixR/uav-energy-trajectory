"""
Module: controllers.nmpc_controller
Dual-Backend Nonlinear Model Predictive Control (NMPC) Tracker:
  1. solver_mode="casadi":    Compiled condensed-shooting CasADi/IPOPT NLP (~4-8 ms/step)
  2. solver_mode="projected": Fast 50-iteration FISTA Projected-Gradient solver (<1.5 ms/step,
                              Wang et al. Table III) with precomputed condensed matrices and
                              hard L2 velocity/acceleration + braking-barrier feasibility.
"""
from dataclasses import dataclass
import math
import time
import casadi as ca
import numpy as np

from configs.sim_config import SimConfig


@dataclass
class NMPCParams:
    N_mpc: int = 5
    dt: float = 0.2
    V_max: float = 15.0
    A_max: float = 5.0
    Z_min: float = 20.0
    Z_max: float = 100.0
    X_min: float = 0.0
    X_max: float = 1000.0
    Y_min: float = 0.0
    Y_max: float = 1000.0
    q_pos: float = 10.0
    r_acc: float = 1.0
    k_d: float = 0.05

    @classmethod
    def from_sim_config(cls, cfg: SimConfig) -> "NMPCParams":
        return cls(
            N_mpc=cfg.n_mpc,
            dt=cfg.dt,
            V_max=cfg.v_max,
            A_max=cfg.a_max,
            Z_min=cfg.z_min,
            Z_max=cfg.z_max,
            X_min=0.0,
            X_max=cfg.space_bounds[0],
            Y_min=0.0,
            Y_max=cfg.space_bounds[1],
            q_pos=cfg.q_weight,
            r_acc=cfg.r_weight,
            k_d=cfg.k_d,
        )


class NMPCTracker:
    """
    Finite-horizon quadratic tracking controller supporting both parametric CasADi IPOPT
    and fast NumPy projected-gradient (FISTA) execution.
    """

    def __init__(self, params: NMPCParams | None = None, solver_mode: str = "casadi"):
        if solver_mode not in ("casadi", "projected"):
            raise ValueError(f"Unknown solver_mode '{solver_mode}'. Use 'casadi' or 'projected'.")
        self.params = params if params is not None else NMPCParams()
        self.solver_mode = solver_mode
        self.fallback_count: int = 0
        self.solve_times_ms: list[float] = []
        self._warm_A: np.ndarray | None = None
        self._warm_lam_g: np.ndarray | None = None

        self._build_projected_matrices()
        if self.solver_mode == "casadi":
            self._build_opti_solver()

    def reset_stats(self) -> None:
        self.fallback_count = 0
        self.solve_times_ms = []
        self._warm_A = None
        self._warm_lam_g = None

    def _build_projected_matrices(self) -> None:
        """
        Precomputes exact condensed linear kinematics matrices for P = P_free(p0, v0) + C_p @ A
        and Hessian H = q_pos * C_p^T @ C_p + r_acc * I for sub-millisecond FISTA updates.
        """
        N = self.params.N_mpc
        dt = self.params.dt
        gamma = 1.0 - self.params.k_d * dt

        C_v = np.zeros((N, N), dtype=np.float64)
        C_p = np.zeros((N, N), dtype=np.float64)
        alpha_v = np.zeros(N, dtype=np.float64)
        alpha_p = np.zeros(N, dtype=np.float64)

        pow_g = 1.0
        pos_v_coeff = 0.0
        for k in range(N):
            pos_v_coeff += dt * pow_g
            pow_g *= gamma
            alpha_p[k] = pos_v_coeff
            alpha_v[k] = pow_g

            C_p[k, k] = 0.5 * (dt ** 2)
            C_v[k, k] = dt
            for j in range(k):
                C_p[k, j] = C_p[k - 1, j] + dt * C_v[k - 1, j]
                C_v[k, j] = gamma * C_v[k - 1, j]

        self._alpha_p = alpha_p
        self._C_p = C_p
        self._C_p_T = C_p.T
        self._H = self.params.q_pos * (C_p.T @ C_p) + self.params.r_acc * np.eye(N, dtype=np.float64)
        self._H2 = 2.0 * self._H
        eig_max = float(np.max(np.linalg.eigvalsh(self._H)))
        self._fista_step = 1.0 / max(1e-8, 2.0 * eig_max)
        self._step_H2 = self._fista_step * self._H2
        self._proj_iters = 50
        # Precompute FISTA momentum scalars once (invariant across steps)
        betas = []
        tf = 1.0
        for _ in range(self._proj_iters):
            tn = 0.5 * (1.0 + (1.0 + 4.0 * tf * tf) ** 0.5)
            betas.append((tf - 1.0) / tn)
            tf = tn
        self._fista_betas = tuple(betas)

    def _build_opti_solver(self) -> None:
        N = self.params.N_mpc
        dt = self.params.dt
        k_d = self.params.k_d

        opti = ca.Opti()

        A = opti.variable(3, N)
        eps_b = opti.variable(1)

        P_init = opti.parameter(3)
        V_init = opti.parameter(3)
        P_ref = opti.parameter(3, N + 1)

        opti.subject_to(eps_b >= 0)

        v_lim_sq = (self.params.V_max - 1e-3) ** 2
        a_lim_sq = (self.params.A_max - 1e-3) ** 2

        p_k = P_init
        v_k = V_init
        p_cols = [p_k]
        cost = 1.0e4 * eps_b + 1.0e5 * (eps_b ** 2)

        for k in range(N):
            p_next = p_k + v_k * dt + 0.5 * A[:, k] * (dt ** 2)
            v_next = v_k + (A[:, k] - k_d * v_k) * dt
            pos_err = p_next - P_ref[:, k + 1]

            cost += self.params.q_pos * ca.dot(pos_err, pos_err)
            cost += self.params.r_acc * ca.dot(A[:, k], A[:, k])

            opti.subject_to(ca.dot(v_next, v_next) <= v_lim_sq)
            opti.subject_to(ca.dot(A[:, k], A[:, k]) <= a_lim_sq)

            opti.subject_to(p_next[2] >= (self.params.Z_min + 0.01) - eps_b)
            opti.subject_to(p_next[2] <= (self.params.Z_max - 0.01) + eps_b)
            opti.subject_to(p_next[0] >= (self.params.X_min + 0.01) - eps_b)
            opti.subject_to(p_next[0] <= (self.params.X_max - 0.01) + eps_b)
            opti.subject_to(p_next[1] >= (self.params.Y_min + 0.01) - eps_b)
            opti.subject_to(p_next[1] <= (self.params.Y_max - 0.01) + eps_b)

            p_k = p_next
            v_k = v_next
            p_cols.append(p_next)

        P_mat = ca.hcat(p_cols)

        a_brake = 0.65 * self.params.A_max
        smooth_eps = 1.0e-4
        for axis, lo, hi in (
            (0, self.params.X_min + 0.01, self.params.X_max - 0.01),
            (1, self.params.Y_min + 0.01, self.params.Y_max - 0.01),
            (2, self.params.Z_min + 0.01, self.params.Z_max - 0.01),
        ):
            v_pos = 0.5 * (v_k[axis] + ca.sqrt(v_k[axis] ** 2 + smooth_eps))
            v_neg = 0.5 * (-v_k[axis] + ca.sqrt(v_k[axis] ** 2 + smooth_eps))
            opti.subject_to(v_pos ** 2 <= 2.0 * a_brake * (hi - p_k[axis] + eps_b))
            opti.subject_to(v_neg ** 2 <= 2.0 * a_brake * (p_k[axis] - lo + eps_b))

        opti.minimize(cost)

        opts = {
            "expand": True,
            "error_on_fail": True,
            "verbose": False,
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 100,
            "ipopt.tol": 1e-3,
            "ipopt.acceptable_tol": 5e-3,
            "ipopt.mu_strategy": "adaptive",
            "ipopt.nlp_scaling_method": "none",
        }
        opti.solver("ipopt", opts)

        self.opti = opti
        self._lam_g_shape = opti.lam_g.shape
        self._nmpc_fn = opti.to_function(
            "nmpc_step",
            [P_init, V_init, P_ref, A],
            [A[:, 0], P_mat, A],
        )

        # Warm up IPOPT / CasADi function once at construction, then clear stats
        p0 = np.array([100.0, 100.0, self.params.Z_min], dtype=np.float64)
        v0 = np.zeros(3, dtype=np.float64)
        pref0 = np.tile(p0[:, None], (1, N + 1))
        self.solve(p0, v0, pref0)
        self.reset_stats()

    @staticmethod
    def _1d_safe_acc_interval(
        p_cur: float,
        v_cur: float,
        lo: float,
        hi: float,
        dt: float,
        gamma: float,
        a_lim: float,
        a_brk: float,
    ) -> tuple[float, float]:
        """
        Closed-form 1D safe acceleration interval [a_lo, a_hi] within [-a_lim, a_lim]
        so next state obeys lo <= p_next <= hi AND 1-step-ahead braking viability.
        """
        if a_lim <= 0.0:
            return 0.0, 0.0
        dt2 = dt * dt
        a_box_lo = max(-a_lim, 2.0 * (lo - p_cur - v_cur * dt) / dt2)
        a_box_hi = min(a_lim, 2.0 * (hi - p_cur - v_cur * dt) / dt2)
        if a_box_lo > a_box_hi:
            mid = float(min(a_lim, max(-a_lim, 0.5 * (a_box_lo + a_box_hi))))
            return mid, mid

        gv = gamma * v_cur
        # Lower braking limit (active only when v_next < 0)
        a_lo = a_box_lo
        p_test = p_cur + v_cur * dt + 0.5 * dt2 * a_lo
        v_test = gv + dt * a_lo
        if v_test < 0.0 and (p_test - (v_test * v_test) / (2.0 * a_brk)) < lo:
            b_q = 2.0 * gv / dt - a_brk
            c_q = (gv * gv - 2.0 * a_brk * (p_cur + v_cur * dt - lo)) / dt2
            disc = max(0.0, b_q * b_q - 4.0 * c_q)
            r = 0.5 * (-b_q - math.sqrt(disc))
            a_lo = max(a_lo, min(a_box_hi, r))

        # Upper braking limit (active only when v_next > 0)
        a_hi = a_box_hi
        p_test = p_cur + v_cur * dt + 0.5 * dt2 * a_hi
        v_test = gv + dt * a_hi
        if v_test > 0.0 and (p_test + (v_test * v_test) / (2.0 * a_brk)) > hi:
            b_q = 2.0 * gv / dt + a_brk
            c_q = (gv * gv - 2.0 * a_brk * (hi - p_cur - v_cur * dt)) / dt2
            disc = max(0.0, b_q * b_q - 4.0 * c_q)
            r = 0.5 * (-b_q + math.sqrt(disc))
            a_hi = min(a_hi, max(a_box_lo, r))

        if a_lo > a_hi:
            mid = min(a_box_hi, max(a_box_lo, 0.5 * (a_lo + a_hi)))
            return mid, mid
        return a_lo, a_hi

    def _project_safe_acc(self, a_cmd: np.ndarray, p_cur: np.ndarray, v_cur: np.ndarray) -> np.ndarray:
        """
        Pure-scalar exact a_z-priority kinematic safety filter matching uav_dynamics.py
        (zero small-array NumPy allocations -> ~10 us/call).
        """
        dt = self.params.dt
        gamma = 1.0 - self.params.k_d * dt
        a_lim = self.params.A_max - 1e-4
        v_lim = self.params.V_max - 2e-3
        # L2-ball invariant orthogonal braking reserves: sqrt(0.70^2 + 0.50^2 + 0.50^2) = 0.995 < 1.0
        a_brk_z = 0.70 * self.params.A_max
        a_brk_xy = 0.50 * self.params.A_max

        ax0 = float(a_cmd[0])
        ay0 = float(a_cmd[1])
        az0 = float(a_cmd[2])
        norm0 = math.sqrt(ax0 * ax0 + ay0 * ay0 + az0 * az0)
        if norm0 > a_lim:
            sc0 = a_lim / norm0
            ax0 *= sc0
            ay0 *= sc0
            az0 *= sc0

        px, py, pz = float(p_cur[0]), float(p_cur[1]), float(p_cur[2])
        vx, vy, vz = float(v_cur[0]), float(v_cur[1]), float(v_cur[2])

        # 1. Exact box/braking intervals on Z and X/Y
        az_lo, az_hi = self._1d_safe_acc_interval(pz, vz, self.params.Z_min + 2e-3, self.params.Z_max - 2e-3, dt, gamma, a_lim, a_brk_z)
        ax_lo0, ax_hi0 = self._1d_safe_acc_interval(px, vx, self.params.X_min + 2e-3, self.params.X_max - 2e-3, dt, gamma, a_lim, a_brk_xy)
        ay_lo0, ay_hi0 = self._1d_safe_acc_interval(py, vy, self.params.Y_min + 2e-3, self.params.Y_max - 2e-3, dt, gamma, a_lim, a_brk_xy)

        ax_min_req = min(ax_lo0, ax_hi0) if ax_lo0 > 0.0 else (max(ax_hi0, ax_lo0) if ax_hi0 < 0.0 else 0.0)
        ay_min_req = min(ay_lo0, ay_hi0) if ay_lo0 > 0.0 else (max(ay_hi0, ay_lo0) if ay_hi0 < 0.0 else 0.0)
        az_disk_cap = math.sqrt(max(0.0, a_lim * a_lim - ax_min_req * ax_min_req - ay_min_req * ay_min_req))

        # 2. Priority clamp a_z within [az_lo, az_hi] without starving mandatory XY wall braking
        az_lo_eff = max(-az_disk_cap, az_lo) if az_lo <= az_disk_cap else az_lo
        az_hi_eff = min(az_disk_cap, az_hi) if az_hi >= -az_disk_cap else az_hi
        if az_lo_eff <= az_hi_eff:
            a_z = min(az_hi_eff, max(az_lo_eff, az0))
        else:
            a_z = min(az_hi, max(az_lo, az0))

        # 3. Project (a_x, a_y) into [ax_lo, ax_hi] x [ay_lo, ay_hi] AND disk a_rem
        a_rem = math.sqrt(max(0.0, a_lim * a_lim - a_z * a_z))
        ax_lo = min(a_rem, max(-a_rem, ax_lo0))
        ax_hi = min(a_rem, max(-a_rem, ax_hi0))
        ay_lo = min(a_rem, max(-a_rem, ay_lo0))
        ay_hi = min(a_rem, max(-a_rem, ay_hi0))
        anc_x = min(ax_hi, max(ax_lo, 0.0))
        anc_y = min(ay_hi, max(ay_lo, 0.0))

        a_x = min(ax_hi, max(ax_lo, ax0))
        a_y = min(ay_hi, max(ay_lo, ay0))
        n_xy = math.sqrt(a_x * a_x + a_y * a_y)
        if n_xy > a_rem:
            dx = a_x - anc_x
            dy = a_y - anc_y
            d2 = dx * dx + dy * dy
            a2 = anc_x * anc_x + anc_y * anc_y
            ad = anc_x * dx + anc_y * dy
            if d2 > 1e-12 and a2 <= a_rem * a_rem + 1e-12:
                disc = max(0.0, ad * ad - d2 * (a2 - a_rem * a_rem))
                t_d = min(1.0, max(0.0, (-ad + math.sqrt(disc)) / d2))
                a_x = anc_x + t_d * dx
                a_y = anc_y + t_d * dy
            else:
                sc = a_rem / max(1e-12, n_xy)
                a_x *= sc
                a_y *= sc

        # 4. Exact L2 velocity check on damped v_next = gamma * v_cur + a * dt
        gvx, gvy, gvz = gamma * vx, gamma * vy, gamma * vz
        vz_n = gvz + a_z * dt
        vx_n = gvx + a_x * dt
        vy_n = gvy + a_y * dt
        v_lim_sq = v_lim * v_lim

        if (vx_n * vx_n + vy_n * vy_n + vz_n * vz_n) > v_lim_sq:
            bx = min(ax_hi, max(ax_lo, -gvx / dt))
            by = min(ay_hi, max(ay_lo, -gvy / dt))
            nb = math.sqrt(bx * bx + by * by)
            if nb > a_rem:
                dx = bx - anc_x
                dy = by - anc_y
                d2 = dx * dx + dy * dy
                a2 = anc_x * anc_x + anc_y * anc_y
                ad = anc_x * dx + anc_y * dy
                if d2 > 1e-12 and a2 <= a_rem * a_rem + 1e-12:
                    disc = max(0.0, ad * ad - d2 * (a2 - a_rem * a_rem))
                    t_d = min(1.0, max(0.0, (-ad + math.sqrt(disc)) / d2))
                    bx = anc_x + t_d * dx
                    by = anc_y + t_d * dy
                else:
                    bx, by = anc_x, anc_y

            l_t, r_t = 0.0, 1.0
            for _ in range(10):
                m_t = 0.5 * (l_t + r_t)
                cx = (1.0 - m_t) * bx + m_t * a_x
                cy = (1.0 - m_t) * by + m_t * a_y
                vx_c = gvx + cx * dt
                vy_c = gvy + cy * dt
                if (vx_c * vx_c + vy_c * vy_c + vz_n * vz_n) <= v_lim_sq:
                    l_t = m_t
                else:
                    r_t = m_t
            a_x = (1.0 - l_t) * bx + l_t * a_x
            a_y = (1.0 - l_t) * by + l_t * a_y
            vx_n = gvx + a_x * dt
            vy_n = gvy + a_y * dt

            if (vx_n * vx_n + vy_n * vy_n + vz_n * vz_n) > v_lim_sq:
                az_damp = min(az_hi, max(az_lo, -gvz / dt))
                l_z, r_z = 0.0, 1.0
                for _ in range(10):
                    m_z = 0.5 * (l_z + r_z)
                    az_t = (1.0 - m_z) * az_damp + m_z * a_z
                    vz_t = gvz + az_t * dt
                    if (vx_n * vx_n + vy_n * vy_n + vz_t * vz_t) <= v_lim_sq:
                        l_z = m_z
                    else:
                        r_z = m_z
                a_z = (1.0 - l_z) * az_damp + l_z * a_z

        return np.array([a_x, a_y, a_z], dtype=np.float64)

    def _project_trajectory_actions(
        self,
        A_cand: np.ndarray,
        p_cur: np.ndarray,
        v_cur: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forward dynamic projection of (N, 3) horizon accelerations onto feasible set."""
        N = self.params.N_mpc
        dt = self.params.dt
        gamma = 1.0 - self.params.k_d * dt

        A_proj = np.empty_like(A_cand)
        P_traj = np.empty((3, N + 1), dtype=np.float64)
        P_traj[:, 0] = p_cur
        p_k = p_cur.copy()
        v_k = v_cur.copy()

        for k in range(N):
            a_k = self._project_safe_acc(A_cand[k], p_k, v_k)
            A_proj[k] = a_k
            p_k = p_k + v_k * dt + 0.5 * a_k * (dt ** 2)
            v_k = gamma * v_k + a_k * dt
            P_traj[:, k + 1] = p_k

        return A_proj, P_traj

    def _solve_projected(
        self,
        p_cur: np.ndarray,
        v_cur: np.ndarray,
        p_ref_arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fast 50-iteration FISTA Projected-Gradient solver matching Wang et al. Table III.
        Solves condensed quadratic tracking problem over horizon A in (N, 3).
        """
        N = self.params.N_mpc
        q_pos = self.params.q_pos
        step_sz = self._fista_step

        # Residual without control inputs: P_free - P_ref[:, 1:], shape (N, 3)
        P_free = p_cur[None, :] + self._alpha_p[:, None] * v_cur[None, :]
        E_0 = P_free - p_ref_arr[:, 1:].T
        grad_step_const = (2.0 * step_sz * q_pos) * (self._C_p_T @ E_0)

        if self._warm_A is not None:
            A_curr = np.vstack([self._warm_A[:, 1:].T, self._warm_A[:, -1:].T])
        else:
            A_curr = np.zeros((N, 3), dtype=np.float64)

        a_lim = self.params.A_max - 1e-4
        a_lim_sq = a_lim * a_lim
        step_H2 = self._step_H2
        Y = A_curr.copy()

        # 50 FISTA updates with fast L2 ball projection, followed by exact kinematic trajectory safety projection
        for beta in self._fista_betas:
            Z = Y - (step_H2 @ Y + grad_step_const)
            sq_norms = Z[:, 0] * Z[:, 0] + Z[:, 1] * Z[:, 1] + Z[:, 2] * Z[:, 2]
            if (sq_norms > a_lim_sq).any():
                scales = np.minimum(1.0, a_lim / np.sqrt(np.maximum(sq_norms, 1e-16)))[:, None]
                A_next = Z * scales
            else:
                A_next = Z
            Y = A_next + beta * (A_next - A_curr)
            A_curr = A_next

        A_final, P_pred = self._project_trajectory_actions(A_curr, p_cur, v_cur)
        self._warm_A = A_final.T
        a_0 = self._project_safe_acc(A_final[0], p_cur, v_cur)
        return a_0, P_pred

    def _safe_l2_fallback(
        self,
        current_p: np.ndarray,
        current_v: np.ndarray,
        p_ref_horizon: np.ndarray,
    ) -> np.ndarray:
        """Convex L2-ball fallback accounting for aerodynamic damping."""
        dt = self.params.dt
        k_d = self.params.k_d
        target_p = p_ref_horizon[:, 1] if p_ref_horizon.shape[1] > 1 else p_ref_horizon[:, 0]
        v_des = (target_p - current_p) / max(1e-6, dt)
        speed_des = float(np.linalg.norm(v_des))
        if speed_des > self.params.V_max - 1e-3:
            v_des = (v_des / speed_des) * (self.params.V_max - 1e-3)
        a_cmd = (v_des - (1.0 - k_d * dt) * current_v) / max(1e-6, dt)
        return self._project_safe_acc(a_cmd, current_p, current_v)

    def solve(
        self,
        current_p: np.ndarray,
        current_v: np.ndarray,
        p_ref_horizon: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Solves the NMPC tracking problem via the configured backend ("casadi" or "projected").
        Returns: (a_opt_0, p_pred_horizon, solve_time_ms)
        """
        t0 = time.perf_counter()
        N = self.params.N_mpc
        p_cur = np.asarray(current_p, dtype=np.float64)
        v_cur = np.asarray(current_v, dtype=np.float64)
        p_ref_arr = np.asarray(p_ref_horizon, dtype=np.float64)

        if self.solver_mode == "projected":
            a_0, p_pred = self._solve_projected(p_cur, v_cur, p_ref_arr)
            solve_time_ms = (time.perf_counter() - t0) * 1000.0
            self.solve_times_ms.append(solve_time_ms)
            return a_0, p_pred, solve_time_ms

        if self._warm_A is not None:
            a_guess = np.hstack([self._warm_A[:, 1:], self._warm_A[:, -1:]]) * 0.9
        else:
            a_guess = np.zeros((3, N), dtype=np.float64)

        try:
            a0_ca, p_pred_ca, a_opt_ca = self._nmpc_fn(
                p_cur, v_cur, p_ref_arr, a_guess
            )
            a_0 = np.asarray(a0_ca, dtype=np.float64).ravel()
            p_pred = np.asarray(p_pred_ca, dtype=np.float64)
            a_opt = np.asarray(a_opt_ca, dtype=np.float64)

            if np.isnan(a_0).any():
                raise RuntimeError("NaN acceleration returned by NMPC solver")

            self._warm_A = a_opt if a_opt.ndim == 2 else a_opt[:, None]

            a_0 = self._project_safe_acc(a_0, p_cur, v_cur)
            solve_time_ms = (time.perf_counter() - t0) * 1000.0
            self.solve_times_ms.append(solve_time_ms)
            return a_0, p_pred, solve_time_ms
        except Exception:
            self.fallback_count += 1
            self._warm_A = None
            self._warm_lam_g = None
            a_fallback = self._safe_l2_fallback(p_cur, v_cur, p_ref_arr)
            p_pred = np.tile(p_cur[:, None], (1, N + 1))
            solve_time_ms = (time.perf_counter() - t0) * 1000.0
            self.solve_times_ms.append(solve_time_ms)
            return a_fallback, p_pred, solve_time_ms
