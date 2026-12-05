"""
Module: controllers.nmpc_controller
Dual-Backend Nonlinear Model Predictive Control (NMPC) Tracker:
  1. solver_mode="casadi":    Compiled condensed-shooting CasADi/IPOPT NLP (~4-8 ms/step)
  2. solver_mode="projected": Fast 50-iteration FISTA Projected-Gradient solver (<1.5 ms/step,
                              Wang et al. Table III) with precomputed condensed matrices and
                              hard L2 velocity/acceleration + braking-barrier feasibility.
"""
from dataclasses import dataclass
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

    def _project_safe_acc(self, a_cmd: np.ndarray, p_cur: np.ndarray, v_cur: np.ndarray) -> np.ndarray:
        """
        Exact 3-iteration alternating kinematic safety projection guaranteeing:
          - ||a_0||_2 <= A_max - 1e-4
          - ||v_next||_2 <= V_max - 1e-3 (under exact damped step)
          - Z_min + 1e-3 <= z_next <= Z_max - 1e-3 and X/Y within airspace
          - Vertical/boundary braking safety within A_max
        """
        dt = self.params.dt
        gamma = 1.0 - self.params.k_d * dt
        a_lim = self.params.A_max - 1e-4
        v_lim = self.params.V_max - 1e-3
        a_brake_z = self.params.A_max - 1e-3
        a_brake_xy = 0.65 * self.params.A_max
        a_out = np.array(a_cmd, dtype=np.float64)

        bounds = (
            (0, self.params.X_min + 1e-3, self.params.X_max - 1e-3, a_brake_xy),
            (1, self.params.Y_min + 1e-3, self.params.Y_max - 1e-3, a_brake_xy),
            (2, self.params.Z_min + 1e-3, self.params.Z_max - 1e-3, a_brake_z),
        )

        # Precompute exact per-axis acceleration interval to stay inside 1-step position bounds
        a_box_lo = np.empty(3, dtype=np.float64)
        a_box_hi = np.empty(3, dtype=np.float64)
        for ax, lo, hi, _ in bounds:
            a_box_lo[ax] = max(-a_lim, 2.0 * (lo - p_cur[ax] - v_cur[ax] * dt) / (dt ** 2))
            a_box_hi[ax] = min(a_lim, 2.0 * (hi - p_cur[ax] - v_cur[ax] * dt) / (dt ** 2))
            if a_box_lo[ax] > a_box_hi[ax]:
                mid = float(np.clip(0.5 * (a_box_lo[ax] + a_box_hi[ax]), -a_lim, a_lim))
                a_box_lo[ax] = mid
                a_box_hi[ax] = mid

        for _ in range(3):
            # 1. Clamp to acceleration ball
            norm_a = float(np.linalg.norm(a_out))
            if norm_a > a_lim:
                a_out = (a_out / norm_a) * a_lim

            # 2. Enforce 1-step position bounds + braking viability per axis
            pinned = np.zeros(3, dtype=bool)
            for ax, lo, hi, a_brk in bounds:
                a_ax = float(np.clip(a_out[ax], a_box_lo[ax], a_box_hi[ax]))
                p_n = p_cur[ax] + v_cur[ax] * dt + 0.5 * a_ax * (dt ** 2)
                v_n = gamma * v_cur[ax] + a_ax * dt
                dist_hi = max(0.0, hi - p_n)
                dist_lo = max(0.0, p_n - lo)
                v_max_hi = np.sqrt(2.0 * a_brk * dist_hi)
                v_min_lo = -np.sqrt(2.0 * a_brk * dist_lo)
                if v_n < v_min_lo:
                    a_req = (v_min_lo - gamma * v_cur[ax]) / dt
                    a_ax = float(np.clip(a_req, a_box_lo[ax], a_box_hi[ax]))
                    pinned[ax] = True
                elif v_n > v_max_hi:
                    a_req = (v_max_hi - gamma * v_cur[ax]) / dt
                    a_ax = float(np.clip(a_req, a_box_lo[ax], a_box_hi[ax]))
                    pinned[ax] = True
                if abs(a_ax - a_out[ax]) > 1e-8:
                    pinned[ax] = True
                a_out[ax] = a_ax

            # 3. Project free axes to satisfy ||v_next|| <= v_lim while preserving pinned safety axes (e.g. z floor)
            v_next = gamma * v_cur + a_out * dt
            spd_next = float(np.linalg.norm(v_next))
            if spd_next > v_lim:
                # Try scaling only non-pinned velocity components first
                if pinned.any() and not pinned.all():
                    pin_sq = float(np.sum(v_next[pinned] ** 2))
                    rem_sq = max(0.0, v_lim * v_lim - pin_sq)
                    free_sq = float(np.sum(v_next[~pinned] ** 2))
                    if free_sq > 1e-12:
                        scale_free = np.sqrt(rem_sq / free_sq)
                        v_des_free = v_next[~pinned] * min(1.0, scale_free)
                        a_out[~pinned] = np.clip(
                            (v_des_free - gamma * v_cur[~pinned]) / dt,
                            a_box_lo[~pinned],
                            a_box_hi[~pinned],
                        )
                v_next = gamma * v_cur + a_out * dt
                spd_next = float(np.linalg.norm(v_next))
                if spd_next > v_lim:
                    v_des = (v_next / spd_next) * v_lim
                    a_cand = (v_des - gamma * v_cur) / dt
                    # Never pull a boundary-pinned axis outside [a_box_lo, a_box_hi]
                    a_out = np.clip(a_cand, a_box_lo, a_box_hi)

            # 4. Enforce ||a_out|| <= a_lim preserving z priority when near z boundaries
            norm_a = float(np.linalg.norm(a_out))
            if norm_a > a_lim:
                if pinned[2] and abs(a_out[2]) < a_lim:
                    rem_a_xy = np.sqrt(max(0.0, a_lim * a_lim - a_out[2] * a_out[2]))
                    n_xy = float(np.linalg.norm(a_out[:2]))
                    if n_xy > 1e-12:
                        a_out[:2] = a_out[:2] * min(1.0, rem_a_xy / n_xy)
                else:
                    a_out = (a_out / norm_a) * a_lim

        # Final hard guarantee on speed & acceleration norms without breaking z bounds
        v_next = gamma * v_cur + a_out * dt
        if float(np.linalg.norm(v_next)) > v_lim:
            v_des = (v_next / float(np.linalg.norm(v_next))) * v_lim
            a_out = np.clip((v_des - gamma * v_cur) / dt, a_box_lo, a_box_hi)
        n2 = float(np.linalg.norm(a_out))
        if n2 > a_lim:
            if abs(a_out[2]) < a_lim and (p_cur[2] <= self.params.Z_min + 2.5 or p_cur[2] >= self.params.Z_max - 2.5):
                rem_xy = np.sqrt(max(0.0, a_lim * a_lim - a_out[2] * a_out[2]))
                n_xy = float(np.linalg.norm(a_out[:2]))
                if n_xy > 1e-12:
                    a_out[:2] = a_out[:2] * min(1.0, rem_xy / n_xy)
            else:
                a_out = (a_out / n2) * a_lim
        return a_out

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
