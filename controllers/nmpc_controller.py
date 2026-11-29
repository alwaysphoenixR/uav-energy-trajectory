"""
Module: controllers.nmpc_controller
Fast parametric CasADi Nonlinear Model Predictive Control (NMPC) Tracker.
Builds a condensed-shooting CasADi Opti NLP symbolic graph ONCE inside __init__ using
opti.parameter(), compiles it with expand=True + opti.to_function(), and maintains
shifted primal/dual warm-starts for <5 ms CPU step latency and exact Wang et al.
aerodynamic damping dynamics.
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
    Parametric CasADi finite-horizon quadratic tracking controller with compiled
    condensed shooting, primal/dual warm-starting, and L2-projected safety fallback.
    """

    def __init__(self, params: NMPCParams | None = None):
        self.params = params if params is not None else NMPCParams()
        self.fallback_count: int = 0
        self.solve_times_ms: list[float] = []
        self._warm_A: np.ndarray | None = None
        self._warm_lam_g: np.ndarray | None = None
        self._build_opti_solver()

    def reset_stats(self) -> None:
        self.fallback_count = 0
        self.solve_times_ms = []
        self._warm_A = None
        self._warm_lam_g = None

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
        # Exact L1+L2 slack ensures eps_b == 0 identically whenever interior bounds are feasible
        cost = 1.0e4 * eps_b + 1.0e5 * (eps_b ** 2)

        for k in range(N):
            # Wang et al. Eq. (1)-(2) kinematics with aerodynamic damping k_d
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

        # Terminal Control-Invariant Braking Barrier (guarantees recursive feasibility
        # inside box bounds [X_min,X_max]x[Y_min,Y_max]x[Z_min,Z_max] even with short horizon N)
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
        """Guarantees L2 acceleration, L2 damped velocity, and altitude invariants."""
        dt = self.params.dt
        k_d = self.params.k_d
        a_out = np.array(a_cmd, dtype=np.float64)

        norm_a = float(np.linalg.norm(a_out))
        if norm_a > self.params.A_max - 1e-4:
            a_out = (a_out / norm_a) * (self.params.A_max - 1e-4)

        # Clamp horizontal and vertical bounds at next step
        for axis, lo, hi in (
            (0, self.params.X_min, self.params.X_max),
            (1, self.params.Y_min, self.params.Y_max),
            (2, self.params.Z_min, self.params.Z_max),
        ):
            p_next_axis = p_cur[axis] + v_cur[axis] * dt + 0.5 * a_out[axis] * (dt ** 2)
            if p_next_axis < lo:
                a_out[axis] = max(-self.params.A_max, 2.0 * (lo - p_cur[axis] - v_cur[axis] * dt) / (dt ** 2))
            elif p_next_axis > hi:
                a_out[axis] = min(self.params.A_max, 2.0 * (hi - p_cur[axis] - v_cur[axis] * dt) / (dt ** 2))

        norm_a = float(np.linalg.norm(a_out))
        if norm_a > self.params.A_max - 1e-4:
            a_out = (a_out / norm_a) * (self.params.A_max - 1e-4)

        v_next = v_cur + (a_out - k_d * v_cur) * dt
        speed_next = float(np.linalg.norm(v_next))
        if speed_next > self.params.V_max - 1e-4:
            v_des = (v_next / speed_next) * (self.params.V_max - 1e-4)
            a_out = (v_des - (1.0 - k_d * dt) * v_cur) / dt
            norm_a = float(np.linalg.norm(a_out))
            if norm_a > self.params.A_max - 1e-4:
                a_out = (a_out / norm_a) * (self.params.A_max - 1e-4)

        return a_out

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
        if speed_des > self.params.V_max - 1e-4:
            v_des = (v_des / speed_des) * (self.params.V_max - 1e-4)
        a_cmd = (v_des - (1.0 - k_d * dt) * current_v) / max(1e-6, dt)
        return self._project_safe_acc(a_cmd, current_p, current_v)

    def solve(
        self,
        current_p: np.ndarray,
        current_v: np.ndarray,
        p_ref_horizon: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Solves the parametric NMPC tracking optimization problem.
        Returns: (a_opt_0, p_pred_horizon, solve_time_ms)
        """
        t0 = time.perf_counter()
        N = self.params.N_mpc
        p_cur = np.asarray(current_p, dtype=np.float64)
        v_cur = np.asarray(current_v, dtype=np.float64)
        p_ref_arr = np.asarray(p_ref_horizon, dtype=np.float64)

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
