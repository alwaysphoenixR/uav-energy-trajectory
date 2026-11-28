"""
Module: controllers.nmpc_controller
CasADi-based Nonlinear Model Predictive Control (NMPC) Tracker.
Solves constrained quadratic program within <15 ms to enforce physical safety,
kinematic acceleration and velocity limits, and soft-constrained altitude bounds.
"""
from dataclasses import dataclass
import numpy as np
import casadi as ca
import time


@dataclass
class NMPCParams:
    N_mpc: int = 5                  # Prediction horizon
    dt: float = 0.5                 # Sampling time (s)
    V_max: float = 20.0             # Max speed (m/s)
    A_max: float = 5.0              # Max acceleration (m/s^2)
    Z_min: float = 20.0             # Min altitude (m)
    Z_max: float = 200.0            # Max altitude (m)
    q_pos: float = 10.0             # Tracking error weight
    r_acc: float = 0.1              # Control effort weight


class NMPCTracker:
    """
    CasADi finite-horizon quadratic tracking controller.
    """

    def __init__(self, params: NMPCParams = None):
        self.params = params if params is not None else NMPCParams()
        self._build_opti_solver()

    def _build_opti_solver(self):
        """
        Formulates the constrained NLP tracking formulation using CasADi Opti:
        min sum_{k=0}^{N_mpc-1} ||p(k) - p_ref(k)||_Q^2 + ||a(k)||_R^2 + 1e4 * eps_z^2
        s.t.
            p(k+1) = p(k) + v(k)*dt + 0.5*a(k)*dt^2
            v(k+1) = v(k) + a(k)*dt
            ||v(k)||_2 <= V_max
            ||a(k)||_2 <= A_max
            Z_min - eps_z <= p_z(k) <= Z_max + eps_z, eps_z >= 0
        """
        N = self.params.N_mpc
        dt = self.params.dt

        opti = ca.Opti()

        # Decision variables
        P = opti.variable(3, N + 1)  # Positions
        V = opti.variable(3, N + 1)  # Velocities
        A = opti.variable(3, N)      # Accelerations
        eps_z = opti.variable(N)     # Soft slack for altitude bounds (guarantees feasibility)

        # Parameters (Inputs to solver at each step)
        P_init = opti.parameter(3)
        V_init = opti.parameter(3)
        P_ref = opti.parameter(3, N + 1)

        # Initial boundary conditions
        opti.subject_to(P[:, 0] == P_init)
        opti.subject_to(V[:, 0] == V_init)
        opti.subject_to(eps_z >= 0)

        cost = 0
        for k in range(N):
            pos_err = P[:, k + 1] - P_ref[:, k + 1]
            cost += self.params.q_pos * ca.dot(pos_err, pos_err)
            cost += self.params.r_acc * ca.dot(A[:, k], A[:, k])
            cost += 1.0e4 * (eps_z[k] ** 2)

            # Kinematic state transition constraints
            opti.subject_to(P[:, k + 1] == P[:, k] + V[:, k] * dt + 0.5 * A[:, k] * (dt ** 2))
            opti.subject_to(V[:, k + 1] == V[:, k] + A[:, k] * dt)

            # Hard velocity constraint: ||v||^2 <= (V_max - 1e-4)^2
            opti.subject_to(ca.dot(V[:, k + 1], V[:, k + 1]) <= (self.params.V_max - 1e-4) ** 2)

            # Hard acceleration constraint: ||a||^2 <= (A_max - 1e-4)^2
            opti.subject_to(ca.dot(A[:, k], A[:, k]) <= (self.params.A_max - 1e-4) ** 2)

            # Soft-constrained altitude limits
            opti.subject_to(P[2, k + 1] >= self.params.Z_min - eps_z[k])
            opti.subject_to(P[2, k + 1] <= self.params.Z_max + eps_z[k])

        opti.minimize(cost)

        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 80,
            "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 1e-3,
        }
        opti.solver("ipopt", opts)

        self.opti = opti
        self.P = P
        self.V = V
        self.A = A
        self.eps_z = eps_z
        self.P_init = P_init
        self.V_init = V_init
        self.P_ref = P_ref

        # Warm up IPOPT DLL / solver initialization once at construction time
        p0 = np.array([50.0, 50.0, 50.0], dtype=np.float64)
        v0 = np.zeros(3, dtype=np.float64)
        pref0 = np.tile(p0[:, None], (1, N + 1))
        self.solve(p0, v0, pref0)

    def _safe_l2_fallback(self, current_p: np.ndarray, current_v: np.ndarray, p_ref_horizon: np.ndarray) -> np.ndarray:
        """Convex L2-ball safe fallback guaranteeing ||a||_2 <= A_max and ||v_next||_2 <= V_max."""
        dt = self.params.dt
        target_p = p_ref_horizon[:, 1] if p_ref_horizon.shape[1] > 1 else p_ref_horizon[:, 0]
        v_des = (target_p - current_p) / max(1e-6, dt)
        speed_des = np.linalg.norm(v_des)
        if speed_des > self.params.V_max:
            v_des = (v_des / speed_des) * self.params.V_max
        a_cmd = (v_des - current_v) / max(1e-6, dt)
        norm_a = np.linalg.norm(a_cmd)
        if norm_a > self.params.A_max:
            a_cmd = (a_cmd / norm_a) * self.params.A_max
        return a_cmd

    def solve(self, current_p: np.ndarray, current_v: np.ndarray, p_ref_horizon: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Solves the tracking optimization problem.
        """
        t0 = time.perf_counter()
        N = self.params.N_mpc
        p_cur = np.array(current_p, dtype=np.float64)
        v_cur = np.array(current_v, dtype=np.float64)
        p_ref_arr = np.array(p_ref_horizon, dtype=np.float64)

        self.opti.set_value(self.P_init, p_cur)
        self.opti.set_value(self.V_init, v_cur)
        self.opti.set_value(self.P_ref, p_ref_arr)

        # Feasible primal initialization
        self.opti.set_initial(self.P, np.tile(p_cur[:, None], (1, N + 1)))
        self.opti.set_initial(self.V, np.tile(v_cur[:, None], (1, N + 1)))
        self.opti.set_initial(self.A, np.zeros((3, N)))
        self.opti.set_initial(self.eps_z, np.zeros(N))

        try:
            sol = self.opti.solve()
            solve_time_ms = (time.perf_counter() - t0) * 1000.0

            a_opt = sol.value(self.A)
            a_0 = np.array(a_opt[:, 0] if a_opt.ndim > 1 else a_opt, dtype=np.float64)
            p_pred = np.array(sol.value(self.P), dtype=np.float64)

            # Final hard safety projection on L2 norms
            norm_a = np.linalg.norm(a_0)
            if norm_a > self.params.A_max:
                a_0 = (a_0 / norm_a) * (self.params.A_max - 1e-4)
            v_next = v_cur + a_0 * self.params.dt
            if np.linalg.norm(v_next) > self.params.V_max:
                a_0 = self._safe_l2_fallback(p_cur, v_cur, p_ref_arr)

            return a_0, p_pred, solve_time_ms
        except Exception:
            solve_time_ms = (time.perf_counter() - t0) * 1000.0
            a_fallback = self._safe_l2_fallback(p_cur, v_cur, p_ref_arr)
            p_pred = np.tile(p_cur[:, None], (1, N + 1))
            return a_fallback, p_pred, solve_time_ms
