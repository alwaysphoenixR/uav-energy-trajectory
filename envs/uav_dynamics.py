"""
Module: envs.uav_dynamics
Implementation of UAVDynamics modeling a rotary-wing quadrotor matching
Wang et al. (2026) Eq. (1)-(2) kinematic updates, pre-clipping violation checks,
and Zeng et al. / Qi et al. aerodynamic propulsion energy consumption.
"""
from dataclasses import dataclass
import numpy as np
from configs.sim_config import SimConfig


@dataclass
class UAVPhysicalParams:
    # Kinematic limits (Wang et al. Table VI)
    v_max: float = 15.0
    a_max: float = 5.0
    z_min: float = 20.0
    z_max: float = 100.0
    k_d: float = 0.05  # Aerodynamic damping (s^-1)

    # Rotary-wing aerodynamic propulsion constants (Zeng et al. / Qi et al.)
    p0: float = 79.86
    pi: float = 88.63
    u_tip: float = 120.0
    v0: float = 4.03
    d0: float = 0.6
    rho_air: float = 1.225
    s_rotor: float = 0.05
    a_disk: float = 0.503
    battery_capacity_j: float = 30000.0

    @classmethod
    def from_sim_config(cls, cfg: SimConfig) -> "UAVPhysicalParams":
        return cls(
            v_max=cfg.v_max,
            a_max=cfg.a_max,
            z_min=cfg.z_min,
            z_max=cfg.z_max,
            k_d=cfg.k_d,
            p0=cfg.p0,
            pi=cfg.pi,
            u_tip=cfg.u_tip,
            v0=cfg.v0,
            d0=cfg.d0,
            rho_air=cfg.rho_air,
            s_rotor=cfg.s_rotor,
            a_disk=cfg.a_disk,
            battery_capacity_j=cfg.battery_capacity_j,
        )


class UAVDynamics:
    """
    Simulates rotary-wing quadrotor kinematics (with damping), constraint checking,
    and propulsion energy consumption.
    """

    def __init__(
        self,
        params: UAVPhysicalParams | None = None,
        initial_pos: np.ndarray | None = None,
        initial_vel: np.ndarray | None = None,
    ):
        self.params = params if params is not None else UAVPhysicalParams()
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.acc = np.zeros(3, dtype=np.float64)
        self.total_energy_j: float = 0.0
        self.flight_distance_m: float = 0.0
        self.last_raw_violation: bool = False
        self.last_violation_flags: dict[str, bool] = {
            "acc": False,
            "vel": False,
            "alt": False,
            "oob": False,
        }
        self.reset(initial_pos=initial_pos, initial_vel=initial_vel)

    @property
    def total_energy_joules(self) -> float:
        """Backwards-compatible alias for cumulative energy expended in Joules."""
        return float(self.total_energy_j)

    @property
    def remaining_battery_ratio(self) -> float:
        if self.params.battery_capacity_j <= 0.0:
            return 0.0
        return max(0.0, 1.0 - self.total_energy_j / self.params.battery_capacity_j)

    @property
    def p_hover(self) -> float:
        return float(self.params.p0 + self.params.pi)

    def reset(
        self,
        initial_pos: np.ndarray | None = None,
        initial_vel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resets UAV state, cumulative energy, flight distance, and violation flags."""
        if initial_pos is not None:
            self.pos = np.array(initial_pos, dtype=np.float64)
        else:
            self.pos = np.array([0.0, 0.0, self.params.z_min], dtype=np.float64)

        if initial_vel is not None:
            self.vel = np.array(initial_vel, dtype=np.float64)
        else:
            self.vel = np.zeros(3, dtype=np.float64)

        self.acc = np.zeros(3, dtype=np.float64)
        self.total_energy_j = 0.0
        self.flight_distance_m = 0.0
        self.last_raw_violation = False
        self.last_violation_flags = {"acc": False, "vel": False, "alt": False, "oob": False}
        return self.pos, self.vel

    def compute_power(self, velocity: np.ndarray | float) -> float:
        """
        Calculates instantaneous rotary-wing propulsion power P(v) in Watts
        using the Zeng et al. / Qi et al. blade-profile, induced, and parasitic model:
            P(v) = P0*(1 + 3*||v||^2/U_tip^2)
                 + Pi*(sqrt(1 + ||v||^4/(4*v0^4)) - ||v||^2/(2*v0^2))^0.5
                 + 0.5*d0*rho*s*A*||v||^3
        """
        p = self.params
        if np.ndim(velocity) > 0:
            v = float(np.linalg.norm(np.asarray(velocity, dtype=np.float64)))
        else:
            v = max(0.0, float(velocity))

        p_profile = p.p0 * (1.0 + (3.0 * (v ** 2)) / (p.u_tip ** 2))

        v_ratio_sq = (v ** 2) / (2.0 * (p.v0 ** 2))
        inner_term = np.sqrt(1.0 + v_ratio_sq ** 2) - v_ratio_sq
        p_induced = p.pi * float(np.sqrt(max(0.0, inner_term)))

        p_parasite = 0.5 * p.d0 * p.rho_air * p.s_rotor * p.a_disk * (v ** 3)
        return float(p_profile + p_induced + p_parasite)

    def compute_energy(self, velocity: np.ndarray | float, dt: float) -> float:
        """Computes energy expended in Joules over duration dt."""
        return self.compute_power(velocity) * float(dt)

    def step(
        self,
        commanded_acc: np.ndarray,
        dt: float,
        clip_constraints: bool = True,
        space_bounds: tuple[float, float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Performs Wang et al. Eq. (1)-(2) state transition:
            p(n+1) = p(n) + v(n)*dt + 0.5*a(n)*dt^2
            v(n+1) = v(n) + (a(n) - k_d*v(n))*dt
        Records raw pre-clipping kinematic/bound violation flags BEFORE applying
        optional physical safety clipping.
        """
        dt = float(dt)
        a_raw = np.array(commanded_acc, dtype=np.float64)

        # Evaluate raw pre-clipping candidate state
        raw_pos = self.pos + self.vel * dt + 0.5 * a_raw * (dt ** 2)
        raw_vel = self.vel + (a_raw - self.params.k_d * self.vel) * dt

        acc_viol = bool(np.linalg.norm(a_raw) > self.params.a_max + 1e-6)
        vel_viol = bool(np.linalg.norm(raw_vel) > self.params.v_max + 1e-6)
        alt_viol = bool(
            (raw_pos[2] < self.params.z_min - 1e-6)
            or (raw_pos[2] > self.params.z_max + 1e-6)
        )
        oob_viol = False
        if space_bounds is not None:
            oob_viol = bool(
                raw_pos[0] < -1e-6
                or raw_pos[0] > space_bounds[0] + 1e-6
                or raw_pos[1] < -1e-6
                or raw_pos[1] > space_bounds[1] + 1e-6
            )

        self.last_violation_flags = {
            "acc": acc_viol,
            "vel": vel_viol,
            "alt": alt_viol,
            "oob": oob_viol,
        }
        self.last_raw_violation = acc_viol or vel_viol or alt_viol or oob_viol

        if clip_constraints:
            a_cmd = np.copy(a_raw)
            norm_a = float(np.linalg.norm(a_cmd))
            if norm_a > self.params.a_max:
                a_cmd = (a_cmd / norm_a) * self.params.a_max

            new_pos = self.pos + self.vel * dt + 0.5 * a_cmd * (dt ** 2)
            new_vel = self.vel + (a_cmd - self.params.k_d * self.vel) * dt

            speed = float(np.linalg.norm(new_vel))
            if speed > self.params.v_max:
                new_vel = (new_vel / speed) * self.params.v_max

            if new_pos[2] < self.params.z_min:
                new_pos[2] = self.params.z_min
                new_vel[2] = max(0.0, new_vel[2])
            elif new_pos[2] > self.params.z_max:
                new_pos[2] = self.params.z_max
                new_vel[2] = min(0.0, new_vel[2])
        else:
            a_cmd = a_raw
            new_pos = raw_pos
            new_vel = raw_vel

        self.flight_distance_m += float(np.linalg.norm(new_pos - self.pos))
        self.acc = a_cmd
        self.pos = new_pos
        self.vel = new_vel

        step_energy = self.compute_energy(self.vel, dt)
        self.total_energy_j += step_energy
        return self.pos, self.vel, step_energy
