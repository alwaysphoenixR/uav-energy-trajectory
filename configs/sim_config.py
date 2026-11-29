"""
Module: configs.sim_config
Single Source of Truth for all simulation constants from Wang et al. (IEEE IoT J., 2026)
Table VI plus rotary-wing propulsion parameters (Zeng et al. / Qi et al.).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class SimConfig:
    """Unified simulation, channel, jammer, NMPC, reward, and propulsion parameters."""

    # 3D Airspace bounds [X, Y, Z_space] in meters
    space_bounds: tuple[float, float, float] = (1000.0, 1000.0, 300.0)

    # Mission geometry and throughput requirement
    p_start: tuple[float, float, float] = (100.0, 100.0, 20.0)
    p_dest: tuple[float, float, float] = (800.0, 1000.0, 50.0)
    v_init: tuple[float, float, float] = (5.0, 5.0, 0.0)
    p_iot: tuple[float, float, float] = (300.0, 400.0, 0.0)
    r_required_mbit: float = 4.0
    dest_tol: float = 25.0

    # Timing and physical kinematic limits (Wang et al. Eq. 1-2, Table VI)
    dt: float = 0.2
    max_steps: int = 600
    v_max: float = 15.0
    a_max: float = 5.0
    z_min: float = 20.0
    z_max: float = 100.0
    k_d: float = 0.05  # Aerodynamic damping (s^-1)

    # Wireless channel parameters (Wang et al. Eq. 10-18, Table VI)
    p_iot_w: float = 1.0
    p_jam_w: float = 3.0
    rho_0: float = 5.0e-4
    eta: float = 2.1
    noise_w: float = 1.0e-10
    bandwidth_hz: float = 2.0e6
    r_slot_max_mbit: float = 5.27

    # Predictive directional jammers (Wang et al. Section III-B, Eq. 3-9)
    num_jammers: int = 4
    theta_th_deg: float = 25.0
    kappa_gain: float = 20.0
    l_obs: int = 10
    k_fit: int = 2
    delta_n: int = 1
    sigma_obs: float = 2.0

    # Tactical waypoint planner and NMPC parameters
    l_step: float = 5.0
    n_ppo: int = 5
    n_mpc: int = 5
    q_weight: float = 10.0
    r_weight: float = 1.0

    # Base reward weights (Wang et al. Eq. 25, 27, 30, 31)
    w_d: float = 1.0
    w_u: float = 0.30
    w_n: float = 0.20
    w_c: float = 5.0
    g_safe: float = 0.5
    r_beam_ref: float = 10.0
    w_e: float = 0.0           # 0.0 for baseline, >0.0 for energy-aware proposed method
    w_ee: float = 0.0          # Instantaneous energy-efficiency reward weight (0.0 baseline)
    ee_norm: float = 150.0     # Normalization scale (Mbit/kJ) near IoT uplink corridor
    ee_data_cap_mbit: float = 35.0  # Soft saturation cap preventing infinite IoT hovering

    # Rotary-wing propulsion parameters (Zeng et al. / Qi et al.)
    p0: float = 79.86
    pi: float = 88.63
    u_tip: float = 120.0
    v0: float = 4.03
    d0: float = 0.6
    rho_air: float = 1.225
    s_rotor: float = 0.05
    a_disk: float = 0.503
    battery_capacity_j: float = 30000.0

    @property
    def p_start_arr(self) -> np.ndarray:
        return np.array(self.p_start, dtype=np.float64)

    @property
    def p_dest_arr(self) -> np.ndarray:
        return np.array(self.p_dest, dtype=np.float64)

    @property
    def v_init_arr(self) -> np.ndarray:
        return np.array(self.v_init, dtype=np.float64)

    @property
    def p_iot_arr(self) -> np.ndarray:
        return np.array(self.p_iot, dtype=np.float64)

    @property
    def d_mis(self) -> float:
        return float(np.linalg.norm(self.p_dest_arr - self.p_start_arr))

    @property
    def p_hover(self) -> float:
        """Exact hover propulsion power P(0) = P0 + Pi in Watts."""
        return float(self.p0 + self.pi)
