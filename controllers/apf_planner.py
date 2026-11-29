"""
Module: controllers.apf_planner
Artificial Potential Field (APF) Collision Avoidance Safety Filter.
Computes smooth repulsive potential forces and safety-modified reference
trajectories for decentralized multi-UAV swarms.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class APFParams:
    d_safe: float = 30.0        # Safe separation threshold (m)
    k_rep: float = 50.0         # Repulsive field gain constant
    a_rep_max: float = 4.0      # Maximum repulsive acceleration (m/s^2)
    t_lead: float = 1.2         # Anticipatory velocity-lead time (s)
    k_swirl: float = 0.35       # Right-hand tangential swirl factor to prevent collinear deadlock


class APFCollisionFilter:
    """
    Artificial Potential Field (APF) safety filter for multi-UAV deconfliction.
    Combines radial inverse-distance repulsion with a right-hand rotational term
    so crossing high-speed UAVs deflect smoothly without deadlock.
    """
    def __init__(self, params: APFParams = None):
        self.params = params if params is not None else APFParams()

    def compute_repulsive_acc(self, p_own: np.ndarray, p_other: np.ndarray) -> np.ndarray:
        """
        Computes repulsive + rotational deconfliction vector when d_12 <= d_safe.
        """
        rel_vec = p_own - p_other
        d_12 = float(np.linalg.norm(rel_vec))

        if d_12 < 1e-4:
            direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            d_12 = 1e-3
        else:
            direction = rel_vec / d_12

        if d_12 <= self.params.d_safe:
            repulsive_mag = self.params.k_rep * (1.0 / d_12 - 1.0 / self.params.d_safe) * (1.0 / (d_12 ** 2))
            # Add gentle right-hand XY tangential swirl + slight altitude offset to break symmetry
            tang = np.array([-direction[1], direction[0], 0.0], dtype=np.float64)
            tang_norm = float(np.linalg.norm(tang))
            if tang_norm > 1e-6:
                tang /= tang_norm
            a_rep = repulsive_mag * (direction + self.params.k_swirl * tang)
            norm_a = float(np.linalg.norm(a_rep))
            if norm_a > self.params.a_rep_max:
                a_rep = (a_rep / norm_a) * self.params.a_rep_max
            return a_rep
        return np.zeros(3, dtype=np.float64)

    def filter_reference_horizon(self, p_ref_horizon: np.ndarray, p_other: np.ndarray, dt: float = 0.2) -> np.ndarray:
        """
        Modifies tactical waypoint reference horizon using APF repulsive field:
        p_ref_safe[:, k] += a_rep * (t_lead * (k * dt) + 0.5 * (k * dt)^2)
        """
        p_own_current = p_ref_horizon[:, 0]
        a_rep = self.compute_repulsive_acc(p_own_current, p_other)

        p_ref_safe = np.copy(p_ref_horizon)
        if np.linalg.norm(a_rep) > 1e-5:
            n_pts = p_ref_horizon.shape[1]
            for k in range(1, n_pts):
                tk = k * dt
                p_ref_safe[:, k] += a_rep * (self.params.t_lead * tk + 0.5 * (tk ** 2))

        return p_ref_safe
