"""
Module: controllers.geometric_prior
Shared geometric nominal guidance helper used identically by both NMPCOnlyBaseline
and the Phase-1 Residual QiER-SAC-NMPC tactical policy so there is zero divergence
between the baseline waypoint reference and the learned residual prior.
"""
import numpy as np


def nominal_target(env) -> np.ndarray:
    """
    Returns the active geometric mission target:
      - Hover point directly above the IoT node at legal altitude z_hover = max(z_min + 2, 22)
        while total collected uplink data is below r_required_mbit;
      - Destination waypoint p_dest once the IoT quota is satisfied.
    """
    if env.total_data_mbit < env.cfg.r_required_mbit:
        return np.array(
            [env.p_iot[0], env.p_iot[1], max(env.cfg.z_min + 2.0, 22.0)],
            dtype=np.float64,
        )
    return env.cfg.p_dest_arr


def u_nom_and_dist(env) -> tuple[np.ndarray, float]:
    """Computes the unit nominal guidance vector in [-1, 1]^3 and distance to target."""
    target = nominal_target(env)
    vec = target - env.uav.pos
    dist = float(np.linalg.norm(vec))
    u_dir = np.clip(vec / max(1e-6, dist), -1.0, 1.0)
    return u_dir.astype(np.float64), dist


def u_nom(env) -> np.ndarray:
    """Returns normalized 3D geometric guidance direction in [-1, 1]^3."""
    u_dir, _ = u_nom_and_dist(env)
    return u_dir


def build_horizon_p_ref(
    p_cur: np.ndarray,
    u_cmd: np.ndarray,
    n_mpc: int,
    l_step: float,
    dist_cap: float | None = None,
) -> np.ndarray:
    """Builds the (3, n_mpc + 1) receding-horizon position reference for NMPCTracker."""
    p_ref = np.zeros((3, n_mpc + 1), dtype=np.float64)
    p_ref[:, 0] = p_cur
    for k in range(1, n_mpc + 1):
        step_len = k * l_step if dist_cap is None else min(dist_cap, k * l_step)
        p_ref[:, k] = p_cur + step_len * u_cmd
    return p_ref
