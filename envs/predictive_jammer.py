"""
Module: envs.predictive_jammer
Implements PredictiveJammerFleet matching Wang et al. (2026) Section III-B, Eq. (3)-(9):
moving ground jammers that buffer noisy UAV observations and steer directional beams
using 2nd-order least-squares polynomial trajectory prediction.
"""
from collections import deque
import numpy as np
from configs.sim_config import SimConfig


_NOMINAL_POSITIONS = np.array(
    [
        [280.0, 320.0, 0.0],
        [420.0, 420.0, 0.0],
        [520.0, 540.0, 0.0],
        [620.0, 660.0, 0.0],
        [190.0, 230.0, 0.0],
        [700.0, 780.0, 0.0],
        [360.0, 260.0, 0.0],
        [560.0, 720.0, 0.0],
    ],
    dtype=np.float64,
)

_NOMINAL_VELOCITIES = np.array(
    [
        [0.8, 0.4, 0.0],
        [-0.6, 0.7, 0.0],
        [0.5, -0.6, 0.0],
        [-0.7, -0.5, 0.0],
        [0.6, 0.5, 0.0],
        [-0.5, -0.7, 0.0],
        [-0.4, 0.8, 0.0],
        [0.7, -0.4, 0.0],
    ],
    dtype=np.float64,
)


class PredictiveJammerFleet:
    """
    Manages M moving ground predictive jammers with directional beams steered via
    rolling least-squares polynomial regression over noisy UAV observations.
    """

    def __init__(
        self,
        cfg: SimConfig | None = None,
        num_jammers: int | None = None,
        seed: int | None = None,
    ):
        self.cfg = cfg if cfg is not None else SimConfig()
        self.num_jammers = int(num_jammers if num_jammers is not None else self.cfg.num_jammers)
        self.rng = np.random.default_rng(seed)

        self.positions = np.zeros((self.num_jammers, 3), dtype=np.float64)
        self.velocities = np.zeros((self.num_jammers, 3), dtype=np.float64)
        self.beams = np.zeros((self.num_jammers, 3), dtype=np.float64)
        self.obs_buffers: list[deque[np.ndarray]] = []

        self.last_predicted_positions = np.zeros((self.num_jammers, 3), dtype=np.float64)
        self.valid_step_errors: list[float] = []
        self.all_step_errors: list[float] = []
        self.step_count: int = 0

        # Precompute exact OLS regression extrapolation weights for buffer lengths 2..l_obs
        # (bit-for-bit identical to np.polyfit evaluated at t_eval = delta_n * dt, without per-step SVD)
        self._ols_weights: dict[int, np.ndarray] = {}
        dt = self.cfg.dt
        t_eval = self.cfg.delta_n * dt
        for n_obs in range(2, self.cfg.l_obs + 1):
            deg = min(self.cfg.k_fit, n_obs - 1)
            t_rel = np.arange(-(n_obs - 1), 1, dtype=np.float64) * dt
            vander = np.vander(t_rel, N=deg + 1)
            v_eval = np.array([t_eval ** (deg - p_idx) for p_idx in range(deg + 1)], dtype=np.float64)
            self._ols_weights[n_obs] = v_eval @ np.linalg.pinv(vander)

        self.reset(uav_pos=self.cfg.p_start_arr, randomize=False, seed=seed)

    def _build_nominal_fleet(self) -> tuple[np.ndarray, np.ndarray]:
        m = self.num_jammers
        if m <= len(_NOMINAL_POSITIONS):
            return _NOMINAL_POSITIONS[:m].copy(), _NOMINAL_VELOCITIES[:m].copy()

        # Interpolate additional corridor jammers if M > 8
        pos_list = list(_NOMINAL_POSITIONS)
        vel_list = list(_NOMINAL_VELOCITIES)
        for idx in range(len(_NOMINAL_POSITIONS), m):
            alpha = (idx - 7) / max(1, m - 7)
            xy = np.array([220.0 + 480.0 * alpha, 260.0 + 520.0 * alpha, 0.0], dtype=np.float64)
            v = np.array([0.5 * ((-1) ** idx), 0.6 * ((-1) ** (idx + 1)), 0.0], dtype=np.float64)
            pos_list.append(xy)
            vel_list.append(v)
        return np.array(pos_list, dtype=np.float64), np.array(vel_list, dtype=np.float64)

    def reset(
        self,
        uav_pos: np.ndarray | None = None,
        randomize: bool = False,
        seed: int | None = None,
        rand_scale: float = 1.0,
    ) -> np.ndarray:
        """
        Resets jammer positions, velocities, observation buffers, and prediction metrics.
        When randomize=True, generates perturbed jammer layouts (RMS offset 48-135 m,
        speeds 0.7-1.5 m/s) and a randomized IoT position scaled by rand_scale in [0, 1].
        Returns p_iot for the episode.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        base_pos, base_vel = self._build_nominal_fleet()
        s = float(np.clip(rand_scale, 0.0, 1.0))
        if randomize and s > 0.0:
            iot_x = float(self.rng.uniform(259.5, 378.6))
            iot_y = float(self.rng.uniform(332.5, 475.4))
            p_iot_rand = np.array([iot_x, iot_y, 0.0], dtype=np.float64)
            p_iot = (1.0 - s) * self.cfg.p_iot_arr + s * p_iot_rand

            radii = self.rng.uniform(48.0, 135.0, size=self.num_jammers) * s
            angles = self.rng.uniform(0.0, 2.0 * np.pi, size=self.num_jammers)
            offsets = np.column_stack(
                [radii * np.cos(angles), radii * np.sin(angles), np.zeros(self.num_jammers)]
            )
            self.positions = base_pos + offsets
            self.positions[:, 0] = np.clip(self.positions[:, 0], 20.0, self.cfg.space_bounds[0] - 20.0)
            self.positions[:, 1] = np.clip(self.positions[:, 1], 20.0, self.cfg.space_bounds[1] - 20.0)
            self.positions[:, 2] = 0.0

            speeds = self.rng.uniform(0.7, 1.5, size=self.num_jammers)
            headings = self.rng.uniform(0.0, 2.0 * np.pi, size=self.num_jammers)
            v_rand = np.column_stack(
                [speeds * np.cos(headings), speeds * np.sin(headings), np.zeros(self.num_jammers)]
            )
            self.velocities = (1.0 - s) * base_vel + s * v_rand
        else:
            p_iot = self.cfg.p_iot_arr
            self.positions = base_pos
            self.velocities = base_vel

        p_uav_init = self.cfg.p_start_arr if uav_pos is None else np.array(uav_pos, dtype=np.float64)
        self.obs_buffers = [deque(maxlen=self.cfg.l_obs) for _ in range(self.num_jammers)]
        self.valid_step_errors = []
        self.all_step_errors = []
        self.step_count = 0

        for m in range(self.num_jammers):
            noisy_init = p_uav_init + self.rng.normal(0.0, self.cfg.sigma_obs, size=3)
            self.obs_buffers[m].append(noisy_init)
            self.last_predicted_positions[m] = noisy_init
            self.beams[m] = self._unit_beam(self.positions[m], noisy_init)

        return p_iot

    @staticmethod
    def _unit_beam(p_jam: np.ndarray, p_target: np.ndarray) -> np.ndarray:
        vec = p_target - p_jam
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return vec / norm

    def _fit_and_predict(self, buf: deque[np.ndarray]) -> np.ndarray:
        """
        Fits degree k_fit polynomial (falling back to degree 1/0 on the initial 3 steps)
        over relative sample offsets [-(L-1)*dt, ..., 0] and evaluates at +delta_n*dt.
        """
        n_obs = len(buf)
        if n_obs == 1:
            return np.copy(buf[-1])

        y_mat = np.asarray(buf, dtype=np.float64)  # shape (n_obs, 3)
        weights = self._ols_weights.get(n_obs)
        if weights is not None:
            return weights @ y_mat

        dt = self.cfg.dt
        deg = min(self.cfg.k_fit, n_obs - 1)
        t_rel = np.arange(-(n_obs - 1), 1, dtype=np.float64) * dt
        coeffs = np.polyfit(t_rel, y_mat, deg)
        t_eval = self.cfg.delta_n * dt
        p_hat = np.zeros(3, dtype=np.float64)
        for p_idx in range(deg + 1):
            p_hat += coeffs[p_idx] * (t_eval ** (deg - p_idx))
        return p_hat

    def step_and_predict(self, p_uav_current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Appends noisy observation of current UAV position, updates jammer ground positions
        p_j(n+1) = p_j(n) + v_j*dt, predicts p_hat(n+1) via polynomial regression, and
        steers beam unit vectors d_j(n+1) toward p_hat(n+1).
        """
        self.step_count += 1
        dt = self.cfg.dt
        p_uav_current = np.asarray(p_uav_current, dtype=np.float64)

        # Advance moving ground jammers inside airspace XY limits
        self.positions = self.positions + self.velocities * dt
        for axis, bound in ((0, self.cfg.space_bounds[0]), (1, self.cfg.space_bounds[1])):
            low_mask = self.positions[:, axis] < 0.0
            high_mask = self.positions[:, axis] > bound
            if np.any(low_mask):
                self.positions[low_mask, axis] = -self.positions[low_mask, axis]
                self.velocities[low_mask, axis] *= -1.0
            if np.any(high_mask):
                self.positions[high_mask, axis] = 2.0 * bound - self.positions[high_mask, axis]
                self.velocities[high_mask, axis] *= -1.0
        self.positions[:, 2] = 0.0

        for m in range(self.num_jammers):
            noisy_pos = p_uav_current + self.rng.normal(0.0, self.cfg.sigma_obs, size=3)
            self.obs_buffers[m].append(noisy_pos)
            p_hat = self._fit_and_predict(self.obs_buffers[m])
            self.last_predicted_positions[m] = p_hat
            self.beams[m] = self._unit_beam(self.positions[m], p_hat)

        return np.copy(self.positions), np.copy(self.beams)

    def record_actual_position(self, p_uav_next: np.ndarray) -> float:
        """
        Records step prediction error ||p_hat(n+1) - p_uav(n+1)|| across jammers (Eq. 8).
        Steps where quadratic regression is active (buffer size >= k_fit + 1) populate
        mean_e_poly; earlier warmup steps are kept only in all_step_errors fallback.
        """
        p_uav_next = np.asarray(p_uav_next, dtype=np.float64)
        errs = np.linalg.norm(self.last_predicted_positions - p_uav_next[None, :], axis=1)
        step_err = float(np.mean(errs))
        self.all_step_errors.append(step_err)

        if len(self.obs_buffers[0]) >= (self.cfg.k_fit + 1):
            self.valid_step_errors.extend(errs.tolist())

        return step_err

    @property
    def mean_e_poly(self) -> float:
        """Mission-averaged Euclidean polynomial prediction error E_poly (Eq. 8)."""
        if self.valid_step_errors:
            return float(np.mean(self.valid_step_errors))
        if self.all_step_errors:
            return float(np.mean(self.all_step_errors))
        return 0.0
