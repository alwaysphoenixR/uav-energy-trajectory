"""
Module: envs.uav_env
Upgraded Gymnasium Environment matching Wang et al. (IEEE IoT J., 2026) Eq. (25), (27),
(30), (31) with predictive directional jammers, rotary-wing propulsion energy tracking,
pre-clipping constraint violation flags, and per-step telemetry logging.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from configs.sim_config import SimConfig
from envs.uav_dynamics import UAVDynamics, UAVPhysicalParams
from envs.predictive_jammer import PredictiveJammerFleet
from envs.channel_model import WirelessChannel, ChannelParameters
from controllers.geometric_prior import u_nom


class UAVTrajectoryEnv(gym.Env):
    """
    3D UAV Trajectory Planning Environment under Moving Directional Predictive Jammers.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        cfg: SimConfig | None = None,
        include_battery_obs: bool = False,
        enforce_battery_limit: bool = False,
        include_prior_obs: bool = False,
        randomize_scenario: bool = False,
        seed: int | None = None,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else SimConfig()
        self.include_battery_obs = bool(include_battery_obs)
        self.enforce_battery_limit = bool(enforce_battery_limit)
        self.include_prior_obs = bool(include_prior_obs)
        self.randomize_scenario = bool(randomize_scenario)

        self.uav_params = UAVPhysicalParams.from_sim_config(self.cfg)
        self.uav = UAVDynamics(
            params=self.uav_params,
            initial_pos=self.cfg.p_start_arr,
            initial_vel=self.cfg.v_init_arr,
        )
        self.dynamics = self.uav
        self.channel = WirelessChannel(ChannelParameters.from_sim_config(self.cfg))
        self.jammer_fleet = PredictiveJammerFleet(
            cfg=self.cfg,
            num_jammers=self.cfg.num_jammers,
            seed=seed,
        )

        self.d_mis = self.cfg.d_mis
        self.max_steps = self.cfg.max_steps
        self.dt = self.cfg.dt

        # Action space: normalized 3D acceleration vector (Direct DRL) or tactical heading
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Base observation: [v/V_max (3), (p - p_iot)/D_mis (3), (p - p_dest)/D_mis (3),
        #                    {(p - p_j^m)/D_mis (3), d_j^m (3)}_{m=1}^M] => 9 + 6*M dims
        # Optional battery (+1), optional residual prior + Markovian data/proximity (+6)
        base_dim = 9 + 6 * self.cfg.num_jammers
        obs_dim = (
            base_dim
            + (1 if self.include_battery_obs else 0)
            + (6 if self.include_prior_obs else 0)
        )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.p_iot = self.cfg.p_iot_arr
        self.current_step: int = 0
        self.total_data_mbit: float = 0.0
        self.prev_dist_dest: float = self.d_mis
        self.violation_count: int = 0
        self.telemetry: list[dict] = []
        self.trajectory_history: list[np.ndarray] = []

        self.reset(seed=seed)

    @property
    def total_energy_j(self) -> float:
        return self.uav.total_energy_j

    @property
    def remaining_battery(self) -> float:
        return self.uav.remaining_battery_ratio

    def _get_obs(self) -> np.ndarray:
        v_norm = self.uav.vel / self.cfg.v_max
        rel_iot = (self.uav.pos - self.p_iot) / self.d_mis
        rel_dest = (self.uav.pos - self.cfg.p_dest_arr) / self.d_mis

        jam_indices = range(self.cfg.num_jammers)
        if self.include_prior_obs:
            jam_dists = [
                float(np.linalg.norm(self.uav.pos - self.jammer_fleet.positions[m]))
                for m in jam_indices
            ]
            jam_indices = list(np.argsort(jam_dists))

        jam_parts = []
        for m in jam_indices:
            rel_jm = (self.uav.pos - self.jammer_fleet.positions[m]) / self.d_mis
            beam_m = self.jammer_fleet.beams[m]
            jam_parts.append(rel_jm)
            jam_parts.append(beam_m)

        obs_parts = [v_norm, rel_iot, rel_dest, *jam_parts]
        if self.include_battery_obs:
            obs_parts.append(np.array([self.uav.remaining_battery_ratio], dtype=np.float64))
        if self.include_prior_obs:
            quota_ratio = min(self.total_data_mbit / max(1e-6, self.cfg.r_required_mbit), 1.0)
            unclipped_data = min(self.total_data_mbit / 50.0, 2.0)
            dist_iot = float(np.linalg.norm(self.uav.pos - self.p_iot))
            iot_prox = float(np.exp(-dist_iot / 150.0))
            obs_parts.append(u_nom(self))
            obs_parts.append(np.array([quota_ratio, unclipped_data, iot_prox], dtype=np.float64))

        return np.concatenate(obs_parts).astype(np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.uav.reset(
            initial_pos=self.cfg.p_start_arr,
            initial_vel=self.cfg.v_init_arr,
        )
        randomize = (
            bool(options.get("randomize_scenario", self.randomize_scenario))
            if options is not None
            else self.randomize_scenario
        )
        rand_scale = (
            float(options.get("rand_scale", 1.0))
            if options is not None
            else 1.0
        )
        self.p_iot = self.jammer_fleet.reset(
            uav_pos=self.uav.pos,
            randomize=randomize,
            seed=seed,
            rand_scale=rand_scale,
        )

        self.current_step = 0
        self.total_data_mbit = 0.0
        self.prev_dist_dest = float(np.linalg.norm(self.uav.pos - self.cfg.p_dest_arr))
        self.violation_count = 0
        self.telemetry = []
        self.trajectory_history = [np.copy(self.uav.pos)]
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        """
        PPO-Direct step: maps action in [-1, 1]^3 directly to physical acceleration
        a_cmd = a_max * action, then delegates to step_with_acc(a_cmd).
        """
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        a_cmd = self.cfg.a_max * act
        return self.step_with_acc(a_cmd)

    def step_with_acc(self, commanded_acc: np.ndarray):
        """
        Executes one discrete-time environment slot using acceleration command a_cmd
        (used both directly and by the low-level NMPC tracker).
        """
        self.current_step += 1
        dt = self.cfg.dt
        a_cmd = np.asarray(commanded_acc, dtype=np.float64)

        # 1. Predictive jammer fleet observes current noisy UAV pos and aims next beams
        p_jams, d_beams = self.jammer_fleet.step_and_predict(self.uav.pos)

        # 2. Step UAV physics (records raw pre-clipping violation flags before optional clip)
        pos, vel, step_energy_j = self.uav.step(
            commanded_acc=a_cmd,
            dt=dt,
            clip_constraints=True,
            space_bounds=self.cfg.space_bounds,
        )
        # Keep horizontal coordinates bounded inside airspace volume if clipping triggered
        pos[0] = float(np.clip(pos[0], 0.0, self.cfg.space_bounds[0]))
        pos[1] = float(np.clip(pos[1], 0.0, self.cfg.space_bounds[1]))
        self.uav.pos = pos
        self.trajectory_history.append(np.copy(pos))

        # 3. Record actual position for mission-averaged polynomial prediction error E_poly
        e_poly_step = self.jammer_fleet.record_actual_position(pos)

        # 4. Evaluate wireless link & directional jammer interference
        data_mbit, sinr_db, beam_gains = self.channel.compute_slot_throughput(
            p_uav=pos,
            p_iot=self.p_iot,
            jammer_positions=p_jams,
            jammer_beams=d_beams,
            dt=dt,
        )
        prev_data = self.total_data_mbit
        self.total_data_mbit += data_mbit
        eff_data_mbit = max(0.0, min(self.cfg.r_required_mbit, prev_data + data_mbit) - prev_data)

        # 5. Compute reward components matching Wang et al. Eq. (25), (27), (30), (31)
        dist_dest = float(np.linalg.norm(pos - self.cfg.p_dest_arr))
        progress = self.prev_dist_dest - dist_dest
        self.prev_dist_dest = dist_dest
        max_step_dist = max(1e-6, self.cfg.v_max * dt)

        j_data_bar = eff_data_mbit / self.cfg.r_slot_max_mbit
        progress_norm = progress / max_step_dist
        j_nav_bar = (dist_dest / self.d_mis) - 2.0 * progress_norm

        evasion_terms = []
        evasion_gate = 1.0 if (progress_norm > 0.05 or prev_data < self.cfg.r_required_mbit) else 0.0
        for m in range(self.cfg.num_jammers):
            rel_m = pos - p_jams[m]
            proj = float(np.dot(rel_m, d_beams[m]))
            d_perp = float(np.linalg.norm(rel_m - proj * d_beams[m]))
            g_m = float(beam_gains[m])

            if g_m > self.cfg.g_safe:
                term_m = -(g_m - self.cfg.g_safe) / max(1e-6, 1.0 - self.cfg.g_safe)
            else:
                term_m = (
                    evasion_gate
                    * ((self.cfg.g_safe - g_m) / max(1e-6, self.cfg.g_safe))
                    * min(1.0, d_perp / self.cfg.r_beam_ref)
                )
            evasion_terms.append(term_m)
        j_unpred_bar = float(np.mean(evasion_terms)) if evasion_terms else 0.0

        c_viol = 1.0 if self.uav.last_raw_violation else 0.0
        if self.uav.last_raw_violation:
            self.violation_count += 1

        power_w = step_energy_j / dt
        step_energy_kj = max(step_energy_j / 1000.0, 1e-6)
        r_energy = self.cfg.w_e * (power_w / self.cfg.p_hover)

        # Energy-efficiency shaping with smooth quota taper to prevent infinite IoT hovering
        r_ee = 0.0
        if self.cfg.w_ee > 0.0:
            cap_low = 0.55 * self.cfg.ee_data_cap_mbit
            cap_high = max(cap_low + 1.0, self.cfg.ee_data_cap_mbit)
            quota_taper = float(np.clip((cap_high - prev_data) / (cap_high - cap_low), 0.0, 1.0))
            ee_inst = data_mbit / step_energy_kj
            r_ee = self.cfg.w_ee * quota_taper * (ee_inst / max(1e-6, self.cfg.ee_norm))

        reward = float(
            self.cfg.w_d * j_data_bar
            + r_ee
            + self.cfg.w_u * j_unpred_bar
            - self.cfg.w_n * j_nav_bar
            - self.cfg.w_c * c_viol
            - r_energy
        )

        # 6. Termination and truncation
        reached_dest = (dist_dest <= self.cfg.dest_tol) and (
            self.total_data_mbit >= self.cfg.r_required_mbit
        )
        battery_depleted = self.enforce_battery_limit and (self.uav.remaining_battery_ratio <= 0.0)

        terminated = False
        if reached_dest:
            reward += 15.0
            terminated = True
        elif battery_depleted:
            reward -= 25.0
            terminated = True

        truncated = bool(self.current_step >= self.max_steps)

        # 7. Per-step telemetry record
        step_log = {
            "step": self.current_step,
            "position": np.copy(pos),
            "velocity": np.copy(vel),
            "acceleration": np.copy(self.uav.acc),
            "power_w": float(power_w),
            "energy_j": float(step_energy_j),
            "data_mbit": float(data_mbit),
            "sinr_db": float(sinr_db),
            "e_poly_step": float(e_poly_step),
            "violation": bool(self.uav.last_raw_violation),
        }
        self.telemetry.append(step_log)

        info = {
            "step": self.current_step,
            "pos": np.copy(pos),
            "vel": np.copy(vel),
            "acc": np.copy(self.uav.acc),
            "power_w": float(power_w),
            "step_energy_j": float(step_energy_j),
            "total_energy_j": float(self.uav.total_energy_j),
            "total_energy_kj": float(self.uav.total_energy_j / 1000.0),
            "remaining_battery_ratio": float(self.uav.remaining_battery_ratio),
            "battery_depleted": bool(battery_depleted),
            "data_mbit": float(data_mbit),
            "total_data_mbit": float(self.total_data_mbit),
            "sinr_db": float(sinr_db),
            "beam_gains": np.copy(beam_gains),
            "e_poly_step": float(e_poly_step),
            "e_poly_mean": float(self.jammer_fleet.mean_e_poly),
            "dist_to_dest": float(dist_dest),
            "reached_dest": bool(reached_dest),
            "kinematic_violation": bool(self.uav.last_raw_violation),
            "violation_flags": dict(self.uav.last_violation_flags),
            "violation_count": int(self.violation_count),
            "flight_distance_m": float(self.uav.flight_distance_m),
        }

        return self._get_obs(), reward, terminated, truncated, info
