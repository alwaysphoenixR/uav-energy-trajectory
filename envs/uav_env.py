"""
Module: envs.uav_env
Gymnasium Environment wrapper for 3D UAV Trajectory Planning
integrating UAVDynamics and WirelessChannel.
"""
from dataclasses import dataclass, field
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from envs.uav_dynamics import UAVDynamics, UAVPhysicalParams
from envs.channel_model import WirelessChannel, ChannelParameters

@dataclass
class EnvRewardWeights:
    w_data: float = 1.5
    w_energy: float = 0.8
    w_dist: float = 0.5
    w_jam: float = 1.0
    w_crash: float = 50.0

@dataclass
class AirspaceConfig:
    x_bounds: tuple = (0.0, 1000.0)
    y_bounds: tuple = (0.0, 1000.0)
    z_bounds: tuple = (20.0, 200.0)
    
    start_pos: np.ndarray = field(default_factory=lambda: np.array([50.0, 50.0, 50.0]))
    dest_pos: np.ndarray = field(default_factory=lambda: np.array([900.0, 900.0, 100.0]))
    iot_pos: np.ndarray = field(default_factory=lambda: np.array([500.0, 500.0, 0.0]))
    jammer_pos: np.ndarray = field(default_factory=lambda: np.array([450.0, 550.0, 0.0]))
    
    # Cylindrical static obstacles: (x, y, radius, height)
    obstacles: list = field(default_factory=lambda: [
        (350.0, 350.0, 50.0, 180.0),
        (650.0, 650.0, 60.0, 190.0)
    ])
    
    dest_tolerance: float = 30.0        # meters
    dt: float = 0.5                     # time step per macro action (seconds)
    max_steps: int = 250                # episode truncation limit (125s at dt=0.5s)
    battery_capacity_j: float = 60000.0 # finite onboard battery capacity in Joules (60 kJ)
    iot_data_buffer_mbits: float = 200.0 # finite IoT sensor uplink buffer (Mbits)
    r_norm: float = 5.0e6               # 5 Mbps normalization for data rate
    p_norm: float = 1200.0              # Power normalization (W) keeping energy penalty balanced with navigation progress


class UAVTrajectoryEnv(gym.Env):
    """
    3D UAV Airspace Navigation Environment with Contested RF Spectrum.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, air_cfg: AirspaceConfig = None, reward_weights: EnvRewardWeights = None):
        super(UAVTrajectoryEnv, self).__init__()
        
        self.air_cfg = air_cfg if air_cfg is not None else AirspaceConfig()
        self.reward_weights = reward_weights if reward_weights is not None else EnvRewardWeights()
        
        self.uav_params = UAVPhysicalParams(
            v_max=20.0, a_max=5.0,
            z_min=self.air_cfg.z_bounds[0],
            z_max=self.air_cfg.z_bounds[1]
        )
        self.uav = UAVDynamics(params=self.uav_params, initial_pos=self.air_cfg.start_pos)
        self.dynamics = self.uav
        self.channel = WirelessChannel()
        self.battery_capacity_j = self.air_cfg.battery_capacity_j
        self.max_steps = self.air_cfg.max_steps
        self.dt = self.air_cfg.dt
        
        self.d_init = float(np.linalg.norm(self.air_cfg.dest_pos - self.air_cfg.start_pos))
        
        # Action space: 3D continuous heading displacement / tactical vector in [-1.0, 1.0]^3
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
        # Observation space (dim 13):
        # [(p - p_dest)/D_init (3), (p - p_iot)/D_init (3), (p - p_jam)/D_init (3), v/V_max (3), remaining_battery (1)]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32)
        
        self.reset()

    @property
    def total_energy_j(self) -> float:
        return float(self.uav.total_energy_joules)

    @property
    def remaining_battery(self) -> float:
        return max(0.0, 1.0 - self.total_energy_j / self.battery_capacity_j)

    def _get_obs(self) -> np.ndarray:
        rel_dest = (self.uav.pos - self.air_cfg.dest_pos) / self.d_init
        rel_iot = (self.uav.pos - self.air_cfg.iot_pos) / self.d_init
        rel_jam = (self.uav.pos - self.air_cfg.jammer_pos) / self.d_init
        norm_vel = self.uav.vel / self.uav_params.v_max
        rem_battery = np.array([self.remaining_battery], dtype=np.float32)
        
        obs = np.concatenate([rel_dest, rel_iot, rel_jam, norm_vel, rem_battery]).astype(np.float32)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.uav.reset(initial_pos=self.air_cfg.start_pos)
        self.current_step = 0
        self.total_bits_collected = 0.0
        self.prev_dist_dest = float(np.linalg.norm(self.uav.pos - self.air_cfg.dest_pos))
        self.trajectory_history = [np.copy(self.uav.pos)]
        return self._get_obs(), {}

    def _check_collision_or_oob(self, pos: np.ndarray) -> bool:
        # Check out of bounds
        if (pos[0] < self.air_cfg.x_bounds[0] or pos[0] > self.air_cfg.x_bounds[1] or
            pos[1] < self.air_cfg.y_bounds[0] or pos[1] > self.air_cfg.y_bounds[1] or
            pos[2] < self.air_cfg.z_bounds[0] or pos[2] > self.air_cfg.z_bounds[1]):
            return True
            
        # Check static obstacles
        for ox, oy, r, h in self.air_cfg.obstacles:
            if np.hypot(pos[0] - ox, pos[1] - oy) <= r and pos[2] <= h:
                return True
        return False

    def step(self, action: np.ndarray):
        """
        Executes one step in the environment.
        Action can be a 3D tactical heading displacement vector u_ppo or direct acceleration a_cmd.
        """
        dt = self.air_cfg.dt
        
        action = np.array(action, dtype=np.float64)
        # If action represents a unit heading/tactical displacement vector, scale to acceleration command:
        norm_act = np.linalg.norm(action)
        if norm_act > 1.0:
            action = action / norm_act
            
        # Target velocity based on tactical action:
        target_vel = action * self.uav_params.v_max
        commanded_acc = (target_vel - self.uav.vel) / dt
        
        return self.step_with_acc(commanded_acc)

    def step_with_acc(self, commanded_acc: np.ndarray):
        """
        Step environment directly using physical acceleration command (e.g. from NMPC controller).
        """
        self.current_step += 1
        dt = self.air_cfg.dt
        commanded_acc = np.array(commanded_acc, dtype=np.float64)

        # Record raw pre-clipping kinematic violations BEFORE UAVDynamics.step() clips acceleration/velocity
        raw_violation = (
            (np.linalg.norm(commanded_acc) > self.uav.params.a_max + 1e-3)
            or (np.linalg.norm(self.uav.vel + commanded_acc * dt) > self.uav.params.v_max + 1e-3)
        )

        pos, vel, step_energy = self.uav.step(commanded_acc, dt)
        self.trajectory_history.append(np.copy(pos))
        
        # Wireless channel observation (capped by finite IoT uplink buffer)
        rate_bps, sinr = self.channel.compute_data_rate(pos, self.air_cfg.iot_pos, [self.air_cfg.jammer_pos])
        max_buffer_bits = self.air_cfg.iot_data_buffer_mbits * 1.0e6
        remaining_buffer_bits = max(0.0, max_buffer_bits - self.total_bits_collected)
        bits_collected = min(rate_bps * dt, remaining_buffer_bits)
        effective_rate_bps = bits_collected / dt
        self.total_bits_collected += bits_collected
        
        # Jammer exposure indicator (in main beam of directional jammer)
        rel_jam = pos - self.air_cfg.jammer_pos
        dist_jam = max(1.0, float(np.linalg.norm(rel_jam)))
        cos_theta = rel_jam[2] / dist_jam
        angle_deg = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
        in_jam_beam = 1.0 if angle_deg <= (self.channel.params.jam_beamwidth_deg / 2.0) else 0.0
        
        # Check collision, out of bounds, and battery depletion
        is_crash = self._check_collision_or_oob(pos)
        rem_battery = self.remaining_battery
        battery_depleted = rem_battery <= 0.0
        
        # Compute Reward:
        # r_t = w_data * (R_t / R_norm) - w_energy * (P_t / P_norm) + w_dist * progress_shaping
        #       - w_jam * in_jam_beam - w_crash * (is_crash or battery_depleted)
        p_instantaneous = step_energy / dt
        dist_dest = float(np.linalg.norm(pos - self.air_cfg.dest_pos))
        progress_norm = (self.prev_dist_dest - dist_dest) / max(1e-6, self.uav_params.v_max * dt)
        self.prev_dist_dest = dist_dest
        dist_shaping = (4.0 * progress_norm) - 0.2 * (dist_dest / self.d_init)
        
        reward = (
            self.reward_weights.w_data * (effective_rate_bps / self.air_cfg.r_norm)
            - self.reward_weights.w_energy * (p_instantaneous / self.air_cfg.p_norm)
            + self.reward_weights.w_dist * dist_shaping
            - self.reward_weights.w_jam * in_jam_beam
        )
        
        if is_crash or battery_depleted:
            reward -= self.reward_weights.w_crash
            
        # Termination and truncation checks
        terminated = False
        if is_crash or battery_depleted:
            terminated = True
        elif dist_dest <= self.air_cfg.dest_tolerance:
            reward += 100.0  # Mission success bonus
            terminated = True
            
        truncated = self.current_step >= self.max_steps
            
        info = {
            'pos': pos,
            'vel': vel,
            'rate_bps': rate_bps,
            'sinr': sinr,
            'step_energy_joules': step_energy,
            'total_energy_kj': self.uav.total_energy_joules / 1000.0,
            'remaining_battery': rem_battery,
            'battery_depleted': battery_depleted,
            'total_data_mbits': self.total_bits_collected / 1.0e6,
            'dist_to_dest': dist_dest,
            'is_crash': is_crash,
            'in_jam_beam': in_jam_beam,
            'kinematic_violation': bool(raw_violation)
        }
        
        return self._get_obs(), reward, terminated, truncated, info
