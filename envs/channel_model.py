"""
Module: envs.channel_model
Implements WirelessChannel matching Wang et al. (2026) Section III-C Eq. (10)-(18):
power-law A2G channel gain, logistic directional jammer beam pattern, SINR, and
Shannon slot throughput. Also preserves helper methods for legacy swarm tests.
"""
from dataclasses import dataclass
import numpy as np
from configs.sim_config import SimConfig


@dataclass
class ChannelParameters:
    p_iot_w: float = 1.0
    p_jam_w: float = 3.0
    rho_0: float = 5.0e-4
    eta: float = 2.1
    noise_w: float = 1.0e-10
    bandwidth_hz: float = 2.0e6
    theta_th_deg: float = 25.0
    kappa_gain: float = 20.0

    @classmethod
    def from_sim_config(cls, cfg: SimConfig) -> "ChannelParameters":
        return cls(
            p_iot_w=cfg.p_iot_w,
            p_jam_w=cfg.p_jam_w,
            rho_0=cfg.rho_0,
            eta=cfg.eta,
            noise_w=cfg.noise_w,
            bandwidth_hz=cfg.bandwidth_hz,
            theta_th_deg=cfg.theta_th_deg,
            kappa_gain=cfg.kappa_gain,
        )

    @property
    def bandwidth(self) -> float:
        return self.bandwidth_hz


class WirelessChannel:
    """
    A2G communication channel with directional logistic beam interference.
    """

    def __init__(self, params: ChannelParameters | None = None):
        self.params = params if params is not None else ChannelParameters()
        self.cos_theta_th = float(np.cos(np.radians(self.params.theta_th_deg)))

    @property
    def p_iot(self) -> float:
        return self.params.p_iot_w

    @property
    def p_jam(self) -> float:
        return self.params.p_jam_w

    @property
    def noise_power(self) -> float:
        return self.params.noise_w

    def compute_path_gain(self, p_uav: np.ndarray, p_ground: np.ndarray) -> float:
        """Wang et al. Eq. (10): g(d) = rho_0 * d^{-eta}."""
        d = max(1e-3, float(np.linalg.norm(np.asarray(p_uav, dtype=np.float64) - np.asarray(p_ground, dtype=np.float64))))
        return float(self.params.rho_0 * (d ** (-self.params.eta)))

    def compute_beam_gain(
        self,
        p_uav: np.ndarray,
        p_jam: np.ndarray,
        d_beam: np.ndarray,
    ) -> float:
        """
        Logistic directional beam gain (Wang et al. Eq. 12-14):
            G_jam(theta_off) = 1 / (1 + exp(-kappa * (cos(theta_off) - cos(theta_th))))
        """
        rel = np.asarray(p_uav, dtype=np.float64) - np.asarray(p_jam, dtype=np.float64)
        dist = float(np.linalg.norm(rel))
        if dist < 1e-6:
            cos_off = 1.0
        else:
            beam_u = np.asarray(d_beam, dtype=np.float64)
            beam_norm = float(np.linalg.norm(beam_u))
            beam_u = beam_u / beam_norm if beam_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
            cos_off = float(np.clip(np.dot(rel / dist, beam_u), -1.0, 1.0))

        exponent = -self.params.kappa_gain * (cos_off - self.cos_theta_th)
        exponent = float(np.clip(exponent, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(exponent)))

    def compute_slot_throughput(
        self,
        p_uav: np.ndarray,
        p_iot: np.ndarray,
        jammer_positions: np.ndarray | list[np.ndarray],
        jammer_beams: np.ndarray | list[np.ndarray] | None = None,
        dt: float = 0.2,
    ) -> tuple[float, float, np.ndarray]:
        """
        Computes Wang et al. Eq. (10)-(18) slot data, SINR (dB), and per-jammer beam gains.
        Returns: (data_mbit, sinr_db, beam_gains_array)
        """
        p_uav = np.asarray(p_uav, dtype=np.float64)
        p_iot = np.asarray(p_iot, dtype=np.float64)

        g_sig = self.compute_path_gain(p_uav, p_iot)
        p_rx_sig = self.params.p_iot_w * g_sig

        jam_pos_arr = np.asarray(jammer_positions, dtype=np.float64)
        if jam_pos_arr.ndim == 1 and jam_pos_arr.size == 3:
            jam_pos_arr = jam_pos_arr[None, :]

        m_count = len(jam_pos_arr)
        beam_gains = np.zeros(m_count, dtype=np.float64)
        interference_total = 0.0

        for m in range(m_count):
            p_j = jam_pos_arr[m]
            d_beam = (
                np.asarray(jammer_beams[m], dtype=np.float64)
                if jammer_beams is not None
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            g_beam = self.compute_beam_gain(p_uav, p_j, d_beam)
            beam_gains[m] = g_beam
            g_jam_path = self.compute_path_gain(p_uav, p_j)
            interference_total += self.params.p_jam_w * g_jam_path * g_beam

        sinr_linear = p_rx_sig / (self.params.noise_w + interference_total)
        sinr_db = float(10.0 * np.log10(max(1e-12, sinr_linear)))
        rate_bps = self.params.bandwidth_hz * float(np.log2(1.0 + sinr_linear))
        data_mbit = float((rate_bps * dt) / 1.0e6)

        return data_mbit, sinr_db, beam_gains

    # Legacy compatibility helpers used by envs/multi_uav_env.py and envs/test_env_core.py
    def compute_channel_gain(self, p_uav: np.ndarray, p_ground: np.ndarray) -> float:
        return self.compute_path_gain(p_uav, p_ground)

    def compute_jammer_gain(self, p_uav: np.ndarray, p_jam: np.ndarray) -> float:
        g_beam = self.compute_beam_gain(p_uav, p_jam, np.array([0.0, 0.0, 1.0]))
        return self.compute_path_gain(p_uav, p_jam) * g_beam

    def compute_sinr(self, p_uav: np.ndarray, p_iot: np.ndarray, p_jammers: list[np.ndarray]) -> float:
        _, sinr_db, _ = self.compute_slot_throughput(p_uav, p_iot, p_jammers, jammer_beams=None, dt=1.0)
        return float(10.0 ** (sinr_db / 10.0))

    def compute_data_rate(self, p_uav: np.ndarray, p_iot: np.ndarray, p_jammers: list[np.ndarray]) -> tuple[float, float]:
        data_mbit, sinr_db, _ = self.compute_slot_throughput(p_uav, p_iot, p_jammers, jammer_beams=None, dt=1.0)
        return float(data_mbit * 1.0e6), float(10.0 ** (sinr_db / 10.0))
