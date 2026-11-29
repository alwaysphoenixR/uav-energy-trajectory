"""
Module: agents.qier_buffer
Quantum-Inspired Experience Replay / Advantage Buffer (QiER) for PPO rollouts.
Integrates Generalized Advantage Estimation (GAE) with Grover-rotation-based
quantum amplitude amplification to prioritize high-advantage transitions without
starving exploration.
"""
import numpy as np
import torch

class QuantumInspiredBuffer:
    """
    On-policy rollout buffer with Quantum-Inspired sampling weights.
    P(i) = sin^2((2*k + 1) * theta_i) / sum(sin^2(...))
    where theta_i = (p_i / max(p)) * (pi / 2)
    and p_i = |A_i| + epsilon.
    """
    def __init__(self, capacity: int, state_dim: int = 13, action_dim: int = 3, gamma: float = 0.99, gae_lambda: float = 0.95):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.log_probs = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        
        self.advantages = np.zeros(capacity, dtype=np.float32)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.sampling_probs = np.zeros(capacity, dtype=np.float32)
        
        self.ptr = 0
        self.path_start_idx = 0

    def store(self, state: np.ndarray, action: np.ndarray, reward: float, value: float, log_prob: float, done: bool):
        """Stores a single step transition."""
        assert self.ptr < self.capacity, "Buffer overflow!"
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.ptr += 1

    def finish_path(self, last_val: float = 0.0):
        """
        Computes GAE-lambda advantages and rewards-to-go over the trajectory.
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rewards[path_slice], last_val)
        vals = np.append(self.values[path_slice], last_val)
        dns = np.append(self.dones[path_slice], 0.0)
        
        # GAE-Lambda formulation:
        # delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
        # A_t = sum_{l=0}^{T-t} (gamma * lambda)^l * delta_{t+l}
        deltas = rews[:-1] + self.gamma * vals[1:] * (1.0 - dns[:-1]) - vals[:-1]
        
        gae = 0.0
        advs = np.zeros_like(deltas)
        for t in reversed(range(len(deltas))):
            gae = deltas[t] + self.gamma * self.gae_lambda * (1.0 - dns[t]) * gae
            advs[t] = gae
            
        self.advantages[path_slice] = advs
        self.returns[path_slice] = advs + vals[:-1]
        self.path_start_idx = self.ptr

    def compute_quantum_probabilities(self, k_grover: int = 1, epsilon: float = 1e-4, alpha: float = 0.4, use_quantum: bool = True):
        """
        Computes Grover-inspired probability distribution over stored transitions.
        """
        adv_slice = self.advantages[:self.ptr]
        if not use_quantum or self.ptr == 0:
            # Uniform distribution fallback
            self.sampling_probs[:self.ptr] = 1.0 / max(1, self.ptr)
            return

        # Sub-linear priority compression (alpha=0.4) prevents single outlier crash
        # transitions from starving normal trajectory transitions while keeping
        # sampling strictly monotonic with advantage magnitude.
        priorities = (np.abs(adv_slice) + epsilon) ** alpha
        max_p = np.max(priorities)
        if max_p < 1e-8:
            self.sampling_probs[:self.ptr] = 1.0 / self.ptr
            return
            
        # Map priorities to quantum state rotation angle theta in [0, pi/6] (for k_grover=1)
        # so that (2 * k_grover + 1) * theta = 3 * theta stays strictly within [0, pi/2],
        # ensuring sin^2((2*k + 1)*theta) is monotonically non-decreasing with advantage priority.
        theta = (priorities / max_p) * (np.pi / (2.0 * (2 * k_grover + 1)))
        
        # Grover rotation amplitude amplification with k iterations
        grover_factor = (2 * k_grover + 1) * theta
        amplitudes_sq = np.sin(grover_factor) ** 2
        
        # Normalize to valid probability distribution and blend with uniform exploration floor
        # so high-advantage transitions are prioritized monotonically without starving exploration
        total_amp = np.sum(amplitudes_sq)
        if total_amp < 1e-8 or np.isnan(total_amp):
            self.sampling_probs[:self.ptr] = 1.0 / self.ptr
        else:
            q_probs = amplitudes_sq / total_amp
            uniform_probs = 1.0 / self.ptr
            self.sampling_probs[:self.ptr] = 0.35 * q_probs + 0.65 * uniform_probs

    def get_batches(self, batch_size: int = 64, use_quantum: bool = True, beta: float = 0.25):
        """
        Generates mini-batches sampled with QiER probabilities or uniform permutation,
        along with Importance Sampling (IS) weights over active buffer slice [:self.ptr].
        """
        n = self.ptr
        assert n > 0, "Buffer is empty!"
        self.compute_quantum_probabilities(use_quantum=use_quantum)

        adv_slice = self.advantages[:n]
        adv_mean = np.mean(adv_slice)
        adv_std = np.std(adv_slice) + 1e-8
        norm_advantages = (adv_slice - adv_mean) / adv_std

        indices = np.arange(n)

        if use_quantum:
            probs = self.sampling_probs[:n].astype(np.float64)
            probs = np.maximum(probs, 1e-8)
            probs /= probs.sum()
            sampled_indices = np.random.choice(indices, size=n, replace=False, p=probs)
            is_weights = np.ones(n, dtype=np.float32)
        else:
            sampled_indices = np.random.permutation(indices)
            is_weights = np.ones(n, dtype=np.float32)

        for start in range(0, n, batch_size):
            batch_idx = sampled_indices[start:start + batch_size]
            yield {
                'states': torch.as_tensor(self.states[batch_idx], dtype=torch.float32),
                'actions': torch.as_tensor(self.actions[batch_idx], dtype=torch.float32),
                'returns': torch.as_tensor(self.returns[:n][batch_idx], dtype=torch.float32),
                'advantages': torch.as_tensor(norm_advantages[batch_idx], dtype=torch.float32),
                'log_probs': torch.as_tensor(self.log_probs[batch_idx], dtype=torch.float32),
                'weights': torch.as_tensor(is_weights[start:start + batch_size], dtype=torch.float32),
            }

    def reset(self):
        """Resets pointers for next rollout."""
        self.ptr = 0
        self.path_start_idx = 0


class OffPolicyQiERBuffer:
    """
    Off-Policy Quantum-Inspired Experience Replay (QiER) Buffer following
    Yuanjian Li et al. (IEEE TWC 2022, Section V-C & Fig. 6, Eqs. 30-34).

    Upgrades (Stage 4):
      1. Vectorized binary SumTree for O(log C) priority updates & stratified sampling
      2. Tempered effective priority eff_p = (p_k + eps)^alpha_q (default alpha_q=0.6)
      3. Normalized Importance Sampling (IS) weights w_i = (N * P(i))^(-beta) / max(w)
         to eliminate gradient estimation bias under non-uniform QiER replay.
    """

    def __init__(
        self,
        capacity: int = 50_000,
        state_dim: int = 34,
        action_dim: int = 3,
        alpha_q: float = 0.6,
        epsilon_q: float = 1.0e-4,
        seed: int | None = None,
    ):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.alpha_q = float(alpha_q)
        self.epsilon_q = float(epsilon_q)
        self.rng = np.random.default_rng(seed)

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)

        # Per-slot qubit collapse probability p_k, replay counter rt_k, and SumTree
        self.p_k = np.ones(self.capacity, dtype=np.float32)
        self.eff_p = np.zeros(self.capacity, dtype=np.float64)
        self.rt_k = np.zeros(self.capacity, dtype=np.int32)

        self.tree_cap = 1 << max(1, (self.capacity - 1).bit_length())
        self.tree_depth = self.tree_cap.bit_length() - 1
        self.tree = np.zeros(2 * self.tree_cap, dtype=np.float64)

        self.ptr = 0
        self.size = 0
        self.delta_max = 1.0e-3
        self.rt_max = 1

    def memory_mb(self) -> float:
        """Exact NumPy buffer + SumTree RAM footprint in MB."""
        total_bytes = (
            self.states.nbytes
            + self.actions.nbytes
            + self.rewards.nbytes
            + self.next_states.nbytes
            + self.dones.nbytes
            + self.p_k.nbytes
            + self.eff_p.nbytes
            + self.rt_k.nbytes
            + self.tree.nbytes
        )
        return float(total_bytes / (1024.0 * 1024.0))

    def _set_leaf(self, idx: int, eff_val: float) -> None:
        self.eff_p[idx] = eff_val
        node = self.tree_cap + idx
        self.tree[node] = eff_val
        node >>= 1
        while node >= 1:
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
            node >>= 1

    def _set_leaves_batch(self, indices: np.ndarray, eff_vals: np.ndarray) -> None:
        self.eff_p[indices] = eff_vals
        nodes = self.tree_cap + indices
        self.tree[nodes] = eff_vals
        for _ in range(self.tree_depth):
            nodes = np.unique(nodes >> 1)
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Quantum Initialization Phase: stores transition in |0> state (p_k=1.0, rt_k=0)."""
        idx = self.ptr
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state
        self.dones[idx] = 1.0 if done else 0.0

        self.p_k[idx] = 1.0
        self.rt_k[idx] = 0
        eff_init = float((1.0 + self.epsilon_q) ** self.alpha_q)
        self._set_leaf(idx, eff_init)

        self.ptr = (idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def update_priorities(
        self,
        indices: np.ndarray,
        td_errors: np.ndarray,
        current_ep: int,
        max_ep: int,
    ) -> None:
        """
        Quantum Preparation Phase (Li et al. IEEE TWC 2022, Eqs. 32-34):
            phi_1 = (pi / 2) * tanh(|delta_k| * pi / delta_max)
            phi_2 = (rt_k / max(rt_max, 1)) * (current_ep / max_ep) * pi + (pi / 2)
            P_val = (1 - exp(1j * phi_2)) * (1 - 0.5 * (1 - exp(1j * phi_1)))
            p_k   = 0.5 * |P_val - exp(1j * phi_1)|^2
        Updates tempered SumTree weights (p_k + eps)^alpha_q in O(log C).
        """
        idx = np.asarray(indices, dtype=np.int64)
        abs_td = np.abs(np.asarray(td_errors, dtype=np.float64))
        if idx.size == 0:
            return

        batch_max_td = float(np.max(abs_td))
        # Gentle decay prevents an early extreme crash outlier from compressing phi_1 forever
        self.delta_max = max(batch_max_td, 0.995 * self.delta_max, 1.0e-3)

        ep_ratio = float(np.clip(current_ep / max(1, max_ep), 0.0, 1.0))
        rt_ratio = self.rt_k[idx].astype(np.float64) / max(self.rt_max, 1)

        phi_1 = (np.pi / 2.0) * np.tanh((abs_td * np.pi) / max(1e-8, self.delta_max))
        phi_2 = rt_ratio * ep_ratio * np.pi + (np.pi / 2.0)

        exp_phi1 = np.exp(1j * phi_1)
        exp_phi2 = np.exp(1j * phi_2)
        p_val = (1.0 - exp_phi2) * (1.0 - 0.5 * (1.0 - exp_phi1))
        p_new = np.clip(0.5 * (np.abs(p_val - exp_phi1) ** 2), 0.0, 1.0)

        self.p_k[idx] = p_new.astype(np.float32)
        self.rt_k[idx] += 1
        self.rt_max = max(self.rt_max, int(np.max(self.rt_k[idx])))

        eff_vals = (p_new + self.epsilon_q) ** self.alpha_q
        self._set_leaves_batch(idx, eff_vals)

    def sample(
        self,
        batch_size: int = 128,
        use_qier: bool = True,
        beta: float = 0.4,
    ) -> dict:
        """
        Quantum Measurement Phase:
          - use_qier=True: O(log C) stratified SumTree sampling + normalized IS weights
          - use_qier=False: uniform sampling with unit IS weights (ablation baseline)
        """
        assert self.size > 0, "Replay buffer is empty!"
        total_p = float(self.tree[1])
        if use_qier and total_p > 1.0e-12:
            seg = total_p / float(batch_size)
            targets = (
                np.arange(batch_size, dtype=np.float64)
                + self.rng.uniform(1.0e-7, 1.0 - 1.0e-7, size=batch_size)
            ) * seg
            nodes = np.ones(batch_size, dtype=np.int64)
            rem = targets
            for _ in range(self.tree_depth):
                left = 2 * nodes
                right = left + 1
                left_vals = self.tree[left]
                right_vals = self.tree[right]
                go_right = (rem > left_vals) & (right_vals > 0.0)
                rem = np.where(go_right, rem - left_vals, rem)
                nodes = np.where(go_right, right, left)
            indices = np.clip(nodes - self.tree_cap, 0, self.size - 1)

            probs = np.maximum(self.eff_p[indices], 1.0e-12) / total_p
            raw_w = np.power(self.size * probs, -float(beta))
            max_w = float(np.max(raw_w))
            is_weights = (raw_w / max(max_w, 1.0e-12)).astype(np.float32)
        else:
            indices = self.rng.integers(0, self.size, size=batch_size)
            is_weights = np.ones(batch_size, dtype=np.float32)

        return {
            "states": torch.as_tensor(self.states[indices], dtype=torch.float32),
            "actions": torch.as_tensor(self.actions[indices], dtype=torch.float32),
            "rewards": torch.as_tensor(self.rewards[indices], dtype=torch.float32),
            "next_states": torch.as_tensor(self.next_states[indices], dtype=torch.float32),
            "dones": torch.as_tensor(self.dones[indices], dtype=torch.float32),
            "is_weights": torch.as_tensor(is_weights, dtype=torch.float32),
            "indices": indices,
        }
