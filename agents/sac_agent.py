"""
Module: agents.sac_agent
PyTorch Soft Actor-Critic (SAC) Agent following Shiguo Wang et al. (IEEE TCE 2026)
and Haarnoja et al. (ICML 2018):
  - Squashed Gaussian Actor (obs_dim -> 128 -> 128 -> mean, log_std) in [-1, 1]^3
    with numerically stable exact log-det-Jacobian correction
  - Twin Q-Critics Q1(s, a), Q2(s, a) + Polyak-averaged Target Critics (tau=0.005)
  - Automatic entropy temperature tuning toward target_entropy = -action_dim (-3.0)
  - Returns per-sample twin-critic TD errors for OffPolicyQiERBuffer priority updates
"""
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class SquashedGaussianActor(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,
        hidden_dim: int = 128,
        residual_init: bool = False,
        init_log_std: float = -1.5,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.constant_(m.bias, 0.0)
        if residual_init:
            nn.init.uniform_(self.mean_head.weight, -1.0e-3, 1.0e-3)
            nn.init.uniform_(self.mean_head.bias, -1.0e-3, 1.0e-3)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            if action_dim == 4:
                # 4th output beta_raw initialized to -2.2 => beta_0 = 0.5*(tanh(-2.2)+1) ~ 0.012
                with torch.no_grad():
                    self.mean_head.bias[3].fill_(-2.2)
                    self.log_std_head.bias[:3].fill_(-1.0)
                    self.log_std_head.bias[3].fill_(-0.8)
            else:
                nn.init.constant_(self.log_std_head.bias, float(init_log_std))
        else:
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.constant_(self.mean_head.bias, 0.0)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.constant_(self.log_std_head.bias, -0.5)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.net(state)
        mean = self.mean_head(feats)
        log_std = self.log_std_head(feats).clamp(-20.0, 2.0)
        return mean, log_std

    def sample(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = Normal(mean, std)
        u = dist.rsample()
        action = torch.tanh(u)
        # Exact numerically stable log-det-Jacobian: log(1 - tanh(u)^2) = 2*(log 2 - u - softplus(-2u))
        log_prob = dist.log_prob(u) - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mean_action = torch.tanh(mean)
        return action, log_prob, mean_action


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net[:-1]:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
        nn.init.constant_(self.net[-1].bias, 0.0)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=-1))


class SACAgent(nn.Module):
    """
    Soft Actor-Critic agent with twin critics, Polyak target networks, and automatic
    entropy regularization tuned cleanly for continuous 3D UAV waypoint control.
    """

    def __init__(
        self,
        state_dim: int = 34,
        action_dim: int = 3,
        hidden_dim: int = 128,
        lr: float = 3.0e-4,
        actor_lr: float | None = None,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float | None = None,
        device: str = "auto",
        residual_init: bool = False,
        init_log_std: float = -1.5,
        init_log_alpha: float | None = None,
        min_alpha: float = 0.0,
        max_grad_norm: float = 5.0,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.min_alpha = float(min_alpha)
        self.max_grad_norm = float(max_grad_norm)
        if device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = device
        self.device = torch.device(resolved)
        self.target_entropy = float(target_entropy if target_entropy is not None else -action_dim)

        self.actor = SquashedGaussianActor(
            state_dim,
            action_dim,
            hidden_dim,
            residual_init=residual_init,
            init_log_std=init_log_std,
        ).to(self.device)
        self.q1 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).to(self.device)
        self.q2_target = copy.deepcopy(self.q2).to(self.device)
        for p in self.q1_target.parameters():
            p.requires_grad = False
        for p in self.q2_target.parameters():
            p.requires_grad = False

        alpha0 = float(init_log_alpha if init_log_alpha is not None else (-2.3 if residual_init else 0.0))
        self.log_alpha = nn.Parameter(torch.full((1,), alpha0, device=self.device))

        resolved_actor_lr = float(actor_lr if actor_lr is not None else lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=resolved_actor_lr)
        self.critic_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def set_lr(self, actor_lr: float, critic_lr: float) -> None:
        """Updates actor and critic/alpha optimizer learning rates for annealing."""
        for pg in self.actor_opt.param_groups:
            pg["lr"] = float(actor_lr)
        for pg in self.critic_opt.param_groups:
            pg["lr"] = float(critic_lr)
        for pg in self.alpha_opt.param_groups:
            pg["lr"] = float(critic_lr)

    def get_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Selects 3D action in [-1, 1]^3."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _, mean_action = self.actor.sample(state_t)
            out = mean_action if deterministic else action
        return out.squeeze(0).cpu().numpy()

    def update(
        self,
        batch: dict,
        is_weights: torch.Tensor | np.ndarray | None = None,
        update_actor: bool = True,
    ) -> tuple[float, float, float, np.ndarray]:
        """
        Performs one SAC gradient step across Critics (optionally weighted by normalized
        QiER importance-sampling weights), Actor (unless skipped during critic warmup),
        Alpha, and Target Critics.
        Returns: (actor_loss, critic_loss, alpha_value, per_sample_td_errors)
        """
        states = batch["states"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device).unsqueeze(-1)
        next_states = batch["next_states"].to(self.device)
        dones = batch["dones"].to(self.device).unsqueeze(-1)

        w_src = is_weights if is_weights is not None else batch.get("is_weights", None)

        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            q1_next = self.q1_target(next_states, next_actions)
            q2_next = self.q2_target(next_states, next_actions)
            q_next_min = torch.min(q1_next, q2_next) - self.alpha.detach() * next_log_probs
            target_q = rewards + self.gamma * (1.0 - dones) * q_next_min

        q1_pred = self.q1(states, actions)
        q2_pred = self.q2(states, actions)

        td_err1 = q1_pred - target_q
        td_err2 = q2_pred - target_q
        if w_src is not None:
            w_t = torch.as_tensor(w_src, dtype=torch.float32, device=self.device).view(-1, 1)
            critic_loss = (w_t * (td_err1.pow(2) + td_err2.pow(2))).mean()
        else:
            critic_loss = F.mse_loss(q1_pred, target_q) + F.mse_loss(q2_pred, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), self.max_grad_norm)
        self.critic_opt.step()

        with torch.no_grad():
            per_sample_td = (0.5 * (td_err1.abs() + td_err2.abs())).squeeze(-1).cpu().numpy()

        actor_loss_val = 0.0
        if update_actor:
            # Actor update (freeze critic grads cleanly)
            for p in self.q1.parameters():
                p.requires_grad = False
            for p in self.q2.parameters():
                p.requires_grad = False

            pi_actions, pi_log_probs, _ = self.actor.sample(states)
            q_pi = torch.min(self.q1(states, pi_actions), self.q2(states, pi_actions))
            actor_loss = (self.alpha.detach() * pi_log_probs - q_pi).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_opt.step()

            for p in self.q1.parameters():
                p.requires_grad = True
            for p in self.q2.parameters():
                p.requires_grad = True

            # Automatic temperature alpha update + optional floor clamp
            alpha_loss = -(self.log_alpha * (pi_log_probs + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            if self.min_alpha > 0.0:
                with torch.no_grad():
                    self.log_alpha.clamp_(min=math.log(self.min_alpha))
            actor_loss_val = float(actor_loss.item())

        # Soft target Polyak averaging
        with torch.no_grad():
            tau = self.tau
            for p, p_targ in zip(self.q1.parameters(), self.q1_target.parameters()):
                p_targ.data.mul_(1.0 - tau).add_(tau * p.data)
            for p, p_targ in zip(self.q2.parameters(), self.q2_target.parameters()):
                p_targ.data.mul_(1.0 - tau).add_(tau * p.data)

        return (
            actor_loss_val,
            float(critic_loss.item()),
            float(self.alpha.item()),
            per_sample_td,
        )
