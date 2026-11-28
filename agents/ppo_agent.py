"""
Module: agents.ppo_agent
PyTorch Actor-Critic PPO Architecture for UAV Tactical Heading Planning.
Trunk: 13 -> 128 -> 64
Actor: Squashed-Tanh Gaussian policy outputting 3D continuous heading u_ppo in (-1, 1)
Critic: Scalar state value V(s)
"""
import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int = 13, action_dim: int = 3, hidden1: int = 128, hidden2: int = 64):
        super(ActorCritic, self).__init__()

        # Shared feature trunk
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden1),
            nn.Tanh(),
            nn.Linear(hidden1, hidden2),
            nn.Tanh(),
            nn.LayerNorm(hidden2),
        )

        # Actor head: pre-tanh Gaussian mean
        self.actor_head = nn.Linear(hidden2, action_dim)
        # Learnable log standard deviation
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

        # Critic head: scalar state value V(s)
        self.critic_head = nn.Linear(hidden2, 1)

        # Orthogonal initialization for stable continuous-control PPO
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.constant_(self.actor_head.bias, 0.0)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.constant_(self.critic_head.bias, 0.0)

    def forward(self, state: torch.Tensor):
        feats = self.trunk(state)
        mu = self.actor_head(feats)
        action_std = torch.exp(self.log_std).clamp(min=1e-3, max=1.0)
        value = self.critic_head(feats)
        return mu, action_std, value

    def get_action(self, state: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, float, float]:
        """
        Samples action from Tanh-squashed Gaussian policy.
        Returns: (action in (-1, 1), log_prob, value)
        """
        state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        mu, action_std, val = self.forward(state_t)

        if deterministic:
            action = torch.tanh(mu)
            log_prob = torch.tensor([0.0])
        else:
            dist = Normal(mu, action_std)
            u = dist.sample()
            action = torch.tanh(u).clamp(-0.99999, 0.99999)
            u_eff = 0.5 * (torch.log1p(action) - torch.log1p(-action))
            log_prob = (dist.log_prob(u_eff) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(dim=-1)

        return action.squeeze(0).detach().cpu().numpy(), float(log_prob.item()), float(val.item())

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluates batch of states and squashed actions for PPO gradient updates.
        """
        mu, action_std, values = self.forward(states)
        dist = Normal(mu, action_std)
        safe_a = actions.clamp(-0.99999, 0.99999)
        u = 0.5 * (torch.log1p(safe_a) - torch.log1p(-safe_a))
        log_probs = (dist.log_prob(u) - torch.log(1.0 - safe_a.pow(2) + 1e-6)).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, values.squeeze(-1), entropy
