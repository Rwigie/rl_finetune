import torch
import torch.nn as nn
from typing import Optional, Dict, Any


class BackbonePolicy(nn.Module):
    """Actor-Critic policy that learns on top of a feature backbone."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        backbone: Optional[nn.Module] = None,
        policy_config: Optional[Dict[str, Any]] = None,
        is_discrete: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.is_discrete = is_discrete
        self.policy_config = policy_config or {}
        self.trainable = self.policy_config.get("trainable", False)
        self.model_name = self.policy_config.get("name", "backbone_policy")
        self.deterministic = False

        self.backbone = backbone if backbone is not None else self._default_backbone()

        feat_dim = self._infer_feat_dim()
        if feat_dim == action_dim:
            self.use_backbone_as_policy = True
            self.actor = None
        else:
            self.use_backbone_as_policy = False
            self.actor = nn.Linear(feat_dim, action_dim)

        if not is_discrete:
            self.log_std = nn.Parameter(torch.zeros(action_dim))

        self.critic = nn.Linear(feat_dim, 1)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def _default_backbone(self):
        return nn.Sequential(
            nn.Linear(self.obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

    def _infer_feat_dim(self) -> int:
        if hasattr(self.backbone, "output_dim"):
            return int(self.backbone.output_dim)

        with torch.no_grad():
            dummy = torch.zeros(1, self.obs_dim)
            output = self.backbone(dummy)
        return output.shape[-1]

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        self.deterministic = deterministic
        feat = self.backbone(obs)
        values = self.critic(feat).squeeze(-1)

        if self.use_backbone_as_policy:
            policy_out = feat
        else:
            policy_out = self.actor(feat)

        dist = self._build_distribution(policy_out)
        if deterministic:
            actions = dist.probs.argmax(dim=-1) if self.is_discrete else dist.mean
        else:
            actions = dist.sample()

        log_probs = dist.log_prob(actions)
        if not self.is_discrete:
            log_probs = log_probs.sum(-1)

        entropy = dist.entropy()
        if not self.is_discrete:
            entropy = entropy.sum(-1)

        return actions, log_probs, values, entropy

    def _build_distribution(self, policy_out: torch.Tensor):
        if self.is_discrete:
            return torch.distributions.Categorical(logits=policy_out)
        std = torch.exp(self.log_std)
        return torch.distributions.Normal(policy_out, std)

    def act(self, obs: torch.Tensor):
        actions, log_probs, values, _ = self.forward(obs, deterministic=self.deterministic)
        return actions, log_probs, values

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        feat = self.backbone(obs)
        if self.use_backbone_as_policy:
            logits = feat
        else:
            logits = self.actor(feat)

        values = self.critic(feat).squeeze(-1)
        dist = self._build_distribution(logits)
        logp_new = dist.log_prob(actions)
        entropy = dist.entropy()

        if not self.is_discrete:
            logp_new = logp_new.sum(-1)
            entropy = entropy.sum(-1)

        return logp_new, values, entropy

    def save(self, path: str, optimizer=None, extra: Optional[Dict[str, Any]] = None):
        ckpt = {
            "backbone_state_dict": self.backbone.state_dict(),
            "actor_state_dict": self.actor.state_dict() if self.actor is not None else None,
            "critic_state_dict": self.critic.state_dict(),
            "metadata": self.get_metadata(),
        }
        if optimizer is not None:
            ckpt["optimizer_state_dict"] = optimizer.state_dict()
        if extra is not None:
            ckpt["extra"] = extra
        torch.save(ckpt, path)

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.model_name,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "is_discrete": self.is_discrete,
            "trainable": self.trainable,
            "type": "backbone",
        }
