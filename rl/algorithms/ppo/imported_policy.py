import torch
import torch.nn as nn
from typing import Optional, Dict, Any


class ImportedPolicy(nn.Module):
    """Adapter for fully-specified pretrained policies (e.g., NeuralNet)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        backbone: nn.Module,
        policy_config: Optional[Dict[str, Any]] = None,
        is_discrete: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if backbone is None:
            raise ValueError("ImportedPolicy requires a valid backbone network.")

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.backbone = backbone
        self.policy_config = policy_config or {}
        self.trainable = self.policy_config.get("trainable", False)
        self.model_name = self.policy_config.get("name", "imported_policy")
        self.is_discrete = is_discrete
        self.deterministic = False

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        """Run the wrapped backbone and reorder outputs to (action, logp, value, entropy)."""
        self.deterministic = deterministic
        action, log_prob, entropy, value = self.backbone(
            obs, deterministic=deterministic
        )
        return action, log_prob, value, entropy

    def act(self, obs: torch.Tensor):
        actions, log_probs, values, _ = self.forward(obs, deterministic=self.deterministic)
        return actions, log_probs, values

    def _get_logits(self, model: nn.Module, obs: torch.Tensor):
        cache = {}

        def actor_hook(module, _, out):
            cache["logits"] = out

        if not hasattr(model, "actor"):
            raise AttributeError("Backbone policy must expose an 'actor' module for evaluation.")

        hook = model.actor.register_forward_hook(actor_hook)
        model(obs, deterministic=False)
        hook.remove()
        if "logits" not in cache:
            raise RuntimeError("Failed to capture logits from imported policy.")
        return cache["logits"]

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        logits = self._get_logits(self.backbone, obs)
        if self.is_discrete:
            dist = torch.distributions.Categorical(logits=logits)
            logp_new = dist.log_prob(actions)
            entropy = dist.entropy()
        else:
            raise NotImplementedError("Continuous imported policies are not yet supported.")

        _, _, values, _ = self.forward(obs, deterministic=False)
        return logp_new, values, entropy

    def save(self, path: str, optimizer=None, extra: Optional[Dict[str, Any]] = None):
        ckpt = {
            "model_state_dict": self.state_dict(),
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
            "type": "policy",
        }
