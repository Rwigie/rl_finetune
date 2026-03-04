import torch


class CMTRRollout:
    """
    Rollout buffer for CMTR that mirrors PPORolloutBuffer behavior (ptr + prealloc),
    and stores obs_cmtr as a dict of tensors shaped [T, B, ...].
    """

    def __init__(
        self,
        rollout_len,
        batch_size,
        gamma=0.99,
        gae_lambda=0.95,
        device="cpu",
        is_discrete=True,
        action_dim=1,
        obs_dim=None,
    ):
        self.rollout_len = rollout_len
        self.batch_size = batch_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        self.is_discrete = is_discrete
        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self.ptr = 0
        self.obs_cmtr = None
        self.obs_cmtr_meta = None

        if obs_dim is not None:
            self.obs = torch.zeros((rollout_len, batch_size, obs_dim), device=device)
        else:
            self.obs = None

        if is_discrete:
            self.actions = torch.zeros((rollout_len, batch_size), dtype=torch.long, device=device)
        else:
            self.actions = torch.zeros((rollout_len, batch_size, action_dim), device=device)

        self.rewards = torch.zeros((rollout_len, batch_size), device=device)
        self.values = torch.zeros_like(self.rewards)
        self.log_probs = torch.zeros_like(self.rewards)
        self.advantages = torch.zeros_like(self.rewards)
        self.returns = torch.zeros_like(self.rewards)
        self.dones = torch.zeros((rollout_len, batch_size), dtype=torch.bool, device=device)
        self.controlled_masks = torch.zeros((rollout_len, batch_size), dtype=torch.bool, device=device)
        self.policy_ids = torch.full((rollout_len, batch_size), -1, dtype=torch.long, device=device)
        self.active_masks = torch.zeros((rollout_len, batch_size), device=device)

    @property
    def full(self):
        return self.ptr >= self.rollout_len

    def reset(self):
        self.ptr = 0

    def _init_obs_cmtr_storage(self, obs_cmtr):
        self.obs_cmtr = {}
        self.obs_cmtr_meta = {}
        for k, v in obs_cmtr.items():
            if torch.is_tensor(v):
                self.obs_cmtr[k] = torch.zeros(
                    (self.rollout_len, *v.shape),
                    dtype=v.dtype,
                    device=self.device,
                )
            else:
                self.obs_cmtr_meta[k] = [None] * self.rollout_len

    def add(
        self,
        obs_cmtr,
        actions,
        log_probs,
        values,
        rewards,
        dones,
        controlled_masks,
        policy_ids,
        active_masks,
        obs=None,
    ):
        if self.ptr >= self.rollout_len:
            raise IndexError("Rollout buffer is full")

        if self.obs_cmtr is None:
            self._init_obs_cmtr_storage(obs_cmtr)

        # store obs_cmtr tensors
        for k, v in obs_cmtr.items():
            if torch.is_tensor(v):
                self.obs_cmtr[k][self.ptr].copy_(v.to(self.device))
            else:
                if k not in self.obs_cmtr_meta:
                    self.obs_cmtr_meta[k] = [None] * self.rollout_len
                self.obs_cmtr_meta[k][self.ptr] = v

        if self.obs is not None and obs is not None:
            self.obs[self.ptr].copy_(obs.to(self.device))

        self.actions[self.ptr].copy_(actions.to(self.device))
        self.log_probs[self.ptr].copy_(log_probs.to(self.device))
        self.values[self.ptr].copy_(values.to(self.device))
        self.rewards[self.ptr].copy_(rewards.to(self.device))
        self.dones[self.ptr].copy_(dones.to(self.device))
        self.controlled_masks[self.ptr].copy_(controlled_masks.to(self.device))
        self.policy_ids[self.ptr].copy_(policy_ids.to(self.device))
        self.active_masks[self.ptr].copy_(active_masks.to(self.device))

        self.ptr += 1

    def get_obs_cmtr_flat(self):
        """Flatten obs_cmtr tensors to [T*B, ...] for update."""
        flat = {}
        for k, v in self.obs_cmtr.items():
            flat[k] = v.view(self.rollout_len * self.batch_size, *v.shape[2:])
        return flat

    def compute_returns_and_advantages(self, last_values, last_dones):
        returns = torch.zeros_like(self.returns)
        advantages = torch.zeros_like(self.advantages)
        gae = torch.zeros_like(last_values)
        for t in reversed(range(self.rollout_len)):
            next_value = last_values if t == self.rollout_len - 1 else self.values[t + 1]
            next_done = last_dones if t == self.rollout_len - 1 else self.dones[t + 1]
            delta = self.rewards[t] + self.gamma * next_value * (~next_done).float() - self.values[t]
            gae = delta + self.gamma * self.gae_lambda * (~self.dones[t]).float() * gae
            advantages[t] = gae
            returns[t] = gae + self.values[t]
        self.returns.copy_(returns)
        self.advantages.copy_(advantages)
