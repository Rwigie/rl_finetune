import torch
from .utils import compute_gae_returns_advantages

class PPORolloutBuffer:
    def __init__(
            self,
            rollout_len,
            batch_size,
            obs_dim,
            action_dim,
            discrete_action_dim,
            gamma,
            gae_lambda,
            device='cpu',
            is_discrete=True,
            normalize_advantages=False,
    ):
        self.rollout_len = rollout_len
        self.batch_size = batch_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        self.is_discrete = is_discrete
        self.normalize_advantages = normalize_advantages
        self.discrete_action_dim = discrete_action_dim

        # [T, B, obs_dim]
        self.obs = torch.zeros(
            (rollout_len, batch_size, obs_dim),
            dtype=torch.float32,
            device=device,
        )

        if is_discrete:
            self.actions = torch.zeros(
                (rollout_len, batch_size, discrete_action_dim),
                dtype=torch.long,
                device=device,
            )
        else:
            self.actions = torch.zeros(
                (rollout_len, batch_size, self.action_dim),
                dtype=torch.float32,
                device=device,
            )
        
        self.actions_cmtr_modes = torch.zeros(
            (rollout_len, batch_size),
            dtype=torch.long,
            device=device,
        )
        
        self.rewards = torch.zeros(
            (rollout_len, batch_size),
            dtype=torch.float32,
            device=device,
        )
        self.controlled_masks = torch.zeros(
            (rollout_len, batch_size),
            dtype=torch.bool,
            device=device,
        )
        
        self.values = torch.zeros_like(self.rewards)
        self.log_probs = torch.zeros_like(self.rewards)
        self.advantages = torch.zeros_like(self.rewards)
        self.returns = torch.zeros_like(self.rewards)
        self.dones = torch.zeros_like(self.rewards, dtype=torch.bool)
        self.policy_ids = torch.full(
            (rollout_len, batch_size),
            fill_value=-1,
            dtype=torch.long,
            device=device,
        )

        self.active_masks = torch.zeros(
            (rollout_len, batch_size),
            dtype=torch.float32,
            device=device,
        )
        self.ptr = 0 # Pointer to the current position in the buffer
    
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
            

    @property
    def full(self):
        return self.ptr >= self.rollout_len
    
    @property
    def size(self):
        return self.ptr, self.rollout_len
    
    def add(
            self,
            obs,
            actions,
            actions_cmtr_modes,
            rewards,
            values,
            log_probs,
            controlled_masks,
            active_masks,
            dones,
            obs_cmtr = None,
            policy_ids = None,
            
    ):
        if self.ptr >= self.rollout_len:
            raise IndexError("Rollout buffer is full")
        
        B = obs.shape[0]
        assert B == self.batch_size, f"Batch size mismatch: expected {self.batch_size}, got {B}"

        # obs
        self.obs[self.ptr].copy_(obs)
        # actions
        self.actions[self.ptr].copy_(actions)
        self.actions_cmtr_modes[self.ptr].copy_(actions_cmtr_modes)
        self.log_probs[self.ptr].copy_(log_probs)
        self.rewards[self.ptr].copy_(rewards)
        self.values[self.ptr].copy_(values)
        self.controlled_masks[self.ptr].copy_(controlled_masks)
        self.active_masks[self.ptr].copy_(active_masks)
        self.dones[self.ptr].copy_(dones)
        self.policy_ids[self.ptr].copy_(policy_ids)
        if obs_cmtr is not None:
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

        self.ptr += 1

    def get_obs_cmtr_flat(self):
        """Flatten obs_cmtr tensors to [T*B, ...] for update."""
        flat = {}
        for k, v in self.obs_cmtr.items():
            flat[k] = v.view(self.rollout_len * self.batch_size, *v.shape[2:])
        return flat

    def compute_returns_and_advantages(self, last_values, last_dones):
        """
        Compute GAE advantages and returns for the collected rollouts.
        last_values: Tensor of shape [B] - value estimates for the last observation.
        last_dones: Tensor of shape [B] - done flags for the last observation.
        """
        returns, advantages = compute_gae_returns_advantages(
            rewards=self.rewards,
            values=self.values,
            dones=self.dones,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            last_values=last_values,
            last_dones=last_dones,
        )
        self.returns.copy_(returns)
        self.advantages.copy_(advantages)

    def get_policy_data(self, policy_id=None):
        """
        Retrieve only the data corresponding to controlled agents for training.
        """
        T, B = self.rollout_len, self.batch_size

        # Flatten the [T, B, ...] tensors to [T*B, ...]
        obs = self.obs.view(T * B, self.obs_dim)
        log_probs = self.log_probs.view(T * B)
        returns = self.returns.view(T * B)
        advantages = self.advantages.view(T * B)
        controlled_masks_flat = self.controlled_masks.view(T * B)
        policy_ids_flat = self.policy_ids.view(T * B)
        active_masks_flat = self.active_masks.view(T * B)

        if self.is_discrete:
            actions = self.actions.view(T * B, self.discrete_action_dim)
        else:
            actions = self.actions.view(T * B, self.action_dim)

        # Only keep data for controlled agents
        # idx = mask.bool()
        idx = (policy_ids_flat == policy_id) & controlled_masks_flat & (active_masks_flat > 0.5)
        obs = obs[idx]
        actions = actions[idx]
        log_probs = log_probs[idx]
        returns = returns[idx]
        advantages = advantages[idx]
        # mask = mask[idx]

        if self.normalize_advantages and advantages.numel() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        shuffled_indices = torch.randperm(obs.shape[0], device=obs.device)
        obs = obs[shuffled_indices]
        actions = actions[shuffled_indices]
        log_probs = log_probs[shuffled_indices]
        returns = returns[shuffled_indices]
        advantages = advantages[shuffled_indices]
        # mask = mask[shuffled_indices]
        
        return obs, actions, log_probs, returns, advantages

    def get_mini_batches(self, policy_id, mini_batch_size, shuffle=True):
        obs, actions, log_probs, returns, advantages = self.get_policy_data(policy_id)
        # N = rollout_len * num_envs * num_controlled_agents
        N = obs.shape[0]

        indices = torch.arange(N, device=self.device)
        if shuffle:
            indices = indices[torch.randperm(N)]
        
        for start_idx in range(0, N, mini_batch_size):
            end = start_idx + mini_batch_size
            mb_idx = indices[start_idx:end]
            yield(
                obs[mb_idx],
                actions[mb_idx],
                log_probs[mb_idx],
                returns[mb_idx],
                advantages[mb_idx],
            )
    
    def reset(self):
        self.ptr = 0
        self.obs.zero_()
        self.actions.zero_()
        self.rewards.zero_()
        self.values.zero_()
        self.log_probs.zero_()
        self.advantages.zero_()
        self.returns.zero_()
        self.dones.zero_()
        self.controlled_masks.zero_()
        self.active_masks.zero_()
        self.policy_ids.fill_(-1)

        # 清 CMTR
        self.obs_cmtr = None
        self.obs_cmtr_meta = {}


            
