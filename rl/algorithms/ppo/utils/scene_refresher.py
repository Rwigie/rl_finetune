import torch


class SceneRefresher:
    def __init__(self, interval: int, config: dict, device: torch.device | str, policy_mapping_fn):
        self.interval = interval
        self.config = config
        self.device = device
        self.policy_mapping_fn = policy_mapping_fn

    def maybe_refresh(self, iteration: int, env):
        if self.interval <= 0 or env is None:
            return None
        if iteration % self.interval != 0:
            return None

        self._swap_data_batch(env)

        obs = env.reset()
        obs_tensor = torch.as_tensor(obs, device=self.device)
        if obs_tensor.dim() == 2:
            obs_tensor = obs_tensor.unsqueeze(0)

        controlled_masks = env.cont_agent_mask.to(self.device)
        policy_masks = self.policy_mapping_fn(
            controlled_masks=controlled_masks,
            config=self.config,
            device=self.device,
        )

        return obs_tensor, controlled_masks, policy_masks

    def _swap_data_batch(self, env):
        if not hasattr(env, "swap_data_batch"):
            return
        try:
            env.swap_data_batch()
        except StopIteration:
            if hasattr(env, "data_loader"):
                env.data_iterator = iter(env.data_loader)
                env.swap_data_batch()
            else:
                raise
