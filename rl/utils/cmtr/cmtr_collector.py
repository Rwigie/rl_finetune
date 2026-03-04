import torch

from cmtr_input_builder import build_cmtr_input_dict_from_env


class CMTRCollector:
    """Collect CMTR inputs and maintain history for env rollouts."""

    def __init__(self, device="cuda", history_len=11, dt=0.1):
        self.device = device
        self.history_len = history_len
        self.dt = dt
        self.history = {}

    @torch.no_grad()
    def collect(self, env):
        input_dict, self.history = build_cmtr_input_dict_from_env(
            env,
            device=self.device,
            history_len=self.history_len,
            dt=self.dt,
            history=self.history,
        )
        for k in self.history:
            if len(self.history[k]) > self.history_len:
                self.history[k] = self.history[k][-self.history_len:]

        batch_dict = {
            "batch_size": input_dict["obj_trajs"].shape[0],
            "input_dict": input_dict,
            "batch_sample_count": [1] * input_dict["obj_trajs"].shape[0],
            "forward_ret_dict": {},
        }

        return batch_dict
    
    def reset(self, env_ids=None):
        if env_ids is None:
            self.history = {}
            return
        if not self.history:
            return

        env_ids = torch.as_tensor(env_ids, device=self.device)
        for k, frames in self.history.items():
            for i in range(len(frames)):
                f = frames[i]
                if torch.is_tensor(f):
                    f[env_ids] = 0
    
    def full_reset(self):
        self.history = {}
