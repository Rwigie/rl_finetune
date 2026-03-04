import torch


def compute_gae_returns_advantages(
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        gamma: float,
        gae_lambda: float,
        last_values: torch.Tensor,
        last_dones: torch.Tensor,
):
    rewards = rewards.float()
    values = values.float()
    dones = dones.float()
    last_values = last_values.float()
    last_dones = last_dones.float()

    T, B = rewards.shape
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(B, device=rewards.device)

    for t in reversed(range(T)):
        if t == T - 1:
            next_non_terminal = 1.0 - last_dones
            next_values = last_values
        else:
            next_non_terminal = 1.0 - dones[t]
            next_values = values[t + 1]

        delta = rewards[t] + (gamma * next_values * next_non_terminal) - values[t]
        gae = delta + (gamma * gae_lambda * next_non_terminal * gae)
        advantages[t] = gae

    returns = advantages + values
    return returns, advantages
