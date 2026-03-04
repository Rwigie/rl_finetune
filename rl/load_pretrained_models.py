import os
import torch
from huggingface_hub import snapshot_download


def load_ppo_policy(path_or_repo, policy_cls, obs_dim, action_space, device="cpu"):

    if os.path.isfile(path_or_repo):
        weight_path = path_or_repo

    else:
        repo_dir = snapshot_download(path_or_repo)

        candidate_files = [
            "pytorch_model.bin",
            "model.pth",
            "policy.pth",
            "weights.bin",
        ]

        weight_path = None
        for fname in candidate_files:
            f = os.path.join(repo_dir, fname)
            if os.path.isfile(f):
                weight_path = f
                break

        if weight_path is None:
            raise FileNotFoundError(
                f"Cannot find pretrained weights in repo {path_or_repo}\n"
                f"Checked: {candidate_files}"
            )

    try:
        model = policy_cls(obs_dim=obs_dim, action_space=action_space, device=device)
    except TypeError:
        is_discrete = hasattr(action_space, "n")
        action_dim = action_space.n if is_discrete else action_space.shape[0]
        model = policy_cls(
            obs_dim=obs_dim,
            action_dim=action_dim,
            is_discrete=is_discrete,
            device=device
        )

    model.to(device)

    state = torch.load(weight_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)

    return model