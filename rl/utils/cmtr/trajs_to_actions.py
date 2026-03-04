import torch


def get_action_from_batch_dict(batch_dict, control_mask, traj_len=1, mode_idx=None):
    """
    Convert predicted trajectories to actions.
    Args:
        batch_dict: dict, output from CMTR model containing "pred_trajs"
        control_mask: bool tensor of shape (num_env, num_obj), indicating which objects are controlled
        num_env: int, number of environments in the batch
        num_obj: int, number of objects per environment
        traj_len: int, length of the trajectory to consider for action computation
    Returns:
        actions: tensor of shape (num_env, num_obj, traj_len, 3), containing (delta_x, delta_y, heading) for controlled objects, zeros otherwise
    """
    pred_trajs = batch_dict["pred_trajs"]  # [num_env*num_obj, mode, traj_len, traj_dim]
    device = pred_trajs.device
    if mode_idx is None:
        trajs = pred_trajs[:, 0, :, :]
    else:
        mode_idx = mode_idx.to(device)
        trajs = pred_trajs[torch.arange(pred_trajs.shape[0], device=device), mode_idx]
    padding = torch.zeros_like(trajs[:, :1, :])
    trajs = torch.cat([padding, trajs], dim=1)

    num_env = control_mask.shape[0]
    num_obj = control_mask.shape[1]

    delta_pos = torch.diff(trajs, dim=1)[..., :2]
    heading = torch.atan2(delta_pos[..., 1], delta_pos[..., 0])
    actions = torch.cat([delta_pos, heading.unsqueeze(-1)], dim=-1) 
    actions = actions[:, :traj_len, :] 
    actions = actions.view(num_env, num_obj, traj_len, 3)
    ret = torch.zeros(num_env, num_obj, traj_len, 3, device=device)
    ret[control_mask] = actions[control_mask]
    return ret
