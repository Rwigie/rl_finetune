import torch


def _stack_history(frames, history_len):
    """Stack a list of [B, A, ...] tensors into [B, A, H, ...]."""
    if not frames:
        raise ValueError("history frames list is empty")
    if len(frames) < history_len:
        # Repeat the last frame to pad history.
        frames = frames + [frames[-1]] * (history_len - len(frames))
    return torch.stack(frames[-history_len:], dim=2)


def _build_time_embedding(num_steps, dt, device, batch_shape):
    # One-hot time embedding plus a timestamp channel.
    eye = torch.eye(num_steps, device=device)
    time = torch.arange(num_steps, device=device, dtype=torch.float32) * dt
    time_embed = torch.cat([eye, time[:, None]], dim=-1)  # [H, H+1]
    # Expand to [B, A, O, H, H+1] via broadcasting later.
    return time_embed


def build_cmtr_input_dict_from_env(
    env,
    device="cuda",
    history_len=11,
    dt=0.1,
    history=None,
):
    """
    Build a CMTR input_dict from a GPUDrive env.

    This follows CMTR's expected shapes and feature layout, but uses
    approximations for fields not present in GPUDrive observations.
    """
    if history is None:
        history = {}

    # Current observations.
    abs_self = env.sim.absolute_self_observation_tensor().to_torch().to(device)
    self_obs = env.sim.self_observation_tensor().to_torch().to(device)
    partner = env.sim.partner_observations_tensor().to_torch().to(device)
    roadgraph = env.sim.agent_roadmap_tensor().to_torch().to(device)

    # Accumulate history buffers.
    history.setdefault("self", []).append(self_obs)
    history.setdefault("partner", []).append(partner)
    history.setdefault("abs_self", []).append(abs_self)
    history.setdefault("roadgraph", []).append(roadgraph)

    self_hist = _stack_history(history["self"], history_len)        # [B, A, H, 8]
    partner_hist = _stack_history(history["partner"], history_len)  # [B, A, H, N, 9]
    partner_hist = partner_hist.permute(0, 1, 3, 2, 4)              # [B, A, N, H, 9]

    B, A, H, _ = self_hist.shape
    _, _, N, _, _ = partner_hist.shape

    # Base features (x, y, z, dx, dy, dz).
    obj_base = torch.zeros((B, A, 1 + N, H, 6), device=device)

    # Self: centered at origin; sizes from absolute obs.
    self_len = abs_self[:, :, 10]
    self_wid = abs_self[:, :, 11]
    self_hei = abs_self[:, :, 12]
    obj_base[:, :, 0, :, 3] = self_len[:, :, None]
    obj_base[:, :, 0, :, 4] = self_wid[:, :, None]
    obj_base[:, :, 0, :, 5] = self_hei[:, :, None]

    # Partners: relative positions and sizes.
    obj_base[:, :, 1:, :, 0] = partner_hist[:, :, :, :, 1]
    obj_base[:, :, 1:, :, 1] = partner_hist[:, :, :, :, 2]
    obj_base[:, :, 1:, :, 3] = partner_hist[:, :, :, :, 4]
    obj_base[:, :, 1:, :, 4] = partner_hist[:, :, :, :, 5]
    obj_base[:, :, 1:, :, 5] = partner_hist[:, :, :, :, 6]

    # Object type / role one-hot: [vehicle, ped, cyclist, is_center, is_sdc].
    obj_type = torch.zeros((B, A, 1 + N, H, 5), device=device)
    # Self defaults to vehicle + center + sdc.
    obj_type[:, :, 0, :, 0] = 1.0
    obj_type[:, :, 0, :, 3] = 1.0
    obj_type[:, :, 0, :, 4] = 1.0
    # Partners: map agent_type to one-hot (1/2/3 -> vehicle/ped/cyclist).
    partner_type = partner_hist[:, :, :, :, 7].long()
    obj_type[:, :, 1:, :, 0] = (partner_type == 1).float()
    obj_type[:, :, 1:, :, 1] = (partner_type == 2).float()
    obj_type[:, :, 1:, :, 2] = (partner_type == 3).float()

    # Time embedding per step.
    time_embed = _build_time_embedding(H, dt, device, (B, A, 1 + N))
    time_embed = time_embed.view(1, 1, 1, H, H + 1).expand(B, A, 1 + N, H, H + 1)

    # Heading embedding: sin/cos of relative heading (self=0).
    heading = torch.zeros((B, A, 1 + N, H), device=device)
    heading[:, :, 1:, :] = partner_hist[:, :, :, :, 3]
    heading_embed = torch.stack([torch.sin(heading), torch.cos(heading)], dim=-1)

    # Velocity from speed and heading.
    vel = torch.zeros((B, A, 1 + N, H, 2), device=device)
    vel[:, :, 0, :, 0] = self_hist[:, :, :, 0]
    vel[:, :, 1:, :, 0] = partner_hist[:, :, :, :, 0] * torch.cos(heading[:, :, 1:, :])
    vel[:, :, 1:, :, 1] = partner_hist[:, :, :, :, 0] * torch.sin(heading[:, :, 1:, :])

    # Acceleration from velocity differences.
    vel_prev = torch.roll(vel, shifts=1, dims=3)
    accel = (vel - vel_prev) / dt
    accel[:, :, :, 0, :] = accel[:, :, :, 1, :]

    obj_trajs = torch.cat(
        [obj_base, obj_type, time_embed, heading_embed, vel, accel], dim=-1
    )

    # Valid mask: self always valid; partners valid if id != 0.
    obj_trajs_mask = torch.ones((B, A, 1 + N, H), dtype=torch.bool, device=device)
    partner_valid = partner_hist[:, :, :, :, 8] > 0
    obj_trajs_mask[:, :, 1:, :] = partner_valid

    # Map polylines: treat each road point as a polyline of length 1.
    map_polylines = roadgraph.unsqueeze(3)  # [B, A, R, 1, 9]
    pad = torch.zeros((B, A, map_polylines.shape[2], 1, 4), device=device)
    map_polylines = torch.cat([map_polylines, pad], dim=-1)  # -> 13 dims
    map_polylines_mask = (roadgraph[..., 0:6].abs().sum(dim=-1) > 0).unsqueeze(-1)

    # Flatten to CMTR expected (num_center_objects, ...).
    num_center_objects = B * A
    obj_trajs = obj_trajs.view(num_center_objects, 1 + N, H, obj_trajs.shape[-1])
    obj_trajs_mask = obj_trajs_mask.view(num_center_objects, 1 + N, H)
    map_polylines = map_polylines.view(num_center_objects, map_polylines.shape[2], 1, map_polylines.shape[-1])
    map_polylines_mask = map_polylines_mask.view(num_center_objects, map_polylines_mask.shape[2], 1)

    # Build required CMTR fields.
    obj_trajs_last_pos = torch.zeros(num_center_objects, 1 + N, 3, device=device)
    obj_trajs_last_pos[..., :2] = obj_trajs[:, :, -1, :2]
    map_polylines_center = torch.zeros(num_center_objects, map_polylines.shape[1], 3, device=device)
    map_polylines_center[..., :2] = map_polylines[:, :, 0, :2]

    center_types = ["TYPE_VEHICLE"] * num_center_objects
    input_dict = {
        "obj_trajs": obj_trajs,
        "obj_trajs_mask": obj_trajs_mask,
        "map_polylines": map_polylines,
        "map_polylines_mask": map_polylines_mask,
        "obj_trajs_last_pos": obj_trajs_last_pos,
        "map_polylines_center": map_polylines_center,
        "center_objects_type": center_types,
        "center_objects_id": torch.arange(num_center_objects, dtype=torch.long, device=device),
        "track_index_to_predict": torch.zeros(num_center_objects, dtype=torch.long, device=device),
        "center_gt_trajs": torch.zeros(num_center_objects, 1, 4, device=device),
        "center_gt_trajs_mask": torch.ones(num_center_objects, 1, dtype=torch.bool, device=device),
        "center_gt_final_valid_idx": torch.zeros(num_center_objects, dtype=torch.long, device=device),
        "obj_trajs_future_state": torch.zeros(num_center_objects, 1 + N, 1, 4, device=device),
        "obj_trajs_future_mask": torch.ones(num_center_objects, 1 + N, 1, dtype=torch.bool, device=device),
    }

    return input_dict, history
