import torch
import numpy as np
import os
import builtins
from gpudrive.datatypes.roadgraph import LocalRoadGraphPoints
from gpudrive.datatypes.observation import LocalEgoState, GlobalEgoState

from mtr.utils import common_utils

DEBUG_MODE = os.getenv("EVAL_DEBUG", "0").lower() in ("1", "true", "yes", "on")
debug_print = builtins.print if DEBUG_MODE else (lambda *args, **kwargs: None)
print = debug_print

OBJECT_TYPE_DICT = {
    0: 'TYPE_UNSET', 7: 'TYPE_VEHICLE', 8: 'TYPE_PEDESTRIAN',
    9: 'TYPE_CYCLIST', 4: 'TYPE_OTHER'
}

def get_action_from_batch_dict(
    batch_dict,
    time_step,
    env,
    future_frame,
    *,
    dynamics_model: str = "delta_local",
    device=None,
):
    """
    Maps the model's batch_dict to simulator actions of shape (num_env, num_obj, 3).

    For dynamics_model == "delta_local":
      actions[..., :2] = LOCAL [dx, dy] in meters-per-step, agent frame
      actions[...,  2] = LOCAL dyaw per step (radians)
    """

    if device is None:
        device = batch_dict['pred_trajs'].device

    pred_scores = batch_dict['pred_scores']   # (N, K)
    pred_trajs  = batch_dict['pred_trajs']    # (N, K, T, 7)

    # 1) Best mode → first waypoint (LOCAL)
    best_mode = torch.argmax(pred_scores, dim=1)                      # (N,)
    batch_idx = torch.arange(pred_trajs.size(0), device=pred_trajs.device)
    center_objects_world = batch_dict['input_dict']['center_objects_world'].type_as(pred_trajs)
    best_traj = pred_trajs[batch_idx, best_mode]                      # (N, T, 7)

    num_center_objects, num_timestamps, num_feat = best_traj.shape
    assert num_feat == 7

    # best_traj = common_utils.rotate_points_along_z(
    #     points=best_traj.view(num_center_objects, num_timestamps, num_feat),
    #     angle=center_objects_world[:, 6].view(num_center_objects)
    # ).view(num_center_objects, num_timestamps, num_feat)


    traj = torch.concat([torch.zeros_like(best_traj[:, :1, :2]), best_traj[:, :future_frame, :2]], dim=1)
    act_xy = traj[:, 1:] - traj[:, :-1] # (N, T, 2)

    vel_xy = best_traj[:, :future_frame, 5:7]
    dyaw = torch.atan2(vel_xy[..., 1], vel_xy[..., 0])
    dyaw = torch.concat([torch.zeros_like(dyaw[:, :1]), dyaw], dim=1)
    act_dyaw = dyaw[:, 1:] - dyaw[:, :-1] # (N, T)

    actions_all = torch.concat([act_xy, act_dyaw.unsqueeze(-1)], dim=-1)

    assert(dynamics_model == "delta_local")

    ret_action, _, _, _ = env.get_expert_actions()

    ret_action = ret_action[:, :, time_step:] # N, O, T, 3
    if ret_action.shape[2] < future_frame: 
        padding = torch.zeros(
            ret_action.shape[0], 
            ret_action.shape[1],
            future_frame - ret_action.shape[2],
            ret_action.shape[3]
        ).to(ret_action.device)
        ret_action = torch.concat([ret_action, padding], dim=2)
    ret_action = ret_action[:, :, :future_frame]

    action_dim = int(ret_action.shape[-1])

    assert action_dim == 3

    # 2) Build (num_env, num_obj, 3) by SIM-ID mapping per world
    # Current sim IDs matrix (E, O)
    le = LocalEgoState.from_tensor(env.sim.self_observation_tensor(),
                                   backend=env.backend, device=device)
    sim_ids_mat = le.id.to(torch.long)                                # (E, O)

    # Batch layout per world
    counts = batch_dict['batch_sample_count']                          # e.g., [N_world0, N_world1, ...]
    center_objects_id = torch.as_tensor(batch_dict['input_dict']['center_objects_id'],
                              device=device, dtype=torch.long)         # (SumK,)
    start = 0
    input_dict = batch_dict['input_dict']
    for idx, count in enumerate(counts):
        if count == 0:
            continue
        end = start + count
        wi = input_dict['world_idx'][idx]
        sim_ids_w = center_objects_id[start:end]
        # local mapping: sim_id -> local index in this world
        # build a small dict for O(1) lookup
        ids_w = sim_ids_mat[wi].tolist()
        id2loc = {int(sid): idx for idx, sid in enumerate(ids_w)}
        action = actions_all[start:end]
        # Drop actions onto the correct local slots
        for i in range(count):
            sid = int(sim_ids_w[i].item())
            j = id2loc.get(sid, None)
            assert j is not None
            ret_action[wi, j] = action[i]

        start = end

    return ret_action

def create_infos(trajectories, local_polylines, local_goals, env, waymo_dataset, prior_frame, future_frame, include_goals=False):
    """Creates the scene-level data dictionary required by the WaymoDataset processor."""
    processed_obs = []
    control_agents = env.get_controlled_agents_mask()
    for i in range(len(trajectories)):
        control_mask = control_agents[i].bool()
        full_trajectories = torch.concat(trajectories[i], dim=-2)
        init_mask = full_trajectories[:, 0, -3] == 1
        full_trajectories = full_trajectories[init_mask]
        if include_goals:
            full_goals = torch.concat(local_goals[i], dim=-2)
            goals = full_goals[init_mask]

        control_mask = control_mask[init_mask]
        # Extra guard: drop rows that never had a valid flag set across time
        traj_valid_any = full_trajectories[..., -3].any(dim=1)
        full_trajectories = full_trajectories[traj_valid_any]
        control_mask = control_mask[traj_valid_any]
        if include_goals:
            goals = goals[traj_valid_any]

        # Drop obviously padded agents whose geometry is all zeros at the last history step
        geom_mask = full_trajectories[:, -1, :2].abs().sum(dim=-1) > 1e-3
        full_trajectories = full_trajectories[geom_mask]
        control_mask = control_mask[geom_mask]
        if include_goals:
            goals = goals[geom_mask]

        # because we need to generate predictions, this can't happen 
        # if full_trajectories.shape[1] < prior_frame: continue

        traj = full_trajectories[:, -prior_frame:]
        if include_goals:
            goals = goals[:, -prior_frame:]
        
        current_time_index = prior_frame - 1
        pred_mask = traj[:, current_time_index, -3] == 1
        control_mask = control_mask & pred_mask
        tracks_index = control_mask.nonzero().flatten().cpu().numpy()

        # assert control_mask.any()
        if not control_mask.any(): continue

        localized_polylines = local_polylines[i][init_mask][control_mask]

        obj_types_pre = traj[:, 0, -1].cpu().numpy()
        obj_types = np.array([OBJECT_TYPE_DICT[i] for i in obj_types_pre])
        object_trajectories = None
        if (include_goals): 
            object_trajectories = torch.cat([traj[..., :-3], goals, traj[..., -3].unsqueeze(-1)], dim=-1) # attributes, goals, valid
        else: 
            object_trajectories = traj[..., :-2]

        infos = {
            "scenario_id": "0", 
            "world_idx": i,
            "timestamps_seconds": torch.arange(traj.shape[1]).cpu().numpy()/10,
            "current_time_index": current_time_index, 
            "sdc_track_index": 0, 
            "objects_of_interest": [],
            "tracks_to_predict": {
                "track_index": tracks_index,
                "difficulty": None, 
                "object_type": obj_types[control_mask.cpu().numpy()],
            },
            "track_infos": {
                "object_id": traj[:, 0, -2].cpu().numpy(), 
                "object_type": obj_types, 
                "trajs": object_trajectories.cpu().numpy()
            },
            "dynamic_map_infos": { 
                "lane_id": None, 
                "state": None, 
                "stop_point": None 
            },
            "map_infos": {
                "lane": None, "road_line": None, "road_edge": None, "stop_sign": None, "crosswalk": None, "speed_bump": None,
                "localized_polylines": localized_polylines.cpu().numpy(),
                "localized_polylines_mask": torch.ones_like(localized_polylines[..., 0]).cpu().numpy(),
                "localized_polylines_center": localized_polylines[...,0, :3].cpu().numpy()
            }
        }

        ret = waymo_dataset.create_scene_level_data(None, infos)
        processed_obs.append(ret)

    batch_dict = waymo_dataset.collate_batch(processed_obs)

    # Recompute obj_trajs_mask defensively: mark timesteps invalid if positions are essentially zero.
    # idict = batch_dict.get('input_dict', {})
    # # if 'obj_trajs' in idict:
    #     obj_trajs = idict['obj_trajs']
    #     if isinstance(obj_trajs, torch.Tensor):
    #         pos = obj_trajs[..., :2]
    #         mask = (pos.abs().sum(dim=-1) > 1e-4)
    #         batch_dict['input_dict']['obj_trajs_mask'] = mask
    #     else:
    #         pos = np.asarray(obj_trajs)[..., :2]
    #         mask = np.sum(np.abs(pos), axis=-1) > 1e-4
    #         batch_dict['input_dict']['obj_trajs_mask'] = mask
    return batch_dict

def get_action(
    model, trajectories, local_polylines, 
    local_goals, env, waymo_dataset, prior_frame, 
    future_frame, time_step, action_queue, include_goals=False, *, 
    dynamics_model: str = "delta_local", action_scale: float = 1.0
    ):
    """Processes observations, gets a model prediction, and converts it to a simulator action."""
    batch_dict = create_infos(trajectories, local_polylines, local_goals, env, waymo_dataset, prior_frame, future_frame, include_goals)
    assert batch_dict is not None
    
    batch_dict['input_dict']['obj_trajs_mask'] = batch_dict['input_dict']['obj_trajs_mask'].bool()
    batch_dict['input_dict']['map_polylines_mask'] = batch_dict['input_dict']['map_polylines_mask'].bool()
    
    with torch.no_grad():
        batch_dict = model(batch_dict)

    actions = get_action_from_batch_dict(
        batch_dict=batch_dict, time_step=time_step, env=env, future_frame=future_frame, dynamics_model=dynamics_model, device=batch_dict['pred_trajs'].device
    )

    assert actions.shape[2] == future_frame

    for i in range(future_frame):
        action_queue.put(actions[:, :, i])
    
    return batch_dict

def convert_rollout_to_batch_dict(rollout_states, input_dict, model_config):
    device = rollout_states.device
    N, T, _ = rollout_states.shape
    num_modes = model_config.MOTION_DECODER.NUM_MOTION_MODES

    def rotate2d(xy, ang):
        c = torch.cos(ang); s = torch.sin(ang)
        x = xy[..., 0]; y = xy[..., 1]
        return torch.stack((x*c - y*s, x*s + y*c), dim=-1)

    wy_center = input_dict['center_objects_world'].to(device)  # (N, >=7)
    wy_pos0   = wy_center[:, :2]                               # (N,2)
    wy_yaw0   = wy_center[:, 6]                                # (N,)

    # world -> ego (WAYMO frame)
    xy_world_flat = rollout_states[..., :2].reshape(N*T, 2)
    x0_rep  = wy_pos0[:, 0].repeat_interleave(T)
    y0_rep  = wy_pos0[:, 1].repeat_interleave(T)
    yaw_rep = wy_yaw0.repeat_interleave(T)

    xy_diff  = torch.stack([xy_world_flat[:,0] - x0_rep,
                            xy_world_flat[:,1] - y0_rep], dim=-1)    # (N*T,2)
    xy_local = rotate2d(xy_diff, -yaw_rep).view(N, T, 2)

    local_rollout_states = rollout_states.clone()
    local_rollout_states[..., :2] = xy_local
    local_rollout_states[..., 6]  = rollout_states[..., 6] - wy_yaw0[:, None]
    vel_world_flat = rollout_states[..., 7:9].reshape(N*T, 2)
    vel_local = rotate2d(vel_world_flat, -yaw_rep).view(N, T, 2)
    local_rollout_states[..., 7:9] = vel_local

    # sizes (l,w) from the same Waymo center tensor
    agent_lw = wy_center[:, 3:5]  # (N,2)

    # Reconstruct [x, y, vx, vy, l, w, yaw] in WAYMO ego
    reconstructed_traj = torch.cat([
        local_rollout_states[..., :2],
        local_rollout_states[..., 7:9],
        agent_lw[:, None, :].expand(N, T, 2),
        local_rollout_states[..., 6:7],
    ], dim=-1)  # (N,T,7)

    # Assemble batch
    pred_trajs  = torch.zeros(N, num_modes, T, 7, device=device)
    pred_scores = torch.zeros(N, num_modes, device=device)
    pred_trajs[:, 0] = reconstructed_traj
    pred_scores[:, 0] = 1.0

    batch_sample_count = input_dict.get('batch_sample_count', [N])
    batch_dict = {
        'pred_trajs': pred_trajs,
        'pred_scores': pred_scores,
        'input_dict': input_dict,        # keep original Waymo center/yaw
        'batch_size': len(batch_sample_count),
        'batch_sample_count': batch_sample_count,
        'rollout_states': rollout_states # optional (SIM world), only for debugging
    }
    
    return batch_dict

def build_eval_inputs_from_rollout(
    trajectories,                 # list[num_worlds] of list[ (N_i, T_chunk, F) ] to be cat on dim=1
    takeover_batch_dict,          # the batch_dict captured at time_step == prior_frame
    render_world_idx: int,
    prior_frame: int,
    future_frame: int,
):
    # 1) Take the same input_dict the model saw at takeover
    eval_input_dict = takeover_batch_dict['input_dict']

    # 2) Concatenate your cached per-tick tensors into [N_world, T_total, F]
    full_rollout_per_world = [
        torch.cat(t_list, dim=1) if t_list else torch.empty(0) 
        for t_list in trajectories
    ]
    rollout_tensor = full_rollout_per_world[render_world_idx]    # [N_world, T, F]
    device = rollout_tensor.device

    # 3) Keep only predicted agents for this world (use SIM ids to align order)
    counts = eval_input_dict.get('batch_sample_count', [rollout_tensor.shape[0]])
    start  = int(sum(counts[:render_world_idx])); end = start + counts[render_world_idx]

    obj_ids_all = torch.as_tensor(eval_input_dict['obj_ids'], device=device, dtype=torch.long)
    tip_all     = torch.as_tensor(eval_input_dict['track_index_to_predict'], device=device, dtype=torch.long)

    mask_world  = (tip_all >= start) & (tip_all < end)
    tip_world   = tip_all[mask_world]                      # positions into flattened tracks
    desired_ids = obj_ids_all.index_select(0, tip_world)   # SIM ids in model batch order (this world)

    rollout_ids = rollout_tensor[:, 0, -2].to(torch.long)  # you cached SIM id in features (last-2 index)
    id_to_row   = {int(sid): i for i, sid in enumerate(rollout_ids.tolist())}

    rows, keep = [], []
    for sid in desired_ids.tolist():
        r = id_to_row.get(int(sid))
        if r is not None:
            rows.append(r); keep.append(True)
        else:
            keep.append(False)

    keep_mask    = torch.tensor(keep, device=device, dtype=torch.bool)
    desired_ids  = desired_ids[keep_mask]
    row_indices  = torch.tensor([r for r, k in zip(rows, keep) if k], device=device, dtype=torch.long)
    aligned_roll = rollout_tensor.index_select(0, row_indices)  # [K_world, T, F], same order as model batch

    # 4) Align center_objects_world to that same order
    centers  = eval_input_dict['center_objects_world']  # could be len==SumN or len==K_all
    n_centers, n_sumN, n_Kall = len(centers), len(eval_input_dict['obj_ids']), len(eval_input_dict['track_index_to_predict'])
    centers_t = torch.as_tensor(centers, device=device, dtype=torch.float32)

    if n_centers == n_sumN:
        centers_idx_full = tip_world
    elif n_centers == n_Kall:
        centers_idx_full = mask_world.nonzero(as_tuple=False).squeeze(1)  # positions inside K_all
    else:
        raise RuntimeError(f"Can't align centers: len(centers)={n_centers}, sumN={n_sumN}, K_all={n_Kall}")

    centers_idx_full = centers_idx_full[keep_mask]
    centers_t = centers_t.index_select(0, centers_idx_full)   # [K_world, D]

    # 5) Slice the model-generated part (future starts at prior_frame+1), pad/truncate to future_frame
    gen = aligned_roll[:, prior_frame+1:, :]                  # [K_world, T', F]
    K, Tprime, F = gen.shape
    if Tprime < future_frame:
        pad = torch.zeros(K, future_frame - Tprime, F, device=device)
        final_rollout_states = torch.cat([gen, pad], dim=1)
    else:
        final_rollout_states = gen[:, :future_frame, :]

    # 6) Return the world-sliced, order-aligned input_dict and the rollout states
    eval_input_dict_world = dict(eval_input_dict)             # shallow copy
    eval_input_dict_world['center_objects_world']   = centers_t
    eval_input_dict_world['batch_sample_count']     = [centers_t.shape[0]]
    eval_input_dict_world['obj_ids']                = desired_ids.detach().cpu().numpy()
    eval_input_dict_world['track_index_to_predict'] = tip_world[keep_mask].detach().cpu().numpy()

    return eval_input_dict_world, final_rollout_states

def _normalize_input_dict_to_K(input_dict):
    """
    Ensure all per-object fields in input_dict are aligned to K predicted rows
    and share the same order as pred_trajs (i.e., obj_ids length K).
    Assumes:
      - input_dict['obj_ids'] is already (K,) with SIM IDs for predicted tracks
      - input_dict may still contain world-wide arrays with leading dim N_all
      - input_dict may contain center_objects_id (N_all,) we can use for mapping
    Returns a shallow-copied dict with sliced/tidied tensors.
    """

    out = dict(input_dict)  # shallow copy
    pred_ids = out['obj_ids']                      # (K,)  SIM IDs for predicted tracks
    pred_ids_t = pred_ids if isinstance(pred_ids, torch.Tensor) else torch.as_tensor(pred_ids)

    # Figure out the "world" row order to map from (prefer center_objects_id if present)
    world_ids_src = None
    if 'center_objects_id' in out:
        world_ids_src = out['center_objects_id']
    elif 'obj_trajs_last_pos' in out:
        # fallback: many exports include per-object last_pos alongside ids elsewhere
        # but you already have center_objects_id, so this is just a guard
        pass

    # If we have a world-wide id list, build an index map: pred_ids -> indices in world arrays
    index_in_world = None
    if world_ids_src is not None:
        wids = world_ids_src if isinstance(world_ids_src, torch.Tensor) else torch.as_tensor(world_ids_src)
        wids = wids.long().view(-1)  # (N_all,)
        pid  = pred_ids_t.long().view(-1)  # (K,)

        # map each pred id to its first matching row in wids
        # (vectorized "isin" argmax trick)
        eq = (pid[:, None] == wids[None, :])       # (K, N_all)
        if eq.any():
            # take the first match per pred id
            index_in_world = eq.float().argmax(dim=1)  # (K,)
        else:
            index_in_world = None  # no matches; we'll just trust fields that are already K
    # Helper to slice any tensor/list whose leading dim equals N_all
    def _maybe_slice(v):
        if index_in_world is None:
            return v
        if isinstance(v, torch.Tensor):
            if v.dim() >= 1 and v.size(0) == wids.numel():
                return v.index_select(0, index_in_world.to(v.device))
            return v
        if isinstance(v, (list, tuple)) and len(v) == int(wids.numel()):
            return type(v)(v[int(i)] for i in index_in_world.tolist())
        return v

    # Pass 1: slice every value whose leading dim is N_all -> to K
    if index_in_world is not None:
        for k in list(out.keys()):
            out[k] = _maybe_slice(out[k])

    # Pass 1b: slice second dimension if it matches N_all (e.g., obj_trajs KxN_all)
    def _maybe_slice_second(v):
        if index_in_world is None:
            return v
        if isinstance(v, torch.Tensor):
            if v.dim() >= 2 and v.size(1) == wids.numel():
                return v.index_select(1, index_in_world.to(v.device))
            return v
        if isinstance(v, np.ndarray):
            if v.ndim >= 2 and v.shape[1] == wids.numel():
                return v[:, index_in_world.cpu().numpy()]
            return v
        if isinstance(v, list) and len(v) == int(wids.numel()):
            return [v[int(i)] for i in index_in_world.tolist()]
        if isinstance(v, list) and v and isinstance(v[0], (list, tuple)) and len(v[0]) == int(wids.numel()):
            return [ [row[int(i)] for i in index_in_world.tolist()] for row in v ]
        return v

    if index_in_world is not None:
        for k in list(out.keys()):
            out[k] = _maybe_slice_second(out[k])

    # Pass 2: enforce canonical K-aligned fields
    # After slicing, these should all be length K and mutually consistent
    out['obj_ids'] = pred_ids_t.view(-1)  # keep the predicted ids as the source of truth
    out['track_index_to_predict'] = torch.arange(pred_ids_t.numel(), dtype=torch.long, device=pred_ids_t.device)
    if 'center_objects_id' in out:
        out['center_objects_id'] = pred_ids_t.view(-1)

    return out

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

# --- Snapshot: world 10-D + sim IDs (unchanged, just tidy) ---
def _snapshot_world10_and_ids(env, world_idx, device):
    ge = GlobalEgoState.from_tensor(
        env.sim.absolute_self_observation_tensor(), backend=env.backend, device=device
    )
    le = LocalEgoState.from_tensor(
        env.sim.self_observation_tensor(), backend=env.backend, device=device
    )
    typ = env.sim.info_tensor().to_torch()[..., -1]  # (world, agent)
    vx  = le.speed * torch.cos(ge.rotation_angle)
    vy  = le.speed * torch.sin(ge.rotation_angle)
    valid = ((typ != 0).bool() & (abs(ge.pos_x) < 1_000)).int()

    box = torch.stack([
        ge.pos_x[world_idx], ge.pos_y[world_idx],
        torch.zeros_like(ge.pos_y[world_idx]),
        ge.vehicle_length[world_idx], ge.vehicle_width[world_idx], ge.vehicle_height[world_idx],
        ge.rotation_angle[world_idx],
        vx[world_idx], vy[world_idx],
        valid[world_idx]
    ], dim=-1)  # (A,10)

    ids = le.id[world_idx].to(torch.long)  # (A,)
    return box, ids


# put near the top of build_gt_window_posthoc or as a file-level helper
def _normalize_object_types(center_types, OBJECT_TYPE_DICT, to_numpy):
    arr = to_numpy(center_types)
    # If numeric (int/uint/float castable), map to strings just like create_infos
    if hasattr(arr, "dtype") and arr.dtype.kind in ("i", "u", "f"):
        return np.array([OBJECT_TYPE_DICT[int(x)] for x in arr], dtype=object)
    # If strings or objects, assume already in "TYPE_*" format
    return arr

def sanitize_gt_tensor(gt_tensor):
    """Sanitizes a ground truth tensor (K, T, 10) by forward-filling invalid steps."""
    sanitized = gt_tensor.copy() # Input is a numpy array
    is_valid = sanitized[..., 9] > 0.5
    K, T, F = sanitized.shape
    for k in range(K):
        last_valid_pos = None
        # Find the last valid position in the whole trajectory to start with
        valid_indices = np.where(is_valid[k, :])[0]
        if valid_indices.size > 0:
            last_valid_pos = sanitized[k, valid_indices[-1], :2].copy()

        # Forward-fill from the beginning
        for t in range(T):
            if is_valid[k, t]:
                last_valid_pos = sanitized[k, t, :2].copy()
            elif last_valid_pos is not None:
                sanitized[k, t, :2] = last_valid_pos # Fill position
                sanitized[k, t, 7:9] = 0.0          # Zero out velocity
                sanitized[k, t, 9] = 0.0           # Mark as invalid
    return sanitized

def build_gt_window_posthoc(
    env, waymo_dataset, takeover_batch_dict, trajectories,
    prior_frame, future_frame, render_world_idx, device,
    strict=False, OBJECT_TYPE_DICT=None
):
    import numpy as np
    import torch

    def to_numpy(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    Th, Tf = int(prior_frame), int(future_frame)
    t0     = Th - 1
    T_needed = t0 + Tf

    # 1) reset + expert replay to build world 10D timeline
    env.reset()
    expert_actions, _, _, _ = env.get_expert_actions()

    boxes_list, ids_list = [], []
    b0, i0 = _snapshot_world10_and_ids(env, render_world_idx, device)
    boxes_list.append(b0.detach().cpu().numpy())
    ids_list.append(i0.detach().cpu().numpy().astype(np.int64))
    for t in range(T_needed):
        env.step_dynamics(expert_actions[:, :, t, :])
        bt, it = _snapshot_world10_and_ids(env, render_world_idx, device)
        boxes_list.append(bt.detach().cpu().numpy())
        ids_list.append(it.detach().cpu().numpy().astype(np.int64))

    id2row_per_frame = [{int(i): r for r, i in enumerate(ids_t)} for ids_t in ids_list]

    # 2) pick K agents via track_index_to_predict from takeover_batch_dict
    tip         = to_numpy(takeover_batch_dict['input_dict']['track_index_to_predict']).astype(np.int64)
    obj_ids_all = to_numpy(takeover_batch_dict['input_dict']['obj_ids']).astype(np.int64)
    obj_ids     = obj_ids_all[tip]  # (K,)

    raw_types   = takeover_batch_dict['input_dict']['center_objects_type']
    obj_types   = _normalize_object_types(raw_types, OBJECT_TYPE_DICT, to_numpy)  # strings if needed
    if obj_types.shape[0] != obj_ids.shape[0]:
        obj_types = obj_types[: obj_ids.shape[0]]
    assert obj_types.shape[0] == obj_ids.shape[0], "center_objects_type must align with K obj_ids"

    polys = to_numpy(takeover_batch_dict['input_dict']['map_polylines'])

    # 3) slice the (Th + Tf) window centered at t0
    start_hist, end_hist = t0 - (Th - 1), t0 + 1
    start_fut,  end_fut  = t0 + 1,           t0 + 1 + Tf
    assert start_hist >= 0, "Not enough history for prior_frame."

    K = int(obj_ids.shape[0])
    world_series   = np.zeros((K, Th + Tf, 10), dtype=np.float32)
    missing_counts = np.zeros((K,), dtype=np.int32)

    for b, oid in enumerate(obj_ids.tolist()):
        last_vec = None
        rel = 0
        for t in range(start_hist, end_fut):
            m = id2row_per_frame[t].get(int(oid))
            if m is None:
                missing_counts[b] += 1
                vec = (last_vec.copy() if last_vec is not None else np.zeros((10,), dtype=np.float32))
                vec[-1] = 0.0  # valid flag off
            else:
                vec = boxes_list[t][m].astype(np.float32)
                last_vec = vec
            world_series[b, rel, :] = vec
            rel += 1

    if strict and np.any(missing_counts > 0):
        raise KeyError(f"Missing frames per agent: {missing_counts.tolist()}")

    # --- START OF FIX ---
    # Pre-filter agents that are not valid at the takeover time step (t0)
    # to ensure we don't pass invalid data to the WaymoDataset processor.
    is_valid_at_takeover = world_series[:, t0, 9] > 0.5
    
    valid_obj_ids = obj_ids[is_valid_at_takeover]
    valid_obj_types = obj_types[is_valid_at_takeover]
    valid_world_series = world_series[is_valid_at_takeover]
    
    # If no agents are valid at takeover, return early with an empty pack
    if len(valid_obj_ids) == 0:
        return { "idict": {}, "batch_size": 0, "batch_sample_count": [0] }

    valid_track_indices = np.arange(len(valid_obj_ids), dtype=np.int64)
    sanitized_world_series = sanitize_gt_tensor(valid_world_series)
    K = len(valid_obj_ids)
    # --- END OF FIX ---
    print(f"DEBUG: sanitized_world_series.shape = {sanitized_world_series.shape}")
    print(sanitized_world_series[0][0])

    # 4) infos -> create_scene_level_data -> **collate_batch** (Waymo-style)
    infos = {
        "scenario_id": "sim_replay",
        "timestamps_seconds": (np.arange(Th + Tf, dtype=np.float32) / 10.0),
        "current_time_index": Th - 1,                # anchor at t0
        "sdc_track_index": 0,
        "objects_of_interest": [],
        "tracks_to_predict": {
            "track_index": valid_track_indices,
            "difficulty": None,
            "object_type": valid_obj_types,
        },
        "track_infos": {
            "object_id": valid_obj_ids,
            "object_type": valid_obj_types,
            "trajs": sanitized_world_series,  # (K_valid, Th+Tf, 10) world 10D @ 10Hz
        },
        "dynamic_map_infos": {"lane_id": None, "state": None, "stop_point": None},
        "map_infos": {
            "lane": None, "road_line": None, "road_edge": None, "stop_sign": None,
            "crosswalk": None, "speed_bump": None,
            "localized_polylines": polys,
            "localized_polylines_mask": np.ones(polys.shape[:-1], dtype=np.float32),
            "localized_polylines_center": polys[..., 0, :3],
        },
    }

    print(f"DEBUG: waymo_dataset.include_goals = {waymo_dataset.include_goals}")
    print(f"DEBUG: waymo_dataset.CMTR = {waymo_dataset.CMTR}")
    waymo_dataset.CMTR = False
    print(f"DEBUG: waymo_dataset.CMTR = {waymo_dataset.CMTR}")
    flat = waymo_dataset.create_scene_level_data(None, infos)

    print("\n" + "="*80)
    print("AFTER create_scene_level_data (BEFORE collate_batch)")
    print("="*80)
    print(f"obj_trajs shape: {flat['obj_trajs'].shape}")
    print(f"track_index_to_predict: {flat['track_index_to_predict']}")
    print(f"Expected: (K={K}, num_objects, T, 29) where K is agents in this world")
    print("="*80 + "\n")

    waymo_dataset.CMTR = False

    if 'obj_trajs' in flat and flat['obj_trajs'].shape[-1] > 29:
            print(f"DEBUG: Stripping obj_trajs from {flat['obj_trajs'].shape[-1]} to 29 features")
            # Keep only the first 29 features
            flat['obj_trajs'] = flat['obj_trajs'][..., :29]

    if 'obj_trajs' in flat:
        print(f"DEBUG: flat['obj_trajs'].shape after stripping = {flat['obj_trajs'].shape}")

    #bat  = waymo_dataset.collate_batch([flat])
    # idict = bat["input_dict"]
    idict = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for key, val in flat.items():
        if key in {'center_objects_type', 'scenario_id', 'obj_types'}:
            idict[key] = val  # Keep strings/object arrays as-is
        elif isinstance(val, np.ndarray):
            idict[key] = torch.from_numpy(val).to(device)
        elif isinstance(val, torch.Tensor):
            idict[key] = val.to(device)
        else:
            idict[key] = val


    # 5) convenience slices
    anchor_world   = idict["center_objects_world"]
    gt_world_full  = idict["center_gt_trajs_src"]
    center_ids     = idict["center_objects_id"]
    center_types   = idict["center_objects_type"]
    scenario_ids   = idict["scenario_id"]
    curr_idx       = int(infos["current_time_index"])

    if isinstance(gt_world_full, torch.Tensor):
        gt_world_future_xy = gt_world_full[:, Th:Th+Tf, :2] if gt_world_full.shape[1] != Tf else gt_world_full[:, :, :2]
    else:
        gt_world_future_xy = (gt_world_full[:, Th:Th+Tf, :2] if gt_world_full.shape[1] != Tf
                              else gt_world_full[:, :, :2])
    
    return {
        # Waymo-style, already collated:
        "idict": idict,
        "batch_size": 1,
        "batch_sample_count": [K],
        # Handy extras:
        "prior_frame": Th, "future_frame": Tf, "dt_hz": 10,
        "current_time_index": curr_idx,
        "missing_counts": missing_counts[is_valid_at_takeover],
        # Convenience fields (for debugging / optional scoring):
        "anchor_world": anchor_world,
        "gt_world_full": gt_world_full,
        "gt_world_future_xy": gt_world_future_xy,
        "center_objects_id": center_ids,
        "center_objects_type": center_types,
        "scenario_id": scenario_ids,
    }

def get_takeover_ids_per_world(takeover_batch_dict, num_worlds, device):
    """Extracts the list of agent IDs for each world from the takeover batch_dict."""
    takeover_k_ids_per_world = [[] for _ in range(num_worlds)]
    
    with torch.no_grad():
        inp = takeover_batch_dict['input_dict']
        counts = takeover_batch_dict.get('batch_sample_count', [])
        if not counts: return takeover_k_ids_per_world

        tip_all = torch.as_tensor(inp['track_index_to_predict'], device=device, dtype=torch.long)
        obj_ids_all = torch.as_tensor(inp['obj_ids'], device=device, dtype=torch.long)

        start_idx = 0
        for i in range(num_worlds):
            end_idx = start_idx + counts[i]
            world_k_ids = obj_ids_all[tip_all[start_idx:end_idx]]
            takeover_k_ids_per_world[i] = world_k_ids
            start_idx = end_idx
            
    return takeover_k_ids_per_world



def sanitize_collected_trajectory(raw_trajectory_tensor, k_ids_to_track, prior_frame, device):
    """
    Sanitizes a raw trajectory tensor by aligning to takeover agents
    and robustly forward-filling invalid steps.
    """
    if raw_trajectory_tensor.numel() == 0 or len(k_ids_to_track) == 0:
        # If there's no data, return an empty tensor with the correct number of agents
        # but zero timesteps. We assume a feature size of 12 based on the snapshot function.
        return torch.empty(len(k_ids_to_track), 0, 12, device=device)

    N, T, F = raw_trajectory_tensor.shape
    K = len(k_ids_to_track)

    # Create a zero-filled tensor with the correct final shape (K agents)
    sanitized = torch.zeros(K, T, F, device=device, dtype=raw_trajectory_tensor.dtype)

    raw_ids = raw_trajectory_tensor[:, 0, -2].long()
    id_to_row_map = {int(sid.item()): i for i, sid in enumerate(raw_ids)}

    # Find which of the tracked agents are present and copy their data
    for i, kid in enumerate(k_ids_to_track):
        raw_row_idx = id_to_row_map.get(int(kid.item()))
        if raw_row_idx is not None:
            sanitized[i, :, :] = raw_trajectory_tensor[raw_row_idx, :, :]

    # Now, perform the forward-filling logic on the full (K, T, F) tensor
    is_valid = sanitized[..., 9] > 0.5

    for n in range(K):
        last_valid_pos = None
        history_indices = torch.where(is_valid[n, :prior_frame])[0]
        if len(history_indices) > 0:
            last_valid_idx = history_indices[-1]
            last_valid_pos = sanitized[n, last_valid_idx, :2].clone()

        for t in range(T):
            if is_valid[n, t]:
                last_valid_pos = sanitized[n, t, :2].clone()
            elif last_valid_pos is not None:
                # Fill missing position, zero out velocity, and mark as invalid
                sanitized[n, t, :2] = last_valid_pos
                sanitized[n, t, 7:9] = 0.0
                sanitized[n, t, 9] = 0.0
    
    return sanitized

def _snapshot_and_sanitize_world(env, world_idx, tracked_ids, last_valid_states, device):
    """Snapshots, aligns, and sanitizes the state for a single step by forward-filling."""
    box_all, ids_all = _snapshot_world10_and_ids(env, world_idx, device)
    id_to_row = {int(sid.item()): i for i, sid in enumerate(ids_all)}
    K = len(tracked_ids)
    sanitized_boxes = torch.zeros(K, 1, 12, device=device, dtype=torch.float32)
    for i, sid_tensor in enumerate(tracked_ids):
        sid = int(sid_tensor.item())
        row_idx = id_to_row.get(sid)
        current_box_10d = box_all[row_idx] if row_idx is not None else None
        is_current_step_valid = current_box_10d is not None and current_box_10d[9] > 0.5
        if is_current_step_valid:
            full_state_12d = torch.cat([ current_box_10d, torch.tensor([sid, 7.0], device=device) ], dim=-1)
            last_valid_states[sid] = full_state_12d
            sanitized_boxes[i, 0, :] = full_state_12d
        elif sid in last_valid_states:
            stale_state = last_valid_states[sid].clone()
            stale_state[7:9] = 0.0
            stale_state[9] = 0.0
            sanitized_boxes[i, 0, :] = stale_state
        else:
            sanitized_boxes[i, 0, :] = 0.0
    return sanitized_boxes, last_valid_states

def merge_worlds_to_batch(all_predictions, all_gt_data, takeover_batch_dict, device):
    """
    Merge per-world predictions and GT back into a single multi-world batch.
    
    Args:
        all_predictions: List of per-world prediction dicts
        all_gt_data: List of per-world GT dicts
        takeover_batch_dict: Original multi-world batch from takeover
        device: torch device
    
    Returns:
        eval_batch_dict: Single batch dict with all worlds
    """
    batch_size = len(all_predictions)
    batch_sample_count = [pred['input_dict']['batch_sample_count'][0] 
                         for pred in all_predictions]
    total_agents = sum(batch_sample_count)
    
    print(f"\n=== merge_worlds_to_batch ===")
    print(f"Merging {batch_size} worlds")
    print(f"batch_sample_count: {batch_sample_count}")
    print(f"Total agents: {total_agents}")
    
    # Concatenate predictions
    pred_trajs_list = [p['pred_trajs'] for p in all_predictions]
    pred_scores_list = [p['pred_scores'] for p in all_predictions]
    
    merged_pred_trajs = torch.cat(pred_trajs_list, dim=0)  # (total_agents, M, T, 7)
    merged_pred_scores = torch.cat(pred_scores_list, dim=0)  # (total_agents, M)
    
    print(f"merged_pred_trajs shape: {merged_pred_trajs.shape}")
    print(f"merged_pred_scores shape: {merged_pred_scores.shape}")
    
    # Merge input_dicts (GT data)
    merged_input_dict = {}
    
    # Handle per-agent fields (concatenate)
    for key in ['center_objects_world', 'center_objects_id', 'center_objects_type',
                'center_gt_trajs_src', 'obj_ids', 'scenario_id']:
        if key in all_gt_data[0]['idict']:
            vals = [gt['idict'][key] for gt in all_gt_data]
            
            if isinstance(vals[0], torch.Tensor):
                merged_input_dict[key] = torch.cat(vals, dim=0)
            elif isinstance(vals[0], np.ndarray):
                merged_input_dict[key] = np.concatenate(vals, axis=0)
            else:
                # For lists/strings
                merged_input_dict[key] = np.concatenate(vals, axis=0)
    
    # Handle per-world fields (keep from takeover_batch_dict)
    for key in ['obj_trajs', 'obj_trajs_mask', 'obj_trajs_pos', 'obj_trajs_last_pos',
                'obj_types', 'map_polylines', 'map_polylines_mask', 'map_polylines_center',
                'obj_trajs_future_state', 'obj_trajs_future_mask']:
        if key in takeover_batch_dict['input_dict']:
            merged_input_dict[key] = takeover_batch_dict['input_dict'][key]
    
    # Add track_index_to_predict (flattened indices)
    merged_input_dict['track_index_to_predict'] = np.arange(total_agents)
    
    eval_batch_dict = {
        'batch_size': batch_size,
        'batch_sample_count': batch_sample_count,
        'input_dict': merged_input_dict,
        'pred_trajs': merged_pred_trajs,
        'pred_scores': merged_pred_scores,
        'dt': torch.tensor(0.1, device=device),
    }
    
    # Copy forward_ret_dict if present
    if 'forward_ret_dict' in all_predictions[0]:
        eval_batch_dict['forward_ret_dict'] = all_predictions[0]['forward_ret_dict']
    
    print(f"=== Merge complete ===\n")
    
    return eval_batch_dict

def extract_single_world_from_batch(multi_world_batch_dict, world_idx, device):
    """
    Extract a single world's data from a multi-world batch_dict.
    
    This creates a new batch_dict that looks like it only has one world,
    which makes it compatible with functions expecting single-world batches.
    
    Args:
        multi_world_batch_dict: The full multi-world batch from takeover
        world_idx: Which world to extract (0 to num_worlds-1)
        device: torch device
    
    Returns:
        single_world_batch_dict: A batch_dict with batch_size=1
    """
    inp = multi_world_batch_dict['input_dict']
    counts = multi_world_batch_dict['batch_sample_count']
    
    # Calculate slice bounds
    start_idx = sum(counts[:world_idx])
    end_idx = start_idx + counts[world_idx]
    K = counts[world_idx]
    
    # Create single-world input_dict
    single_world_input = {}
    
    # Slice per-agent fields
    for key in ['center_objects_world', 'center_objects_id', 'center_objects_type',
                'center_gt_trajs_src', 'obj_ids', 'scenario_id']:
        if key in inp:
            val = inp[key]
            if isinstance(val, torch.Tensor):
                single_world_input[key] = val[start_idx:end_idx]
            elif isinstance(val, np.ndarray):
                single_world_input[key] = val[start_idx:end_idx]
            else:
                single_world_input[key] = val[start_idx:end_idx]
    
    # Keep scene-level fields as-is (shared across all agents)
    for key in ['obj_trajs', 'obj_trajs_mask', 'obj_trajs_pos', 'obj_trajs_last_pos',
                'obj_types', 'map_polylines', 'map_polylines_mask', 'map_polylines_center',
                'obj_trajs_future_state', 'obj_trajs_future_mask']:
        if key in inp:
            single_world_input[key] = inp[key]
    
    # Reset track_index_to_predict to local indices [0, 1, 2, ..., K-1]
    single_world_input['track_index_to_predict'] = np.arange(K)
    
    # CRITICAL: Add batch_sample_count to input_dict (not just top-level)
    # build_eval_inputs_from_rollout looks for it here!
    single_world_input['batch_sample_count'] = [K]
    
    # Create single-world batch_dict
    single_world_batch_dict = {
        'batch_size': 1,
        'batch_sample_count': [K],
        'input_dict': single_world_input,
    }
    
    # Copy other fields if present
    for key in ['forward_ret_dict', 'pred_trajs', 'pred_scores', 'dt']:
        if key in multi_world_batch_dict:
            if key in ['pred_trajs', 'pred_scores']:
                # Slice predictions if they exist
                single_world_batch_dict[key] = multi_world_batch_dict[key][start_idx:end_idx]
            else:
                single_world_batch_dict[key] = multi_world_batch_dict[key]
    
    return single_world_batch_dict
