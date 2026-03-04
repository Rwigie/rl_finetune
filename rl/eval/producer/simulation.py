import torch
from pathlib import Path
import logging
import mediapy as media
from tqdm import tqdm
import numpy as np
import os
import builtins

# Absolute imports
from cmtr_bc.waymo.waymo_dataset import WaymoDataset
from gpudrive.visualize.utils import img_from_fig
from gpudrive.datatypes.observation import GlobalEgoState, LocalEgoState
from gpudrive.datatypes.roadgraph import LocalRoadGraphPoints
from mtr.utils import common_utils
from queue import Queue

# Import helpers from our new producer library
from eval.producer.data_utils import (
    get_action,
    build_eval_inputs_from_rollout,
    convert_rollout_to_batch_dict,
    build_gt_window_posthoc,
    _normalize_input_dict_to_K,
    get_takeover_ids_per_world,
    sanitize_collected_trajectory,
    _snapshot_and_sanitize_world
)

DEBUG_MODE = os.getenv("EVAL_DEBUG", "0").lower() in ("1", "true", "yes", "on")
debug_print = builtins.print if DEBUG_MODE else (lambda *args, **kwargs: None)
print = debug_print

# MODIFICATION: The function now accepts the pre-initialized `env` and `live_dataset_processor`
def run_closed_loop_rollout(
        model, dataloader_cfg, eval_cfg, device, 
        logger, env, live_dataset_processor, make_video,
        future_frame=1, partial_results_dir=None,
    ):
    prior_frame = dataloader_cfg['prior_frame']
    # For multi-batch runs, we typically only render the first batch (world 0) for the video
    render_world_idx = [i for i in range(5)]
    frames = {f"env_{i}": [] for i in render_world_idx}
    include_goals = False

    # --- Start of the 4-Phase Rollout Logic ---
    env.reset() 
    trajectories = [[] for _ in range(env.num_worlds)]
    local_polylines = None
    expert_actions, expert_positions, expert_vels, expert_yaws = env.get_expert_actions()

    def collate_trajectories():
        nonlocal local_polylines
        global_ego = GlobalEgoState.from_tensor(abs_self_obs_tensor=env.sim.absolute_self_observation_tensor(), backend=env.backend, device=device)
        local_ego = LocalEgoState.from_tensor(self_obs_tensor=env.sim.self_observation_tensor(), backend=env.backend, device=device)
        roadgraph = LocalRoadGraphPoints.from_tensor(local_roadgraph_tensor=env.sim.agent_roadmap_tensor(), backend=env.backend, device=env.device)
        type_ = env.sim.info_tensor().to_torch()[..., -1]
        vel_x = local_ego.speed * torch.cos(global_ego.rotation_angle)
        vel_y = local_ego.speed * torch.sin(global_ego.rotation_angle)
        roadgraph.one_hot_encode_road_point_types()
        for i in range(env.num_worlds):
            traj_lst = [
                global_ego.pos_x[i].to(device).unsqueeze(-1),
                global_ego.pos_y[i].to(device).unsqueeze(-1),
                torch.zeros_like(global_ego.pos_y[i].to(device).unsqueeze(-1)),
                global_ego.vehicle_length[i].to(device).unsqueeze(-1),
                global_ego.vehicle_width[i].to(device).unsqueeze(-1),
                global_ego.vehicle_height[i].to(device).unsqueeze(-1),
                global_ego.rotation_angle[i].to(device).unsqueeze(-1),
                vel_x[i].to(device).unsqueeze(-1),
                vel_y[i].to(device).unsqueeze(-1),
                ((type_[i] != 0).bool() & (abs(global_ego.pos_x[i]) < 1_000)).int().unsqueeze(-1),
                local_ego.id[i].int().to(device).unsqueeze(-1),
                type_.to(device)[i].unsqueeze(-1)
            ]

            traj = torch.concat(traj_lst, dim=-1)
            trajectories[i].append(traj.unsqueeze(1))
            # trajectories[i] = trajectories[i][max(0, len(trajectories[i]) - prior_frame):]

        polylines = torch.concat([
            roadgraph.x.unsqueeze(-1),
            roadgraph.y.unsqueeze(-1),
            torch.zeros_like(roadgraph.x.unsqueeze(-1)),
            roadgraph.segment_length.unsqueeze(-1),
            roadgraph.segment_width.unsqueeze(-1),
            roadgraph.orientation.unsqueeze(-1),
            roadgraph.type
        ], dim=-1).unsqueeze(-2)

        local_polylines = polylines


    logger.debug(f"Running history phase for {prior_frame} steps...")
    for time_step in range(prior_frame):
        collate_trajectories()
        env.step_dynamics(expert_actions[:, :, time_step, :])

    prediction_trajectories = [{} for i in range(env.num_worlds)]

    def update_prediction_trajectory(batch_dict, time, future_frame): 
        input_dict = batch_dict['input_dict']
        all_obj_ids = torch.from_numpy(input_dict['center_objects_id'])
        start = 0
        for i, world_idx in enumerate(input_dict['world_idx']): 
            end = start + batch_dict['batch_sample_count'][i]
            obj_ids = all_obj_ids[start:end]
            for oid in obj_ids:
                oid = int(oid)
                odict = prediction_trajectories[world_idx]
                times = [i + time for i in range(future_frame)]
                if oid in odict:
                    odict[oid].extend(times)
                else: 
                    odict[oid] = times
            start = end

    logger.debug(f"Running iterative closed-loop phase...")
    action_queue = Queue()
    for time_step in range(prior_frame, env.episode_len):
        assert local_polylines is not None
        collate_trajectories()
        if action_queue.empty(): 
            batch_dict = get_action(
                model=model, trajectories=trajectories, local_polylines=local_polylines, 
                local_goals=None, env=env, waymo_dataset=live_dataset_processor,
                prior_frame=prior_frame, future_frame=future_frame, time_step=time_step, include_goals=include_goals, 
                action_queue=action_queue,
            )
            update_prediction_trajectory(batch_dict, time_step, future_frame)        

        action = action_queue.get()
        env.step_dynamics(action)
        # Only render video for the first batch
        if make_video and eval_cfg.batch_idx == 0:
            figs = env.vis.plot_simulator_state(env_indices=render_world_idx, time_steps=[time_step] * len(render_world_idx), zoom_radius=100, plot_log_replay_trajectory=True)
            for i, wi in enumerate(render_world_idx):
                frames[f"env_{wi}"].append(img_from_fig(figs[i])) 

        torch.cuda.empty_cache()

        if env.get_dones().all():
            logger.debug(f"All agents finished. Stopping rollout early at future step {time_step+1}.")
            break
            
    logger.debug("Rollout complete. Assembling final evaluation package...")

    if make_video: 
        for key in frames.keys(): 
            media.write_video(partial_results_dir / f"video_rollout_{key}.mp4", frames[key], fps=15)

    pred_dict_list = []
    local_ego = LocalEgoState.from_tensor(self_obs_tensor=env.sim.self_observation_tensor(), backend=env.backend)
    global_ego = GlobalEgoState.from_tensor(abs_self_obs_tensor=env.sim.absolute_self_observation_tensor(), backend=env.backend)
    object_type_dict = {
        0: 'TYPE_UNSET',
        7: 'TYPE_VEHICLE',
        8: 'TYPE_PEDESTRIAN',
        9: 'TYPE_CYCLIST',
        4: 'TYPE_OTHER'
    }

    vehicle_length = global_ego.vehicle_length.cpu().unsqueeze(-1)
    vehicle_width = global_ego.vehicle_width.cpu().unsqueeze(-1)
    vehicle_height = global_ego.vehicle_height.cpu().unsqueeze(-1)
    types = env.sim.info_tensor().to_torch()[..., -1]
    min_ts = float('inf')
    for wi in range(env.num_worlds): 
        cur_scene_pred_list = []
        id2idx = {oid.item() : idx for idx, oid in enumerate(local_ego.id[wi])}
        pred_trajs_all = torch.stack(trajectories[wi]).cpu() # (time_frame, obj_count, 1, D)
        for obj_id, time_steps in prediction_trajectories[wi].items():
            if (time_steps[0] != prior_frame): continue
            idx = id2idx[obj_id]
            time_steps = torch.Tensor(time_steps).int()
            gt_pos = expert_positions[wi][idx].cpu()
            gt_vel = expert_vels[wi][idx].cpu()
            gt_yaw = expert_yaws[wi][idx].cpu()
            padding = torch.ones_like(gt_yaw)
            dx = vehicle_length[wi][idx].expand(gt_pos.shape[0], 1)
            dy = vehicle_width[wi][idx].expand(gt_pos.shape[0], 1)
            dz = vehicle_height[wi][idx].expand(gt_pos.shape[0], 1)
            valid = ((abs(gt_pos[..., 0]) < 1_000) & (abs(gt_pos[..., 1]) < 1_000)).unsqueeze(-1).int().cpu()
            gt_trajs = torch.concat([gt_pos, padding, dx, dy, dz, gt_yaw, gt_vel, valid], dim=-1)
            if len(time_steps) > 1: 
                assert (time_steps[1:] - time_steps[:-1]).max() <= 1
            pred_trajs = pred_trajs_all[time_steps, idx].squeeze(1).unsqueeze(0)[..., :2] # (1, times, 2)
            single_pred_dict = {
                'scenario_id': "0",
                'pred_trajs': pred_trajs.cpu(),
                'pred_scores': torch.ones((1,)).cpu(),
                'object_id': obj_id,
                'object_type': object_type_dict[types[wi][idx].cpu().item()],
                'gt_trajs': gt_trajs.cpu()
            }
            min_ts = min(min_ts, len(time_steps))
            cur_scene_pred_list.append(single_pred_dict)
        pred_dict_list.append(cur_scene_pred_list)



    return pred_dict_list