import pickle
import torch
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import glob
import copy
import os
import builtins

from cmtr_bc.batch_dict_visualization import plot_scenario, plot_decoder_attention

DEBUG_MODE = os.getenv("EVAL_DEBUG", "0").lower() in ("1", "true", "yes", "on")
debug_print = builtins.print if DEBUG_MODE else (lambda *args, **kwargs: None)
print = debug_print

def load_rollout_data(output_path: Path):
    """
    Loads and aggregates rollout data from a directory of partial .pkl files.
    The `output_path` is used to locate the `partial_results` directory.
    """
    # The producer now saves results in a subdirectory.
    partial_results_dir = output_path.parent / "partial_results"
    if not partial_results_dir.is_dir():
        # This provides backward compatibility for the old single-file format.
        if output_path.exists():
            with open(output_path, "rb") as f:
                data = pickle.load(f)
            return [data] if isinstance(data, dict) else data
        raise FileNotFoundError(f"Partial results directory not found at: {partial_results_dir}")

    # Use glob to find all partial result files.
    pkl_files = sorted(glob.glob(str(partial_results_dir / "batch_*.pkl")))
    if not pkl_files:
        raise FileNotFoundError(f"No partial .pkl files found in {partial_results_dir}")

    all_results = []
    print(f"Found {len(pkl_files)} partial result files to load.")
    for pkl_file in pkl_files:
        with open(pkl_file, "rb") as f:
            # Each file now contains a single dictionary for one batch.
            data = pickle.load(f)
            all_results.append(data)
    
    return all_results

def normalize_producer_package(batch, Th, Tf):
    """
    Ensures the loaded batch has single-scene semantics and aligns the GT
    trajectory length to the actual rollout length.
    """
    gt_src = batch["input_dict"]["center_gt_trajs_src"]
    
    # Align GT to the true Th+Tf (history + actual future)
    if gt_src.shape[1] != Th + Tf:
        batch["input_dict"]["center_gt_trajs_src"] = gt_src[:, :Th+Tf, :]
        
    B = batch["pred_trajs"].shape[0]
    batch["batch_size"] = 1
    batch["batch_sample_count"] = [int(B)]
    print(batch["batch_sample_count"])
    if "track_index_to_predict" not in batch["input_dict"]:
        batch["input_dict"]["track_index_to_predict"] = torch.arange(B, dtype=torch.long)
    return batch

def print_summary_table(results_by_horizon):
    """
    Prints a clean, formatted summary table of the evaluation results for VEHICLEs.
    """
    print("\n" + "="*60)
    print("                      Multi-Horizon Evaluation Summary")
    print("="*60)
    print(f"{'Horizon':<10} | {'mAP':<10} | {'minADE':<10} | {'minFDE':<10} | {'MissRate':<10}")
    print("-"*60)
    
    for horizon, metrics in sorted(results_by_horizon.items()):
        if not metrics: continue
        # Extract vehicle-specific metrics, defaulting to NaN if not found
        mAP = metrics.get('mAP - VEHICLE', float('nan'))
        minADE = metrics.get('minADE - VEHICLE', float('nan'))
        minFDE = metrics.get('minFDE - VEHICLE', float('nan'))
        MissRate = metrics.get('MissRate - VEHICLE', float('nan'))
        
        print(f"{f'{horizon}s':<10} | {mAP:<10.4f} | {minADE:<10.4f} | {minFDE:<10.4f} | {MissRate:<10.4f}")
    print("="*60)

def plot_qualitative_scenario(eval_batch_dict, num_samples_to_plot=4, logger=None):
    """
    Creates a detailed qualitative visualization with validation.
    """
    
    # Validate the data structure first
    if not validate_visualization_data(eval_batch_dict, logger):
        print("Warning: Visualization data validation failed. Skipping plot.")
        return None
    
    print(f"DEBUG SHAPES:")
    print(f"  pred_scores shape: {eval_batch_dict['pred_scores'].shape}")
    print(f"  pred_trajs shape: {eval_batch_dict['pred_trajs'].shape}")
    print(f"  pred_trajs min/max: {eval_batch_dict['pred_trajs'].min():.2f} / {eval_batch_dict['pred_trajs'].max():.2f}")
    print(f"  center_gt_trajs shape: {eval_batch_dict['input_dict']['center_gt_trajs'].shape}")
    print(f"  center_gt_trajs min/max: {eval_batch_dict['input_dict']['center_gt_trajs'].min():.2f} / {eval_batch_dict['input_dict']['center_gt_trajs'].max():.2f}")
    
    
    # The plot_scenario function expects NumPy arrays. Convert all tensors first.
    forward_ret_dict = {
        'pred_scores': _to_numpy(eval_batch_dict['pred_scores']),
        'pred_trajs': _to_numpy(eval_batch_dict['pred_trajs']),
        'pred_list': [
            (_to_numpy(eval_batch_dict['pred_scores']), _to_numpy(eval_batch_dict['pred_trajs']))
        ],
    }

    print(f"  forward_ret_dict pred_trajs shape: {forward_ret_dict['pred_trajs'].shape}")
    print(f"  forward_ret_dict pred_trajs sample [0,0,0,:]: {forward_ret_dict['pred_trajs'][0,0,0,:]}")

    # The plot_scenario function modifies the dict in-place, so we pass a deep copy.
    vis_input_dict = copy.deepcopy(eval_batch_dict['input_dict'])
    
    # Convert all tensors within the input_dict to NumPy arrays
    for key, value in vis_input_dict.items():
        vis_input_dict[key] = _to_numpy(value)
    
    try:
        fig = plot_scenario(
            input_dict=vis_input_dict,
            forward_ret_dict=forward_ret_dict,
            num_samples=num_samples_to_plot,
            plot_gmm_mode="gmm_prob",
            plot_ego_object_pred_future=True
        )
        return fig
    except Exception as e:
        print(f"Error creating qualitative plot: {e}")
        import traceback
        traceback.print_exc()
        return None

def plot_qualitative_from_first_batch(batch_dicts, dataloader_cfg, logger=None, num_visualizations=10):
    """
    Creates qualitative visualizations from the first N batches using plot_scenario.
    If attention is available, visualizes attention weights.
    
    Args:
        batch_dicts: List of batch dictionaries
        dataloader_cfg: Configuration for dataloader
        logger: Optional logger
        num_visualizations: Number of visualizations to create (default: 10)
    
    Returns:
        List of matplotlib figures
    """
    print(f"DEBUG: Entered plot_qualitative_from_first_batch (generating {num_visualizations} visualizations)")
    
    if not batch_dicts or len(batch_dicts) == 0:
        print("WARNING: No batches available for qualitative visualization")
        return None
    
    # Limit to available batches
    num_to_plot = min(num_visualizations, len(batch_dicts))
    print(f"DEBUG: Will create {num_to_plot} visualizations from {len(batch_dicts)} available batches")
    
    all_figs = []
    
    for batch_idx in range(num_to_plot):
        print(f"\n{'='*60}")
        print(f"Creating visualization {batch_idx + 1}/{num_to_plot}")
        print(f"{'='*60}")
        
        try:
            fig = _plot_single_batch_visualization(
                batch_dict=batch_dicts[batch_idx],
                batch_idx=batch_idx,
                dataloader_cfg=dataloader_cfg,
                logger=logger
            )
            
            if fig is not None:
                all_figs.append(fig)
                print(f"✅ Successfully created visualization {batch_idx + 1}")
            else:
                print(f"⚠️  Failed to create visualization {batch_idx + 1}")
                
        except Exception as e:
            print(f"ERROR creating visualization {batch_idx + 1}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*60}")
    print(f"Successfully created {len(all_figs)}/{num_to_plot} visualizations")
    print(f"{'='*60}")
    
    return all_figs if all_figs else None


def _plot_single_batch_visualization(batch_dict, batch_idx, dataloader_cfg, logger=None):
    """
    Helper function to create visualization for a single batch.
    Extracted from plot_qualitative_from_first_batch for clarity.
    """
    print(f"DEBUG: Processing batch {batch_idx}...")
    
    # Get data
    pred_trajs = batch_dict['pred_trajs']  # (K, modes, T, 7) in EGO frame
    pred_scores = batch_dict['pred_scores']  # (K, modes)
    input_dict = batch_dict['input_dict']
    
    print(f"DEBUG: pred_trajs shape: {pred_trajs.shape}, device: {pred_trajs.device}")
    
    # Find most interesting agent based on movement
    movements = torch.norm(pred_trajs[:, 0, -1, :2] - pred_trajs[:, 0, 0, :2], dim=-1)
    interesting_idx = torch.argmax(movements).item()
    
    print(f"DEBUG: Most interesting agent: {interesting_idx} with {movements[interesting_idx]:.1f}m movement")
    
    pred_trajs = pred_trajs.cpu()
    pred_scores = pred_scores.cpu()
    
    # Select ONLY the interesting agent's data (scene dimension becomes 1)
    pred_trajs_selected = pred_trajs[interesting_idx:interesting_idx+1]
    pred_scores_selected = pred_scores[interesting_idx:interesting_idx+1]

    # Copy the full scene (all agents) for visualization
    vis_input_dict = {}
    for key, value in input_dict.items():
        if isinstance(value, torch.Tensor):
            value = value.cpu().numpy()
        vis_input_dict[key] = value

    # Build masks/metadata for visualization
    num_agents = None
    if 'obj_trajs_mask' in vis_input_dict:
        num_agents = vis_input_dict['obj_trajs_mask'].shape[1]
    elif 'obj_trajs_pos' in vis_input_dict:
        num_agents = vis_input_dict['obj_trajs_pos'].shape[1]
    else:
        num_agents = pred_trajs.shape[0]

    track_indices_full = vis_input_dict.get('track_index_to_predict')
    if track_indices_full is None:
        track_indices_full = np.arange(pred_trajs.shape[0], dtype=int)[None, :]
    else:
        track_indices_full = np.asarray(track_indices_full)
        if track_indices_full.ndim == 1:
            track_indices_full = track_indices_full[None, :]
    vis_input_dict['raw_track_indices'] = track_indices_full

    if track_indices_full.size > 0:
        idx_in_world = int(track_indices_full[0][min(interesting_idx, track_indices_full.shape[1] - 1)])
    else:
        idx_in_world = min(max(interesting_idx, 0), max(num_agents - 1, 0))

    vis_input_dict['ego_agent_idx'] = np.array([np.clip(idx_in_world, 0, max(num_agents - 1, 0))])

    # FIX: Only create a dummy mask if one doesn't exist. 
    # Otherwise, use the one passed from the producer to keep all controlled agents orange.
    if 'controlled_agent_mask' not in vis_input_dict:
        controlled_mask = np.zeros(max(num_agents, 1), dtype=bool)
        if num_agents > 0:
            controlled_mask[np.clip(idx_in_world, 0, num_agents - 1)] = True
        vis_input_dict['controlled_agent_mask'] = controlled_mask[None, :]

    vis_input_dict['ego_agent_idx'] = np.array([np.clip(idx_in_world, 0, max(num_agents - 1, 0))])

    print(f"DEBUG: track_index_to_predict (per-scene) shape: {vis_input_dict['track_index_to_predict'].shape}")
    
    # Determine world-frame anchor/heading for ego agent
    ego_hist_world = None
    ego_hist_mask = None
    anchor_world = None
    anchor_heading = None
    if 'center_objects_world' in vis_input_dict:
        center_world = np.asarray(vis_input_dict['center_objects_world'])
        anchor_world = center_world[:, :2]
        anchor_heading = center_world[:, 6]
    if 'obj_trajs_pos' in vis_input_dict:
        ego_hist_world = np.asarray(vis_input_dict['obj_trajs_pos'])[0, idx_in_world, :, :2]
    if 'obj_trajs_mask' in vis_input_dict:
        ego_hist_mask = np.asarray(vis_input_dict['obj_trajs_mask'])[0, idx_in_world].astype(bool)

    world_origin = np.zeros(2, dtype=np.float32)
    ego_heading = 0.0
    if anchor_world is not None:
        world_origin = anchor_world[interesting_idx]
        if anchor_heading is not None:
            ego_heading = anchor_heading[interesting_idx]
    if (anchor_world is None or anchor_heading is None) and ego_hist_world is not None and ego_hist_mask is not None and ego_hist_mask.any():
        valid_hist = ego_hist_world[ego_hist_mask]
        world_origin = valid_hist[-1]
        if len(valid_hist) >= 2:
            prev = valid_hist[-2]
            ego_heading = np.arctan2(world_origin[1] - prev[1], world_origin[0] - prev[0])

    # Extra debug: inspect the ego prediction before/after world conversion
    best_mode = torch.argmax(pred_scores_selected[0]).item()
    local_best = pred_trajs_selected[0, best_mode, :, :2].cpu().numpy()
    print(f"DEBUG: best-mode index = {best_mode}")
    print(f"DEBUG: LOCAL best-mode first 5 pts: {local_best[:5]}")
    print(f"DEBUG: LOCAL best-mode last 5 pts : {local_best[-5:]}")
    print(f"DEBUG: world origin for conversion: {world_origin}, heading(rad)={ego_heading}")
    if ego_hist_world is not None and ego_hist_mask is not None:
        print(f"DEBUG: world history last 5 pts: {ego_hist_world[ego_hist_mask][-5:]}")

   # --- FIX: REMOVED TRANSFORMATION ---
    # The visualizer expects inputs in the Agent-Centric frame (0,0).
    # pred_trajs are already in this frame, so we pass them directly.
    
    converted_pred_trajs = pred_trajs_selected.clone()
    
    # For debug printing only:
    world_best = converted_pred_trajs[0, best_mode, :, :2].cpu().numpy()
    print(f"DEBUG: LOCAL best-mode first 5 pts: {world_best[:5]}")
    print(f"DEBUG: LOCAL best-mode last 5 pts : {world_best[-5:]}")

    gt_future = vis_input_dict.get('center_gt_trajs')
    gt_future_mask = vis_input_dict.get('center_gt_trajs_mask')
    if gt_future is not None and gt_future_mask is not None:
        gt_future = np.asarray(gt_future)[0, :, :2]
        gt_future_mask = np.asarray(gt_future_mask)[0].astype(bool)
        valid_steps = gt_future_mask & (np.arange(gt_future.shape[0]) < world_best.shape[0])
        if valid_steps.any():
            gt_steps = gt_future[valid_steps]
            pred_steps = world_best[valid_steps]
            diffs = np.linalg.norm(pred_steps - gt_steps, axis=-1)
            ade = diffs.mean()
            fde = diffs[-1]
            print(f"DEBUG: best-mode ADE vs GT = {ade:.2f}m, FDE = {fde:.2f}m over {valid_steps.sum()} steps")
    
    # Create forward_ret_dict
    forward_ret_dict = {
        'pred_scores': pred_scores_selected,
        'pred_trajs': converted_pred_trajs[:, :, :, :2]
    }
    
    print(f"DEBUG: forward_ret_dict pred_scores shape: {forward_ret_dict['pred_scores'].shape}")
    print(f"DEBUG: forward_ret_dict pred_trajs shape: {forward_ret_dict['pred_trajs'].shape}")
    
    # Check if attention is available
    has_attention = ('forward_ret_dict' in batch_dict and
                    'decoder_obj_attn' in batch_dict['forward_ret_dict'] and
                    'decoder_map_attn' in batch_dict['forward_ret_dict'])
    
    if has_attention:
        print(f"\nDEBUG: Attention available for batch {batch_idx}, extracting...")
        
        # Get attention lists (one per decoder layer)
        decoder_obj_attn_list = batch_dict['forward_ret_dict']['decoder_obj_attn']
        decoder_map_attn_list = batch_dict['forward_ret_dict']['decoder_map_attn']
        decoder_map_indices_list = batch_dict['forward_ret_dict'].get('decoder_map_indices', None)
        decoder_obj_indices_list = batch_dict['forward_ret_dict'].get('decoder_obj_indices', None)  # NEW: Add this line

        num_modes = pred_scores_selected.shape[1]  # Should be 6
        print(f"DEBUG: num_modes = {num_modes}")
        
        print(f"DEBUG: decoder_obj_attn_list type: {type(decoder_obj_attn_list)}")
        print(f"DEBUG: Number of decoder layers: {len(decoder_obj_attn_list) if decoder_obj_attn_list else 0}")
        
        # Get last layer attention
        last_layer_obj_attn = None
        last_layer_map_attn = None
        
        # ===== OBJECT ATTENTION (with index expansion) =====
        if decoder_obj_attn_list and len(decoder_obj_attn_list) > 0:
            last_layer_obj_attn = decoder_obj_attn_list[-1]
            if last_layer_obj_attn is not None:
                if isinstance(last_layer_obj_attn, torch.Tensor):
                    last_layer_obj_attn = last_layer_obj_attn.cpu().numpy()
                print(f"DEBUG: last_layer_obj_attn shape BEFORE processing: {last_layer_obj_attn.shape}")
                
                num_objects = vis_input_dict['obj_trajs'].shape[1]
                
                # NEW: Check if indices are available for dense expansion
                if decoder_obj_indices_list and len(decoder_obj_indices_list) > 0:
                    last_layer_obj_indices = decoder_obj_indices_list[-1]
                    if last_layer_obj_indices is not None:
                        if isinstance(last_layer_obj_indices, torch.Tensor):
                            last_layer_obj_indices = last_layer_obj_indices.cpu().numpy()
                        
                        print(f"DEBUG: decoder_obj_indices available! Expanding to dense...")
                        
                        # Extract for interesting agent
                        max_agent_entries = last_layer_obj_indices.shape[0]
                        safe_idx = np.clip(interesting_idx, 0, max_agent_entries - 1)
                        if safe_idx != interesting_idx:
                            print(f"WARNING: interesting_idx {interesting_idx} exceeds available attention entries "
                                  f"({max_agent_entries}); clamping to {safe_idx}.")
                        if last_layer_obj_indices.ndim == 3:
                            # Shape: (num_agents, num_queries, topk)
                            agent_obj_indices = last_layer_obj_indices[safe_idx]
                            agent_obj_attn = last_layer_obj_attn[safe_idx]
                        else:
                            num_queries_per_agent = 64
                            start_idx = safe_idx * num_queries_per_agent
                            end_idx = (safe_idx + 1) * num_queries_per_agent
                            agent_obj_indices = last_layer_obj_indices[start_idx:end_idx]
                            agent_obj_attn = last_layer_obj_attn[start_idx:end_idx]
                        num_queries = agent_obj_indices.shape[0]
                        
                        # Expand sparse to dense (same as map attention!)
                        if agent_obj_indices.size == 0 or agent_obj_attn.size == 0:
                            print("WARNING: decoder_obj_indices empty, falling back to sparse attention")
                            last_layer_obj_attn = None
                        else:
                            dense_obj_attn = np.zeros((num_queries, num_objects), dtype=np.float32)
                            for q in range(num_queries):
                                indices = agent_obj_indices[q]
                                valid_mask = indices != -1
                                if not valid_mask.any():
                                    continue
                                valid_indices = indices[valid_mask].astype(np.int32)
                                valid_attn = agent_obj_attn[q][valid_mask]
                                if len(valid_indices) > 0 and len(valid_indices) == len(valid_attn):
                                    valid_indices = np.clip(valid_indices, 0, num_objects - 1)
                                    dense_obj_attn[q, valid_indices] = valid_attn
                        # Aggregate over queries
                            obj_attn_aggregated = dense_obj_attn.mean(axis=0)
                            obj_attn_aggregated = np.tile(obj_attn_aggregated, (num_modes, 1))
                            last_layer_obj_attn = obj_attn_aggregated
                            print(f"DEBUG: Expanded object attention shape: {obj_attn_aggregated.shape}")
                    else:
                        print(f"decoder_obj_indices is None, using sparse")
                else:
                    # Fallback to sparse (old behavior)
                    print(f"decoder_obj_indices NOT available, using sparse")
                    if last_layer_obj_attn.shape[0] > interesting_idx:
                        last_layer_obj_attn = last_layer_obj_attn[interesting_idx:interesting_idx+1].squeeze(0)
                        obj_attn_aggregated = last_layer_obj_attn.mean(axis=0)
                        obj_attn_aggregated = np.tile(obj_attn_aggregated, (num_modes, 1))
                        last_layer_obj_attn = obj_attn_aggregated

        # ===== MAP ATTENTION (expand sparse to dense) =====
        if decoder_map_attn_list and len(decoder_map_attn_list) > 0:
            last_layer_map_attn = decoder_map_attn_list[-1]
            if last_layer_map_attn is not None:
                if isinstance(last_layer_map_attn, torch.Tensor):
                    last_layer_map_attn = last_layer_map_attn.cpu().numpy()
                print(f"DEBUG: last_layer_map_attn shape BEFORE expansion: {last_layer_map_attn.shape}")
                
                # Get corresponding indices
                if decoder_map_indices_list and len(decoder_map_indices_list) > 0:
                    last_layer_map_indices = decoder_map_indices_list[-1]
                    if isinstance(last_layer_map_indices, torch.Tensor):
                        last_layer_map_indices = last_layer_map_indices.cpu().numpy()
                    
                    print(f"DEBUG: last_layer_map_indices shape: {last_layer_map_indices.shape}")
                    
                    # Extract for interesting agent
                    num_queries_per_agent = 64  # Standard for MTR
                    
                    # Clip index if necessary
                    max_agent_entries = last_layer_map_indices.shape[0]
                    safe_idx = np.clip(interesting_idx, 0, max_agent_entries - 1)
                    if safe_idx != interesting_idx:
                        print(f"WARNING: interesting_idx {interesting_idx} exceeds map attention entries "
                              f"({max_agent_entries}); clamping to {safe_idx}.")
                    
                    # Extract indices for interesting agent
                    if len(last_layer_map_indices.shape) == 3:
                        # Shape: (batch_size, num_queries, num_selected)
                        agent_map_indices = last_layer_map_indices[safe_idx]
                    elif len(last_layer_map_indices.shape) == 2:
                        # Already flattened: (batch_size * num_queries, num_selected)
                        start_idx = safe_idx * num_queries_per_agent
                        end_idx = (safe_idx + 1) * num_queries_per_agent
                        agent_map_indices = last_layer_map_indices[start_idx:end_idx]
                    else:
                        print(f"WARNING: Unexpected map_indices shape: {last_layer_map_indices.shape}")
                        agent_map_indices = None
                    
                    # Extract attention for interesting agent
                    start_idx = safe_idx * num_queries_per_agent
                    end_idx = (safe_idx + 1) * num_queries_per_agent
                    agent_map_attn = last_layer_map_attn[start_idx:end_idx]
                    
                    print(f"DEBUG: agent_map_indices shape: {agent_map_indices.shape if agent_map_indices is not None else None}")
                    print(f"DEBUG: agent_map_attn shape: {agent_map_attn.shape}")
                    
                    # Expand sparse to dense
                    num_map_polylines = vis_input_dict['map_polylines'].shape[1]
                    print(f"DEBUG: Expanding map attention to {num_map_polylines} polylines")
                    
                    dense_map_attn = np.zeros((num_queries_per_agent, num_map_polylines), dtype=np.float32)
                    
                    if agent_map_indices is not None and agent_map_indices.size > 0 and agent_map_attn.size > 0:
                        for q in range(num_queries_per_agent):
                            indices = agent_map_indices[q]
                            valid_mask = indices != -1  # -1 means no attention
                            valid_indices = indices[valid_mask].astype(np.int32)
                            valid_attn = agent_map_attn[q][valid_mask] if valid_mask.any() else []
                            
                            if len(valid_indices) > 0 and len(valid_indices) == len(valid_attn):
                                # Clip indices to valid range
                                valid_indices = np.clip(valid_indices, 0, num_map_polylines - 1)
                                dense_map_attn[q, valid_indices] = valid_attn
                        
                        # Aggregate over queries
                        map_attn_aggregated = dense_map_attn.mean(axis=0)
                        map_attn_aggregated = np.tile(map_attn_aggregated, (num_modes, 1))
                        
                        print(f"DEBUG: Expanded map attention shape: {map_attn_aggregated.shape}")
                        print(f"DEBUG: Non-zero attention elements: {(map_attn_aggregated > 0).sum()} / {len(map_attn_aggregated)}")
                        print(f"DEBUG: Attention range: [{map_attn_aggregated.min():.6f}, {map_attn_aggregated.max():.6f}]")
                        
                        last_layer_map_attn = map_attn_aggregated
                    else:
                        print(f"WARNING: Could not extract map indices for expansion")
                        last_layer_map_attn = None
                else:
                    print(f"WARNING: decoder_map_indices not available - cannot expand sparse attention")
                    last_layer_map_attn = None
        
        # Check if we successfully got attention weights
        if last_layer_obj_attn is not None or last_layer_map_attn is not None:
            print("DEBUG: Using plot_decoder_attention")
            print(f"DEBUG: Final obj_attn shape: {last_layer_obj_attn.shape if last_layer_obj_attn is not None else None}")
            print(f"DEBUG: Final map_attn shape: {last_layer_map_attn.shape if last_layer_map_attn is not None else None}")
            
            # Add pred_list to forward_ret_dict
            forward_ret_dict['pred_list'] = [
                [pred_scores_selected, pred_trajs_selected]
            ]
            
            # Use attention visualization
            try:
                fig = plot_decoder_attention(
                    input_dict=vis_input_dict,
                    forward_ret_dict=forward_ret_dict,
                    attn_to_obj=last_layer_obj_attn,
                    attn_to_map=last_layer_map_attn,
                    decoder_layer_to_plot=-1,
                    plot_gmm_mode="gmm_prob",
                    num_samples=1
                )
            except Exception as e:
                print(f"ERROR in plot_decoder_attention: {e}")
                import traceback
                traceback.print_exc()
                print("Falling back to regular plot_scenario")
                fig = plot_scenario(
                    input_dict=vis_input_dict,
                    forward_ret_dict=forward_ret_dict,
                    num_samples=1,
                    plot_object_history=True,
                    plot_object_gt_future=True,
                    plot_ego_object_pred_future=True,
                    plot_object_dense_pred_future=False,
                    plot_gmm_mode="gmm_prob"
                )
        else:
            print("DEBUG: Attention weights are None, falling back to regular plot_scenario")
            fig = plot_scenario(
                input_dict=vis_input_dict,
                forward_ret_dict=forward_ret_dict,
                num_samples=1,
                plot_object_history=True,
                plot_object_gt_future=True,
                plot_ego_object_pred_future=True,
                plot_object_dense_pred_future=False,
                plot_gmm_mode="gmm_prob"
            )
    else:
        # No attention available
        fig = plot_scenario(
            input_dict=vis_input_dict,
            forward_ret_dict=forward_ret_dict,
            num_samples=1,
            plot_object_history=True,
            plot_object_gt_future=True,
            plot_ego_object_pred_future=True,
            plot_object_dense_pred_future=False,
            plot_gmm_mode="gmm_prob"
        )
        
    print(f"DEBUG: Visualization returned: {type(fig)}")
    return fig
    
def run_waymo_eval(batch_dicts, waymo_dataset_processor, dataloader_cfg, eval_seconds, logger):
    """
    Performs the full consumer-side evaluation pipeline: aggregates multiple batches,
    iterates through multiple time horizons, prints a summary, and returns visualizations.
    """
    if not batch_dicts:
        print("Warning: No valid simulation batches found to evaluate.")
        return None, None, {}

    # --- Aggregate all loaded batches into a single dictionary ---
    print(f"Aggregating results from {len(batch_dicts)} simulation batch(es)...")
    
    # Use the first batch as a template
    combined_batch_dict = copy.deepcopy(batch_dicts[0])


    for extra_batch in batch_dicts[1:]:
        # Concatenate tensor data
        for key in ['pred_trajs', 'pred_scores']:
            combined_batch_dict[key] = torch.cat([
                torch.as_tensor(combined_batch_dict[key]), 
                torch.as_tensor(extra_batch[key])
            ], dim=0)
        
        # Concatenate data within the input_dict
        for key in ['center_gt_trajs_src', 'obj_ids', 'track_index_to_predict', 'center_objects_world', 'center_objects_id']:
             if key in combined_batch_dict['input_dict'] and key in extra_batch['input_dict']:
                 combined_batch_dict['input_dict'][key] = torch.cat([
                    torch.as_tensor(combined_batch_dict['input_dict'][key]),
                    torch.as_tensor(extra_batch['input_dict'][key])
                ], dim=0)
        
        # Special handling for numpy arrays of strings
        for key in ['center_objects_type', 'scenario_id']:
             if key in combined_batch_dict['input_dict'] and key in extra_batch['input_dict']:
                combined_batch_dict['input_dict'][key] = np.concatenate([
                    np.atleast_1d(_to_numpy(combined_batch_dict['input_dict'][key])),
                    np.atleast_1d(_to_numpy(extra_batch['input_dict'][key]))
                ], axis=0)

    Th = dataloader_cfg.get('prior_frame', 11)
    Tf_actual = combined_batch_dict['pred_trajs'].shape[2]
    print(f"Total agents for evaluation: {combined_batch_dict['pred_trajs'].shape[0]}.")
    print(f"Detected trajectory with {Th} history frames and {Tf_actual} future frames.")
    
    normalized_batch = normalize_producer_package(combined_batch_dict, Th, Tf_actual)
    pred_dicts = waymo_dataset_processor.generate_prediction_dicts(normalized_batch)

    results_by_horizon = {}
    
    for horizon_s in sorted(eval_seconds):
        horizon_f = horizon_s * 10
        if Tf_actual < horizon_f:
            print(f"\n--- Skipping {horizon_s}s evaluation: Rollout is too short ({Tf_actual/10:.1f}s) ---")
            continue
        print(f"\n--- Running evaluation for {horizon_s}-Second Horizon ---")
        metric_str, metrics = waymo_dataset_processor.evaluation(
            pred_dicts=pred_dicts, prior_frame=Th, eval_second=horizon_s
        )
        results_by_horizon[horizon_s] = metrics
        # The detailed printout is useful for deep-dives, so we keep it.
        print(metric_str)
    
    # Print the final, clean summary table at the very end
    print_summary_table(results_by_horizon)
    
    print("\nGenerating result visualization...")
    fig_summary = plot_scene_overlay(
        pred_dicts=pred_dicts, eval_batch_dict=normalized_batch, Th=Th, Tf=Tf_actual,
        obj_indices=list(range(min(8, len(pred_dicts[0])))) # Plot first 8 agents from the first scene
    )

    print("\nGenerating detailed qualitative visualization from first batch...")
    # Use only the first batch for qualitative visualization to avoid aggregation issues
    fig_qualitative = plot_qualitative_from_first_batch(batch_dicts, dataloader_cfg, logger=logger, num_visualizations=10)

    return fig_summary, fig_qualitative, results_by_horizon

# --- Plotting Functions (Unchanged but included for completeness) ---
def _to_numpy(x):
    if hasattr(x, "detach"): return x.detach().cpu().numpy()
    return np.asarray(x)
def _get_scene_arrays(eval_batch_dict, scene_idx=0):
    gt_src = eval_batch_dict["input_dict"]["center_gt_trajs_src"]
    return _to_numpy(gt_src)[..., :2]
def _min_padded_limits(x, y, min_span=30.0, pad_frac=0.10):
    xmin, xmax = np.nanmin(x), np.nanmax(x)
    ymin, ymax = np.nanmin(y), np.nanmax(y)
    xspan = max(xmax - xmin, min_span); yspan = max(ymax - ymin, min_span)
    xpad, ypad = xspan * pad_frac, yspan * pad_frac
    xc, yc = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    return (xc - 0.5*xspan - xpad, xc + 0.5*xspan + xpad), (yc - 0.5*yspan - ypad, yc + 0.5*yspan + ypad)
def plot_scene_overlay(pred_dicts, eval_batch_dict, Th, Tf, scene_idx=0, obj_indices=None, topk=1, show_map=False):
    if not pred_dicts or not pred_dicts[scene_idx]:
        print("Warning: No prediction data to plot.")
        return plt.figure()
    scene_list = pred_dicts[scene_idx]
    B = len(scene_list)
    if obj_indices is None: obj_indices = list(range(B))
    topk = max(1, min(topk, scene_list[0]['pred_trajs'].shape[0]))
    gt_all = _get_scene_arrays(eval_batch_dict, scene_idx=scene_idx)
    n = len(obj_indices)
    cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4), squeeze=False)
    for i, obj_idx in enumerate(obj_indices):
        ax = axes[i // cols, i % cols]
        cur = scene_list[obj_idx]
        pred, scores, gt_xy = cur['pred_trajs'], cur['pred_scores'], gt_all[obj_idx]
        ax.plot(gt_xy[:Th, 0], gt_xy[:Th, 1], '-', lw=2, color='tab:blue', label='history')
        ax.scatter(gt_xy[Th-1, 0], gt_xy[Th-1, 1], s=25, color='tab:blue', zorder=3)
        ax.plot(gt_xy[Th:Th+Tf, 0], gt_xy[Th:Th+Tf, 1], '-', lw=2, color='k', label='GT future')
        order = np.argsort(-scores)
        for k in range(topk):
            m = order[k]
            ax.plot(pred[m, :, 0], pred[m, :, 1], '--', lw=1.5, alpha=0.9, label=f'pred m{m} ({scores[m]:.2f})')
        xlim, ylim = _min_padded_limits(gt_xy[:,0], gt_xy[:,1])
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f"obj {obj_idx} | id={cur['object_id']}")
        ax.grid(True, ls=':', alpha=0.5)
    for j in range(len(obj_indices), rows*cols): axes.flat[j].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig

def validate_visualization_data(batch_dict, logger=None):
    """
    Validates and fixes the batch_dict structure for visualization.
    Ensures all required keys exist and have correct shapes.
    Does NOT require GPUDrive - pure numpy/torch validation.
    """
    def log(msg):
        if logger:
            logger.warning(msg)
        else:
            print(f"VALIDATION: {msg}")
    
    idict = batch_dict.get('input_dict')
    if idict is None:
        log("No 'input_dict' found in batch_dict")
        return False
    
    # Required keys for visualization
    required_keys = [
        'obj_trajs', 'obj_trajs_mask', 'obj_trajs_pos', 'obj_trajs_last_pos',
        'center_gt_trajs', 'center_gt_trajs_mask', 'map_polylines', 'map_polylines_mask'
    ]
    
    missing = [k for k in required_keys if k not in idict]
    if missing:
        log(f"Missing visualization keys: {missing}")
        log(f"Available keys: {list(idict.keys())}")
        return False
    
    # Validate shapes
    try:
        # Check center_objects_world exists
        if 'center_objects_world' not in idict:
            log("Missing 'center_objects_world'")
            return False
            
        cow = idict['center_objects_world']
        K = cow.shape[0] if hasattr(cow, 'shape') else len(cow)
        log(f"Number of center objects (K): {K}")
        
        # obj_trajs should be (K, num_objects, num_timestamps, 29)
        if 'obj_trajs' in idict:
            obj_trajs = idict['obj_trajs']
            if hasattr(obj_trajs, 'shape'):
                log(f"obj_trajs shape: {obj_trajs.shape}")
                if len(obj_trajs.shape) != 4:
                    log(f"obj_trajs has {len(obj_trajs.shape)} dimensions, expected 4")
                    return False
                if obj_trajs.shape[-1] != 29:
                    log(f"obj_trajs has {obj_trajs.shape[-1]} features, expected 29")
                    return False
            else:
                log(f"obj_trajs has no shape attribute, type: {type(obj_trajs)}")
                return False
        
        # map_polylines should be (K, num_polylines, num_points, 9)
        if 'map_polylines' in idict:
            map_poly = idict['map_polylines']
            if hasattr(map_poly, 'shape'):
                log(f"map_polylines shape: {map_poly.shape}")
                if len(map_poly.shape) != 4:
                    log(f"map_polylines has {len(map_poly.shape)} dimensions, expected 4")
                    return False
            else:
                log(f"map_polylines has no shape attribute, type: {type(map_poly)}")
                return False
        
        log("All validation checks passed!")
        return True
        
    except Exception as e:
        log(f"Error during validation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
