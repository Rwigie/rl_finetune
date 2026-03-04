# Evaluation Pipeline Overview

This document explains how the evaluation scripts and modules in `eval/producer`, `eval/consumer`, and `eval/eval.sh` work together. It should help you hand off the remaining work to a teammate quickly.

## Top-Level Runner: `eval/eval.sh`
- Purpose: Shell entrypoint that wires environment variables, GPU selection, and both producer/consumer Python scripts.
- Key flags:
  - `--gpu-id ID` sets `CUDA_VISIBLE_DEVICES`.
  - `--max-scenarios N` limits the number of scenarios processed (defaults to full dataset).
  - `--eval-seconds ...` sets horizons for consumer evaluation (defaults 3/5/8 seconds).
  - `--make-video` toggles rollout video generation.
  - `--debug True|False` controls verbose debug prints across producer/consumer (propagated via `EVAL_DEBUG` env var).
- Flow:
  1) Sources `configs/.env` and sets `PYTHONPATH` plus conda bin paths for helper tools.
  2) Creates/cleans a `results` subdir under the model folder.
  3) Runs producer: `eval/producer/run_rollout.py` (saves per-batch partial results under `partial_results/`).
  4) Runs consumer: `eval/consumer/run_evaluation.py` (loads partials, runs metrics/visualizations), writing logs to `results/consumer_*.txt`.

## Producer Side (`eval/producer`)
The producer generates closed-loop rollouts from the trained model.

- `model_loader.py`
  - `load_model(model_config, weights_path, device)`: Instantiates `MotionTransformer`, loads checkpoint with map_location-aware `torch.load`, filters state dict keys to match the model, logs missing/unexpected keys, and switches to eval mode.

- `data_utils.py`
  - `get_action_from_batch_dict(batch_dict, env, ...)`: 
    - Picks the best trajectory mode via argmax on `pred_scores`, grabs the first waypoint (or velocities if configured), builds actions `[dx, dy, dyaw]` (or `[dx, dy]` if the simulator reports fewer dims).
    - Maps actions back to simulator agent slots per world using SIM IDs (`obj_ids` and `track_index_to_predict`) and control masks; returns a `(num_env, num_obj, action_dim)` tensor aligned to env agent ordering.
  - `create_infos(...)`: Converts raw simulator trajectories/goals/polylines into a Waymo-style scene dict (per world), filters invalid/padded agents, and collates via `WaymoDataset.create_scene_level_data`/`collate_batch`.
  - `get_action(model, trajectories, ...)`: Calls `create_infos`, runs the model under `torch.no_grad()`, and passes the result into `get_action_from_batch_dict` to produce simulator actions + the enriched batch_dict.
  - `convert_rollout_to_batch_dict(rollout_states, input_dict, model_config)`: Wraps a rollout tensor into a model-like output format: builds a single-mode `pred_trajs/pred_scores`, copies the input_dict, and adds batch metadata.
  - `build_eval_inputs_from_rollout(trajectories, takeover_batch_dict, ...)`: Aligns cached rollout trajectories to the model’s predicted agents for a specific world by SIM ID; slices/pads to the desired future horizon; returns world-specific `input_dict` plus aligned rollout states.
  - `_normalize_input_dict_to_K(input_dict)`: Ensures all per-object arrays in `input_dict` are sliced/reordered to match the predicted K agents; resets `track_index_to_predict` to local indices; keeps IDs consistent.
  - `_snapshot_world10_and_ids(env, world_idx, device)`: Grabs 10D world-state boxes and SIM IDs for a world (pos, size, yaw, velocity, valid flag).
  - `sanitize_gt_tensor(gt_tensor)`: Forward-fills invalid GT steps for each agent, zeroing velocity and marking invalid frames.
  - `build_gt_window_posthoc(...)`: Replays the environment with expert actions to reconstruct GT trajectories for the takeover agents; filters out invalid agents at takeover, sanitizes missing frames, builds a Waymo scene dict, and converts tensors to the proper device/dtype (used for evaluation/visualization GT).
  - `get_takeover_ids_per_world(...)`: Extracts the SIM IDs tracked by the model per world from the takeover batch.
  - `sanitize_collected_trajectory(...)`: Aligns collected rollout trajectories to the tracked SIM IDs, forward-fills invalid steps, and zeros velocities for missing frames.
  - `_snapshot_and_sanitize_world(...)`: Single-step snapshot + forward-fill helper used during rollout to keep per-world sanitized trajectories.
  - `merge_worlds_to_batch(...)`: Concatenates per-world predictions/GT into a multi-world batch dict, preserving `batch_sample_count` and forward_ret_dict if present.
  - `extract_single_world_from_batch(...)`: Slices a multi-world batch_dict down to one world for single-world processing paths.
  - Debug control: All `print` calls are routed through a `debug_print` that honors `EVAL_DEBUG`.

- `simulation.py`
  - `run_closed_loop_rollout(...)`: Core rollout loop.
    - Phase 1: History warm-up using expert actions.
    - Phase 2: Takeover – collects takeover batch, verifies agent counts (debug), and seeds sanitized histories.
    - Phase 3: Iterative closed-loop – model actions drive the simulator; optional video frames captured for world 0.
    - Phase 4: Packaging – builds single-world evaluation batch, aligns goals/IDs, merges GT from `build_gt_window_posthoc`, normalizes masks, and returns `eval_batch_dict`.
  - Debug control: `print` is gated by `EVAL_DEBUG`.
  - Outputs: Partial results (pickled eval_batch_dict per batch) written by `run_rollout.py`.

- `run_rollout.py`
  - CLI that wires configs (model/env/dataloader), sets up GPUDrive env and WaymoDataset processor, loads the model, and iterates over scene batches.
  - For each batch, calls `run_closed_loop_rollout`, then saves `eval_batch_dict` to `partial_results/batch_*.pkl`.
  - Respects `--max-scenarios`, `--make-video`, and `--gpu-id` via the shell script.

## Consumer Side (`eval/consumer`)
The consumer loads producer outputs and runs quantitative/qualitative evaluation.

- `run_evaluation.py`
  - Loads all partial results (`load_rollout_data`), optionally prints debug shapes and manual ADE/FDE checks, validates batches for corruption, and runs multi-horizon evaluation via `run_waymo_eval`.
  - Saves summary/qualitative plots to `results/`.
  - Debug printing is gated by `EVAL_DEBUG`.

- `utils.py`
  - `load_rollout_data(output_path)`: Loads all `partial_results/batch_*.pkl` files (or a single legacy pickle) and returns them as a list.
  - `normalize_producer_package(batch, Th, Tf)`: Trims GT trajectories to the actual history+future length, sets `batch_size`/`batch_sample_count` to single-scene semantics, and ensures `track_index_to_predict` exists.
  - `print_summary_table(results_by_horizon)`: Formats and prints vehicle metrics (mAP/minADE/minFDE/MissRate) per horizon.
  - `plot_qualitative_scenario(eval_batch_dict, ...)`: Validates visualization inputs, converts tensors to numpy, builds a `forward_ret_dict` from predictions, and calls `plot_scenario`; returns a matplotlib figure or None on error.
  - `plot_qualitative_from_first_batch(batch_dicts, dataloader_cfg, ...)`: Generates up to N visualizations from the first batches, catching errors per batch; returns a list of figs or None.
  - `_plot_single_batch_visualization(...)`: Chooses an “interesting” agent (largest movement), builds ego masks/indices, computes ADE/FDE against GT for the best mode, prepares attention visualizations if decoder attention is present, and calls `plot_decoder_attention` or `plot_scenario`.
  - Debug control: All prints go through `debug_print` controlled by `EVAL_DEBUG`.

## How Debug Flag Works
- `eval.sh` accepts `--debug True|False` (default False) and exports `EVAL_DEBUG`.
- Producer/consumer modules set `DEBUG_MODE = os.getenv("EVAL_DEBUG", "0").lower() in ("1","true","yes","on")` and override `print` with a no-op unless `DEBUG_MODE` is true.
- Example:
  - Debug on: `./eval/eval.sh <model_folder> --gpu-id 2 --max-scenarios 128 --debug True`
  - Debug off (default): omit the flag or set `--debug False`.

## Data Flow Summary
1) `eval.sh` cleans/creates `results/` and sets env vars (including `EVAL_DEBUG` and CUDA device).
2) Producer (`run_rollout.py` → `simulation.py` → `data_utils.py`):
   - Loads model, runs closed-loop rollouts, saves per-batch `eval_batch_dict` pickles under `partial_results/`.
3) Consumer (`run_evaluation.py` → `utils.py`):
   - Loads pickles, normalizes batches, runs metrics/visualizations, writes logs/plots into `results/`.

## Single-World Evaluation and Manual Metric Sanity Checks
- This pipeline is currently configured to package a **single-world** eval batch per rollout:
  - In `simulation.py`, Phase 4 builds `eval_input_dict_world` and `final_rollout_states` only for `render_world_idx` (default 0), normalizes masks/IDs to that world, and returns a batch with `batch_size=1` and `batch_sample_count=[K]`.
  - All GT stitching in `build_gt_window_posthoc` is likewise scoped to the same world index.
- Verification via manual ADE/FDE:
  - In `run_evaluation.py`, `manual_minade_minfde` recomputes minADE/minFDE directly from `pred_trajs` vs. `center_gt_trajs_src`, honoring validity masks and dropping padded agents. It also optionally compares against the Waymo evaluator outputs per horizon.
  - The initial debug block (when debug is on) prints manual ADE/FDE for the first batch and lists the worst agents; these checks were used to confirm the single-world packaging is consistent and that padded agents are excluded from the metric calculation.
