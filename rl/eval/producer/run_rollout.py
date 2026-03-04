import logging
import pickle
import sys
import tyro
import torch
import time  # Import the time module
from tqdm import tqdm
from easydict import EasyDict
import shutil
from pathlib import Path

# Absolute imports work because PYTHONPATH is set by the shell script
from configs.eval.eval_config import EvalConfig
from eval.producer.simulation import run_closed_loop_rollout
from eval.producer.model_loader import load_model

# Add necessary imports for creating the environment here
from eval.producer.eval_utils import make_env
from gpudrive.env.dataset import SceneDataLoader
from cmtr_bc.waymo.waymo_dataset import WaymoDataset
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(config: EvalConfig):
    """
    Runs the closed-loop simulation (Producer).

    This script takes a trained model checkpoint, runs it in a closed-loop
    simulation on a number of scenarios from the Waymo validation set, and saves
    the resulting trajectory data to a single .pkl file for evaluation.
    """

    torch.cuda.set_device(config.device_id)

    logger.info("(1/4) Initializing model...")
    model = load_model(
        model_config=config.MODEL,
        weights_path=config.model_folder / "ckpt/best_model.pth",
        device=config.device,
        logger=logger,
    )

    logger.info("(2/4) Setting up environment and data loader...")

    sim_config = config.SIMULATOR
    test_dir = Path(sim_config.data_path) / "validation"

    data_loader = SceneDataLoader(
        root=test_dir,
        batch_size=sim_config.num_envs,
        dataset_size=sim_config.dataset_size,
        sample_with_replacement=False,
        shuffle=False,

    )

    # print(f"len: {len(data_loader)}")

    env = make_env(sim_config, data_loader, config.device, config.device_id)

    live_dataset_processor = WaymoDataset(
        dataset_cfg=config.DATALOADER, training=False, test_mode=True, logger=logger, include_goals=False
    )

    logger.info("Initializing model epoch for evaluation.")

    partial_results_dir = config.output_path.parent / "partial_results"
    
    # Clean up results from any previous runs.
    if partial_results_dir.is_dir():
        logger.info(f"Removing existing partial results directory: {partial_results_dir}")
        shutil.rmtree(partial_results_dir)

    partial_results_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Partial results will be saved to: {partial_results_dir}")

    logger.info(
        f"(3/4) Starting closed-loop simulation for {len(data_loader)} batch(es)..."
    )

    successful_batches = 0
    original_make_video_flag = config.make_video

    # --- Start Timer ---
    start_time = time.monotonic()

    # Intelligently handle video creation to avoid slowdown
    original_make_video_flag = config.make_video

    for batch_idx, batch in enumerate(tqdm(data_loader, desc="Simulating Batches")):
        # Only create video for the first batch if the flag was set.
        config.make_video = original_make_video_flag and batch_idx == 0
        env.swap_data_batch(batch)
        pred_dict_list = run_closed_loop_rollout(
            model=model,
            dataloader_cfg=config.DATALOADER,
            eval_cfg=config,
            device=config.device,
            logger=logger,
            env=env,
            live_dataset_processor=live_dataset_processor,
            make_video=config.make_video,
            future_frame=config.future_frame,
            partial_results_dir=partial_results_dir,
        )
        if pred_dict_list:
            batch_output_path = partial_results_dir / f"batch_{batch_idx}.pt"
            torch.save(pred_dict_list, batch_output_path)
            successful_batches += 1

    end_time = time.monotonic()
    elapsed_seconds = end_time - start_time
    num_batches = len(data_loader)
    logger.info("--- Simulation Timing ---")
    logger.info(f"Total time for {num_batches} batches: {elapsed_seconds:.2f} seconds.")
    if num_batches > 0:
        logger.info(f"Average time per batch: {elapsed_seconds / num_batches:.2f} seconds.")
    logger.info("-------------------------")

    logger.info(
        f"(4/4) Aggregated results from {successful_batches} successful simulation batches."
    )


if __name__ == "__main__":
    config = tyro.cli(EvalConfig)
    main(config)
