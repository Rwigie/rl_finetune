import logging
import tyro
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import traceback
import pprint
import torch
import os
import builtins

from configs.eval.eval_config import EvalConfig
from cmtr_bc.waymo.waymo_dataset import WaymoDataset
from eval.consumer.utils import load_rollout_data, run_waymo_eval
import datetime

import wandb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEBUG_MODE = os.getenv("EVAL_DEBUG", "0").lower() in ("1", "true", "yes", "on")
debug_print = builtins.print if DEBUG_MODE else (lambda *args, **kwargs: None)
print = debug_print

def main(config: EvalConfig):
    timestr = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    wandb.init(
        mode=config.wandb_mode,
        project=config.TAG,
        group=config.extra_tag,
        name=config.extra_tag + '-closed-loop-eval-' + timestr,
        config=config.__dict__
    )

    logger.info("(1/3) Loading pre-generated rollout data...")
    partial_results_dir = config.output_path.parent / "partial_results"

    files = [
        os.path.join(partial_results_dir, f)
        for f in os.listdir(partial_results_dir)
        if os.path.isfile(os.path.join(partial_results_dir, f)) and f.endswith(".pt")
    ]

    pred_dict_list_all = []

    for file in files: 
        pred_dict = torch.load(file, weights_only=False)

        for i in range(len(pred_dict)):
            for j in range(len(pred_dict[i])): 
                for key, value in pred_dict[i][j].items(): 
                    if key in ['pred_trajs', 'pred_scores', 'gt_trajs']:
                        pred_dict[i][j][key] = value.numpy()
        
        pred_dict_list_all.extend(pred_dict)

    logger.info("(2/3) Running waymo motions evaluation...")
    result_str, result_dict = WaymoDataset.evaluation(pred_dict_list_all, prior_frame=config.DATALOADER.prior_frame, eval_frame=50)
    logger.info(result_str)
    eval_log = {'closed-loop-eval/' + key: val for key, val in result_dict.items()}
    wandb.log(eval_log, commit=False)
    
    logger.info("(3/3) Finished evaluation, data recorded to wandb")
    wandb.finish()

if __name__ == "__main__":
    config = tyro.cli(EvalConfig)
    main(config)
