import torch
import os
from pathlib import Path
from easydict import EasyDict
from mtr.models.model import MotionTransformer
import logging


def load_model(model_config: dict, weights_path: Path, device: str, logger):
    """
    Initializes the MotionTransformer, loads pre-trained weights,
    and sets it to evaluation mode. This version correctly uses map_location
    to handle models saved on different GPUs, while preserving the useful
    logging and key-filtering logic from the original helper function.
    """
    # 1. Initialize the model structure on the target device.
    model = MotionTransformer(config=model_config).to(device)
    it, start_epoch = model.load_params_with_optimizer(weights_path, to_cpu=True, logger=logger)
    model.set_epoch(start_epoch)
    model.eval()
    
    return model
