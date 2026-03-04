import torch

from mtr.config import cfg, cfg_from_yaml_file
from mtr.models import model as model_utils


def load_cmtr_model(
    device="cuda",
    cfg_file="/home/rui/project/rl_finetune/CausalMTR-BC/CMTR/tools/cfgs/waymo/mtr+20_percent_data.yaml",
    ckpt_path="/home/rui/project/rl_finetune/CausalMTR-BC/models/cmtr-bc-training-2025-06-02-N1XSf.pth",
    overrides=None,
):
    """
    Load CMTR with config adjustments that match the checkpoint shapes.
    Returns (model, cfg).
    """
    cfg_from_yaml_file(cfg_file, cfg)

    # Patch missing MASK_PREDICTOR into sub-configs.
    mp = cfg.MODEL.MASK_PREDICTOR
    cfg.MODEL.CONTEXT_ENCODER.MASK_PREDICTOR = mp
    cfg.MODEL.MOTION_DECODER.MASK_PREDICTOR = mp

    # Override config to match checkpoint shapes.
    cfg.MODEL.MOTION_DECODER.D_MODEL = 256
    cfg.MODEL.MOTION_DECODER.NUM_DECODER_LAYERS = 5
    cfg.MODEL.MOTION_DECODER.NUM_FUTURE_FRAMES = 10
    cfg.MODEL.CONTEXT_ENCODER.NUM_INPUT_ATTR_MAP = 13

    if overrides:
        if "D_MODEL" in overrides:
            cfg.MODEL.MOTION_DECODER.D_MODEL = overrides["D_MODEL"]
        if "NUM_DECODER_LAYERS" in overrides:
            cfg.MODEL.MOTION_DECODER.NUM_DECODER_LAYERS = overrides["NUM_DECODER_LAYERS"]
        if "NUM_FUTURE_FRAMES" in overrides:
            cfg.MODEL.MOTION_DECODER.NUM_FUTURE_FRAMES = overrides["NUM_FUTURE_FRAMES"]
        if "NUM_INPUT_ATTR_MAP" in overrides:
            cfg.MODEL.CONTEXT_ENCODER.NUM_INPUT_ATTR_MAP = overrides["NUM_INPUT_ATTR_MAP"]

    model = model_utils.MotionTransformer(config=cfg.MODEL).to(device)

    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=False)
    model.eval()

    return model, cfg
