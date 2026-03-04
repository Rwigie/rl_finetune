import os
from pathlib import Path
import torch
import mediapy

from gpudrive.env.config import EnvConfig
from gpudrive.env.env_torch import GPUDriveTorchEnv
from gpudrive.visualize.utils import img_from_fig
from gpudrive.env.dataset import SceneDataLoader



def make_env(
    env_config: EnvConfig,
    data_loader: SceneDataLoader,
    max_cont_agents: int,
    device: torch.device,
) -> GPUDriveTorchEnv:
    """Create a GPUDriveTorchEnv with the given configuration.

    Args:
        config (EnvConfig): Environment configuration.
        data_loader (SceneDataLoader): Data loader for scene data.
        max_cont_agents (int): Maximum number of controlled agents.
        device (torch.device): Device to run the environment on.

    Returns:
        GPUDriveTorchEnv: The created environment.
    """
    env = GPUDriveTorchEnv(
        config=env_config,
        data_loader=data_loader,
        max_cont_agents=max_cont_agents,
        device=device,
    )
    return env