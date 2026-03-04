from configs.eval.eval_config import EvalConfig, SimulatorConfig
from gpudrive.env.env_torch import GPUDriveTorchEnv
from gpudrive.env.config import EnvConfig

def make_env(sim_config : SimulatorConfig, data_loader, device, device_id): 
    gpudrive_env_cfg = EnvConfig(
        dynamics_model=sim_config.dynamics_model,
        collision_behavior = "ignore",  # Options: "remove", "stop", "ignore"
        dist_to_goal_threshold=1e-5, # goal is never achieved
    )
    env = GPUDriveTorchEnv(
        config=gpudrive_env_cfg,
        data_loader=data_loader, 
        max_cont_agents=sim_config.max_num_object, # Maximum number of agents to control per scenario
        device=device, 
        action_type=sim_config.action_type,
        device_id=device_id
    )

    return env

