import dataclasses
import torch
from gpudrive.env.config import EnvConfig

default_config = {
    'ego_state': True,
    'road_map_obs': True,
    'partner_obs': True,
    'norm_obs': True,
    'remove_non_vehicles': True,
    'lidar_obs': False,
    'reward_type': "sparse_on_goal_achieved",
    'collision_weight': -0.75,
    'off_road_weight': -0.75,
    'dynamics_model': "delta_local",
    'collision_behavior': "ignore",
    'dist_to_goal_threshold': 2.0,
    'polyline_reduction_threshold': 0.1,
    'obs_radius': 50.0,
    }

def make_env_config(config):
    reward_type = config.get('reward_type', default_config['reward_type'])
    collision_weight = config.get('collision_weight', default_config['collision_weight'])
    off_road_weight = config.get('off_road_weight', default_config['off_road_weight'])
    goal_achieved_weight = config.get('goal_achieved_weight', EnvConfig().goal_achieved_weight)

    return dataclasses.replace(
        EnvConfig(),
        steer_actions = torch.round(
        torch.linspace(-torch.pi, torch.pi, config['action_space_steer_disc']), decimals=3  
        ),
        accel_actions = torch.round(
        torch.linspace(-4.0, 4.0, config['action_space_accel_disc']), decimals=3
        ),
        reward_type = reward_type,
        collision_weight = collision_weight,
        goal_achieved_weight = goal_achieved_weight,
        off_road_weight = off_road_weight,
        ego_state = config.get('ego_state', default_config['ego_state']),
        dynamics_model = config.get('dynamics_model', default_config['dynamics_model']),
        collision_behavior = config.get('collision_behavior', default_config['collision_behavior']),
        dist_to_goal_threshold = config.get('dist_to_goal_threshold', default_config['dist_to_goal_threshold']),
        polyline_reduction_threshold = config.get('polyline_reduction_threshold', default_config['polyline_reduction_threshold']),
        obs_radius = config.get('obs_radius', default_config['obs_radius']),
        )

    
