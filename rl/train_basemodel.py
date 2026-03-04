import yaml
from data.data_utils.data_loader import make_data_loader
from env.env import make_env
from env.env_config import make_env_config
from algorithms.ppo.load_models import load_models_ppo
from algorithms.ppo.trainer import PPOTrainer
import os

def load_config(config_path='config.yaml'):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    print("--- Configuration Loaded ---")
    print(config)
    print("----------------------------")
    return config

def get_action_dim(config):
    if config['env']['dynamics_model'] == 'classic':
        return config['env']['action_space_steer_disc'] * config['env']['action_space_accel_disc']
    else:
        return 5

def main():
    config = load_config()

    train_loader = make_data_loader(
        root=config['env']['train_root'],
        batch_size=config['env']['num_envs'],
        dataset_size=config['env']['dataset_size'],
        sample_with_replacement=config['env']['sample_with_replacement'],
    )

    eval_loader = make_data_loader(
        root=config['env']['eval_root'],
        batch_size=config['env']['eval_num_envs'],
        dataset_size=config['env']['dataset_size'],
        sample_with_replacement=config['env']['sample_with_replacement'],
    )
    
    env_config = make_env_config(config['env'])
    
    train_env = make_env(
        env_config=env_config,
        data_loader=train_loader,
        max_cont_agents=config['env']['max_controlled_agents'],
        device=config['env']['device'],
    )
    print(f'[Debug] Setup complete. device: {config["env"]["device"]}')
    eval_env = make_env(
        env_config=env_config,
        data_loader=eval_loader,
        max_cont_agents=config['env']['max_controlled_agents'],
        device=config['env']['device'],
    )
    
    
    obs = train_env.reset()
    obs_dim = obs.shape[-1] 
    action_dim = get_action_dim(config)

    policies, optimizers, schedulers = load_models_ppo(
        config=config,
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=config['training']['device'],
        env=train_env,
    )

    trainer = PPOTrainer(
        env=train_env,
        eval_env=eval_env,
        policies=policies,
        optimizer=optimizers, 
        scheduler=schedulers,
        config=config,
        device=config['training']['device']
    )
    
    trainer.train(
        num_iteraions=config['training']['num_iterations'], 
        num_eval_episodes=config['evaluation']['num_eval_episodes'])
    print("Training finished.")


if __name__ == '__main__':
    main()
