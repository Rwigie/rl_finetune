import torch
import torch.nn as nn
from ..base_trainer import BaseTrainer
from .rollout import PPORolloutBuffer
from ..policy_mapping import policy_mapping_fn
from .utils import compute_actor_loss, CheckpointManager, SceneRefresher, MetricLogger
from ...utils import CMTRCollector, CMTRRollout, NewCMTRCollector
from ...utils.cmtr.trajs_to_actions import get_action_from_batch_dict
import gymnasium as gym
import time
import numpy as np
import random
from mtr.utils import common_utils

class PPOTrainer(BaseTrainer):
    def __init__(
            self,
            env,
            eval_env,
            policies:dict,
            optimizer:dict=None,
            scheduler:dict=None,
            config=None,
            device='cpu',
            rolloutbuffer_class=PPORolloutBuffer,
            cmtr_rollout=CMTRRollout,
            cmtr_collector=NewCMTRCollector,
            waymo_dataset=None,
    ):
        super().__init__(
            env=env,
            eval_env = eval_env,
            policies=policies,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            device=device,
        )

        # Initialize PPO-specific components
        self.gamma = config['ppo'].get('gamma', 0.99)
        self.gae_lambda = config['ppo'].get('gae_lambda', 0.95)
        self.clip_eps = config['ppo'].get('clip_eps', 0.2)
        self.entropy_coef = config['ppo'].get('entropy_coef', 0.00)
        self.value_coef = config['ppo'].get('value_coef', 0.0)
        self.max_grad_norm = config['ppo'].get('max_grad_norm', 0.5)
        self.ppo_epochs = config['ppo'].get('num_epochs', 4)
        self.minibatch_size = config['ppo'].get('minibatch_size', 64)
        self.rollout_len = config['ppo'].get('rollout_len', 128)
        self.adv_norm = config['ppo'].get('adv_norm', True)
        training_cfg = config.get('training', {})
        self.verbose = training_cfg.get('verbose', True)
        self.eval_interval = training_cfg.get('eval_interval', 10)
        self.save_interval = training_cfg.get('save_interval', 0)
        self.scene_refresh_interval = training_cfg.get('scene_refresh_interval', 0)
        self.discrete_action_dim = config['env'].get('discrete_action_dim', 3)
        self.checkpoint_manager = CheckpointManager(training_cfg, self.policies, self.optimizer)
        self.scene_refresher = SceneRefresher(self.scene_refresh_interval, self.config, self.device, policy_mapping_fn)
        self.run_dir = self.checkpoint_manager.run_dir
        self.checkpoint_dir = self.checkpoint_manager.checkpoint_dir
        self.best_checkpoint_dir = self.checkpoint_manager.best_dir
        self.log_dir = self.checkpoint_manager.log_dir
        logging_cfg = training_cfg.get("logging", {})
        logging_enabled = logging_cfg.get("enabled", True)
        tensorboard_enabled = logging_cfg.get("tensorboard", True)
        json_filename = logging_cfg.get("json_filename", "metrics.jsonl")
        self.metric_logger = None
        if logging_enabled:
            self.metric_logger = MetricLogger(
                log_dir=self.log_dir,
                json_filename=json_filename,
                enable_tensorboard=tensorboard_enabled,
            )
        self.history_len = config.get('cmtr', {}).get('history_len', 41)
        self.dt = config.get('cmtr', {}).get('dt', 0.1)
        # CausalMTR-BC style gradient accumulation: process several step-samples
        # before one optimizer.step() for CMTR updates.
        self.cmtr_update_accum_steps = int(config.get('cmtr', {}).get('update_accum_steps', 1))
        self.cmtr_update_accum_steps = max(1, self.cmtr_update_accum_steps)
        # Causal-style collate over multiple rollout steps before one forward.
        self.cmtr_collate_batch_steps = int(config.get('cmtr', {}).get('collate_batch_steps', 1))
        self.cmtr_collate_batch_steps = max(1, self.cmtr_collate_batch_steps)
        # Alignment checks.
        self.cmtr_check_reward_alignment = bool(config.get('cmtr', {}).get('check_reward_alignment', True))
        self.cmtr_check_logprob_alignment = bool(config.get('cmtr', {}).get('check_logprob_alignment', True))
        self.cmtr_logprob_atol = float(config.get('cmtr', {}).get('logprob_atol', 1e-4))
        self.cmtr_logprob_check_chunks = int(config.get('cmtr', {}).get('logprob_check_chunks', 3))


        init_obs = self.env.reset()
        init_obs_tensor = torch.as_tensor(init_obs, device=self.device)
        # Ensure the observation tensor has a batch dimension [Batch_size, num_agents, obs_dim]
        if init_obs_tensor.dim() == 2:
            init_obs_tensor = init_obs_tensor.unsqueeze(0)

        # Extract environment parameters
        self.num_envs = init_obs_tensor.shape[0]
        self.num_agents = init_obs_tensor.shape[1]
        self.obs_shape = tuple(init_obs_tensor.shape[2:])
        self.obs_dim = int(torch.prod(torch.tensor(self.obs_shape)))
        self.current_obs = init_obs_tensor
        
        # Extract action space parameters
        action_space = self.env.action_space
        

        if isinstance(action_space, gym.spaces.Discrete):
            self.is_discrete = True
            self.action_dim = action_space.n
        
        elif isinstance(action_space, gym.spaces.Box):
            self.is_discrete = False
            self.action_dim = action_space.shape[0]
        
        # else:
        #     raise NotImplementedError("Unsupported action space type")
        elif isinstance(action_space, gym.spaces.Tuple):
            self.is_discrete = False
            self.action_dim = len(action_space.spaces)
        
        self.controlled_masks = self.env.cont_agent_mask.to(self.device)
        self.policy_masks = policy_mapping_fn(
            controlled_masks=self.controlled_masks,
            config = self.config,
            device = self.device,
        )

        self.policy_name_to_id = {
            name: i for i, name in enumerate(self.policies.keys())
        }

        self.prev_dones = torch.zeros((self.num_envs, self.num_agents), dtype=torch.bool, device=self.device)
        
        batch_size = self.num_envs * self.num_agents
        self.buffer = rolloutbuffer_class(
            rollout_len = self.rollout_len,
            batch_size = batch_size,
            obs_dim = self.obs_dim,
            discrete_action_dim = self.discrete_action_dim,
            action_dim = self.action_dim,
            gamma = self.gamma,
            gae_lambda = self.gae_lambda,
            is_discrete = True,
            device = self.device,
        )

        self.cmtr_collector = cmtr_collector(
            device=self.device,
            prior_frame=self.history_len,
            max_history=max(self.history_len, self.rollout_len + 8),
        )
        self.waymo_dataset = waymo_dataset
        # Per-step CMTR center-level samples used by PPO update.
        self.cmtr_rollout_samples = []

    @staticmethod
    def _tree_to_cpu(x):
        if torch.is_tensor(x):
            return x.detach().cpu()
        if isinstance(x, dict):
            return {k: PPOTrainer._tree_to_cpu(v) for k, v in x.items()}
        if isinstance(x, list):
            return [PPOTrainer._tree_to_cpu(v) for v in x]
        if isinstance(x, tuple):
            return tuple(PPOTrainer._tree_to_cpu(v) for v in x)
        return x

    @staticmethod
    def _tree_to_device(x, device):
        if torch.is_tensor(x):
            return x.to(device)
        if isinstance(x, dict):
            return {k: PPOTrainer._tree_to_device(v, device) for k, v in x.items()}
        if isinstance(x, list):
            return [PPOTrainer._tree_to_device(v, device) for v in x]
        if isinstance(x, tuple):
            return tuple(PPOTrainer._tree_to_device(v, device) for v in x)
        return x

    @staticmethod
    def _collate_cmtr_obs_batches(obs_list, device):
        """
        Collate a list of CMTR batch_dict (one per rollout step) into a single
        batch_dict, similar to CausalMTR-BC DataLoader collate behavior.
        """
        if len(obs_list) == 1:
            return PPOTrainer._tree_to_device(obs_list[0], device)

        pad_2nd_keys = {
            'obj_trajs', 'obj_trajs_mask', 'map_polylines', 'map_polylines_mask', 'map_polylines_center',
            'obj_trajs_pos', 'obj_trajs_last_pos', 'obj_trajs_future_state', 'obj_trajs_future_mask',
            'obj_fjmp_label', 'center_object_fjmp_label'
        }
        pad_2nd3rd_keys = {'obj_fjmp_label'}
        np_concat_keys = {'scenario_id', 'obj_types', 'obj_ids', 'center_objects_type', 'center_objects_id'}

        def _to_np(v):
            if isinstance(v, np.ndarray):
                return v
            if torch.is_tensor(v):
                return v.detach().cpu().numpy()
            return np.asarray(v)

        def _to_t(v):
            if torch.is_tensor(v):
                return v.to(device)
            if isinstance(v, np.ndarray):
                return torch.from_numpy(v).to(device)
            return v

        merged = {
            "batch_size": 0,
            "batch_sample_count": [],
            "input_dict": {},
        }

        for obs in obs_list:
            if "batch_sample_count" in obs:
                merged["batch_sample_count"].extend([int(x) for x in obs["batch_sample_count"]])
            if "batch_size" in obs:
                merged["batch_size"] += int(obs["batch_size"])
            elif "batch_sample_count" in obs:
                merged["batch_size"] += len(obs["batch_sample_count"])

        input_keys = set()
        for obs in obs_list:
            input_keys.update(obs["input_dict"].keys())

        for key in input_keys:
            vals = [obs["input_dict"][key] for obs in obs_list if key in obs["input_dict"]]
            v0 = vals[0]

            if key in np_concat_keys:
                merged["input_dict"][key] = np.concatenate([_to_np(v) for v in vals], axis=0)
                continue

            if torch.is_tensor(v0) or isinstance(v0, np.ndarray):
                tvals = [_to_t(v) for v in vals]
                if key in pad_2nd3rd_keys:
                    merged["input_dict"][key] = common_utils.merge_batch_by_padding_2nd3rd_dim(tvals)
                elif key in pad_2nd_keys:
                    merged["input_dict"][key] = common_utils.merge_batch_by_padding_2nd_dim(tvals)
                else:
                    try:
                        merged["input_dict"][key] = torch.cat(tvals, dim=0)
                    except Exception:
                        if tvals[0].ndim in (2, 3, 4):
                            merged["input_dict"][key] = common_utils.merge_batch_by_padding_2nd_dim(tvals)
                        else:
                            raise
                continue

            # Fallback for scalar/list metadata.
            merged["input_dict"][key] = np.concatenate([np.atleast_1d(_to_np(v)) for v in vals], axis=0)

        top_keys = set()
        for obs in obs_list:
            top_keys.update(obs.keys())
        for key in top_keys:
            if key in {"input_dict", "batch_size", "batch_sample_count"}:
                continue
            vals = [obs[key] for obs in obs_list if key in obs]
            if len(vals) == 0:
                continue
            v0 = vals[0]
            if torch.is_tensor(v0):
                merged[key] = torch.cat([v.to(device) for v in vals], dim=0)
            elif isinstance(v0, np.ndarray):
                merged[key] = np.concatenate(vals, axis=0)
            else:
                merged[key] = vals[-1]

        return merged

    def _collate_cmtr_step_samples(self, samples, device):
        """
        Collate rollout step-samples to one CMTR train batch.
        """
        obs_batch = self._collate_cmtr_obs_batches([s["obs_cmtr"] for s in samples], device=device)
        actions_center_raw = torch.cat(
            [s.get("actions_center_raw", s["actions_center"]).to(device).long() for s in samples], dim=0
        )
        old_logp_center = torch.cat([s["old_logp_center"].to(device) for s in samples], dim=0)
        adv_center = torch.cat([s["adv_center"].to(device) for s in samples], dim=0)
        ret_center = torch.cat([s["ret_center"].to(device) for s in samples], dim=0)
        train_mask = torch.cat([s["train_mask"].to(device).bool() for s in samples], dim=0)
        return {
            "obs_cmtr": obs_batch,
            "actions_center_raw": actions_center_raw,
            "old_logp_center": old_logp_center,
            "adv_center": adv_center,
            "ret_center": ret_center,
            "train_mask": train_mask,
        }
        # self.cmtr_collector = cmtr_collector(
        #     device=self.device,
        #     history_len=self.history_len,
        #     dt = self.dt,
        # )

        # self.cmtr_buffer = cmtr_rollout(
        #     rollout_len=self.rollout_len,
        #     batch_size=batch_size,
        #     gamma=self.gamma,
        #     gae_lambda=self.gae_lambda,
        #     device=self.device,
        #     is_discrete=self.is_discrete,
        #     action_dim=self.action_dim,
        #     obs_dim=self.obs_dim,
        # )



    # ------------------ Rollout Collection ----------------- #

    def collect_rollouts(self):    
        T, B = self.rollout_len, self.buffer.batch_size
        device = self.device
        self.buffer.reset()
        self.cmtr_rollout_samples = []
        obs_t = self.current_obs

        # Ensure CMTR history is warmed up to prior_frame before rollout
        if self.cmtr_collector is not None:
            self.cmtr_collector.reset(self.env)
            self.cmtr_collector.warmup(self.env, steps=self.history_len)
            obs_t = torch.as_tensor(self.env.get_obs(), device=device)

        # Rollout information
        policy_controlled_masks = torch.zeros((self.num_envs, self.num_agents), dtype=torch.bool, device=device)
        policy_metrics = {}
        for name in self.policies:
            mask = self.policy_masks[name].to(device)  # [E, A]
            policy_controlled_masks |= mask
            policy_metrics[name] = {
                "mask": mask,   
                "reward": torch.zeros((self.num_envs,), dtype=torch.float32, device=device),
                "trajectories": torch.zeros((self.num_envs,), dtype=torch.float32, device=device),
                "goal_achieved": torch.zeros((self.num_envs,), dtype=torch.float32, device=device),
                "collided": torch.zeros((self.num_envs,), dtype=torch.float32, device=device),
                "off_road": torch.zeros((self.num_envs,), dtype=torch.float32, device=device),
            }

        current_episode_rewards = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=device)
        current_episode_collided = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=device)
        current_episode_off_road = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=device)
        last_dones_flat = None
        cmtr_collect_seconds = 0.0
        cmtr_policy_seconds = 0.0
        cmtr_steps = 0

        # self.cmtr_collector.full_reset()
        # self.env.reset()

        for t in range(T):
            print("[DEBUG]: PPO Rollout Step ", t+1, "/", T, end='\r')
            # Active mask for controlled agents in undone environments
            active_masks = (~self.prev_dones).view(B).to(dtype=torch.float32)
            obs_cmtr = None
            cmtr_sample = None

            obs_t = obs_t.to(device)
            obs_flat = obs_t.view(B, self.obs_dim) 


            if self.is_discrete:
                actions_all = torch.zeros(B, self.discrete_action_dim, dtype=torch.float32, device=device)
            else:
                actions_all = torch.zeros(B, self.action_dim, device=device)
            actions_cmtr_modes = torch.zeros(B, dtype=torch.long, device=device)
            values_all = torch.zeros(B, device=device)
            log_probs_all = torch.zeros(B, device=device)

            policy_ids_flat = torch.full(
                (B,),
                fill_value=-1,
                dtype=torch.long,
                device=device,
            )

            for name, policy in self.policies.items():
                mask = self.policy_masks[name].to(device)
                # Do not query policies for agents that have already finished.
                mask_alive = mask & (~self.prev_dones)
                mask_flat = mask_alive.view(B)

                if name == 'cmtr':
                    if not mask_flat.any():
                        continue
                    # obs_cmtr = self.cmtr_collector.collect(self.env)
                    self.cmtr_collector.collect_once(self.env)
                    obs_cmtr = self.cmtr_collector.build_batch_dict(
                        env=self.env,
                        waymo_dataset=self.waymo_dataset,
                        future_frame=1,
                    )

                    with torch.no_grad():
                        actions, actions_env, logp, vals, entropy, aux = policy(
                            obs_cmtr=obs_cmtr,
                            controlled_agents_mask=mask_alive,
                            deterministic=False,
                            env=self.env,
                            return_aux=True,
                        )
                    cmtr_steps += 1
                    actions = actions.view(-1)
                    logp = logp.view(-1)
                    vals = vals.view(-1)
                    actions_env = actions_env[:, :, 0, :]
                    actions_env_flat = actions_env.reshape(-1, 3)

                    actions_cmtr_modes[mask_flat] = actions[mask_flat]
                    actions_all[mask_flat] = actions_env_flat[mask_flat]
                    log_probs_all[mask_flat] = logp[mask_flat]
                    values_all[mask_flat] = vals[mask_flat]
                    policy_ids_flat[mask_flat] = self.policy_name_to_id[name]

                    cmtr_sample = {
                        # Keep rollout cache on CPU to avoid GPU OOM.
                        "obs_cmtr": self._tree_to_cpu(obs_cmtr),
                        "actions_center": aux["center_mode_idx"].clone().detach().cpu(),
                        "actions_center_raw": aux["center_mode_raw_idx"].clone().detach().long().cpu(),
                        "old_logp_center": aux["center_log_probs"].clone().detach().cpu(),
                        "old_val_center": aux["center_values"].clone().detach().cpu(),
                        "center_world_idx": aux["center_world_idx"].clone().detach().long().cpu(),
                        "center_agent_idx": aux["center_agent_idx"].clone().detach().long().cpu(),
                        "train_mask": (
                            aux["center_controlled_mask"]
                            & (aux["center_agent_idx"] >= 0)
                        ).clone().detach().bool().cpu(),
                    }

                    continue

                obs_p = obs_flat[mask_flat]
                if obs_p.numel() == 0:
                    continue

                with torch.no_grad():
                    acts_p, logp_p, vals_p, _ = policy(obs_p)
                    logp_p = logp_p.view(-1)
                    vals_p = vals_p.view(-1)

                if self.is_discrete:
                    acts_p = acts_p.view(-1).to(dtype=torch.long, device=device)
                    actions_all[mask_flat] = acts_p
                else:
                    acts_p = acts_p.view(-1, self.action_dim).to(device)
                    actions_all[mask_flat] = acts_p
                log_probs_all[mask_flat] = logp_p.to(device)
                values_all[mask_flat] = vals_p.to(device)

                pid = self.policy_name_to_id[name]
                policy_ids_flat[mask_flat] = pid


            if self.is_discrete:
                actions_all = actions_all.view(self.num_envs, self.num_agents, self.discrete_action_dim)
            else:
                actions_all = actions_all.view(self.num_envs, self.num_agents, self.action_dim)

            # Step the environment
            # [E, A, obs_dim], [E, A], [E, A], dict of [E, A]
            self.env.step_dynamics(actions_all)
            
            # Sanity Check
            # expert_actions, _, _, _ = self.env.get_expert_actions()
            # idx = self.history_len + t % 50
            # self.env.step_dynamics(expert_actions[:,:, idx, :])
            #self.cmtr_collector.collect_once(self.env)
            next_obs = self.env.get_obs()
            rewards = self.env.get_rewards() 
            dones = self.env.get_dones()
            infos = self.env.get_infos()

            next_obs_t = torch.as_tensor(next_obs, device=device)
            rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device)
            dones_t = torch.as_tensor(dones, dtype=torch.bool, device=device)
          
            rewards_flat = rewards_t.view(B)
            dones_flat = dones_t.view(B)
            controlled_mask_flat = self.controlled_masks.view(B)
            actions_all = actions_all.view(B, -1)

            self.buffer.add(
                obs = obs_flat,
                actions = actions_all,
                actions_cmtr_modes=actions_cmtr_modes,
                rewards = rewards_flat,
                dones = dones_flat,
                values = values_all,
                log_probs = log_probs_all,
                controlled_masks = controlled_mask_flat,
                policy_ids = policy_ids_flat,
                active_masks = active_masks,
                # CMTR rollout samples are stored separately in CPU cache.
                obs_cmtr = None,
            )
            self.cmtr_rollout_samples.append(cmtr_sample)

            off_road_t = torch.as_tensor(infos.off_road, device=device)
            collided_t = torch.as_tensor(infos.collided, device=device)
            goal_t = torch.as_tensor(infos.goal_achieved, device=device)      
            current_episode_rewards += rewards_t
            current_episode_collided += collided_t
            current_episode_off_road += off_road_t

            newly_done_agents = dones_t & (~self.prev_dones)
            for name in self.policies:
                m = policy_metrics[name]
                mask = m["mask"]
                newly_done_policy_agents = newly_done_agents & mask

                if newly_done_policy_agents.any():
                    m['trajectories'] += newly_done_policy_agents.float().sum(dim=1)
                    m["goal_achieved"] += (goal_t & newly_done_policy_agents).float().sum(dim=1)
                    env_indices = newly_done_policy_agents.nonzero(as_tuple=True)[0]
                    temp_rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
                    temp_collided = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
                    temp_off_road = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
                    temp_rewards.index_add_(0, env_indices, current_episode_rewards[newly_done_policy_agents])
                    temp_collided.index_add_(0, env_indices, current_episode_collided[newly_done_policy_agents])
                    temp_off_road.index_add_(0, env_indices, current_episode_off_road[newly_done_policy_agents])
                    m["reward"] += temp_rewards
                    m["collided"] += temp_collided
                    m["off_road"] += temp_off_road

            current_episode_rewards[dones_t] = 0.0
            current_episode_collided[dones_t] = 0.0
            current_episode_off_road[dones_t] = 0.0

            # A world is done when all controlled agents in that world are done.
            dones_env = ((~self.controlled_masks) | dones_t).all(dim=1)
            self.prev_dones |= dones_t
            #episode_lengths[dones_env] = t

            # Reset all worlds only when all controlled agents across the batch are done.
            all_done = bool(dones_env.all().item())
            if all_done:
                self.env.reset()
                self.prev_dones.zero_()

                if self.cmtr_collector is not None:
                    self.cmtr_collector.reset(self.env)
                    self.cmtr_collector.warmup(self.env, steps=self.history_len)

                reset_obs = self.env.get_obs()
                next_obs_t = torch.as_tensor(reset_obs, device=device)

                # Refresh masks after global reset in case controllable agents change.
                self.controlled_masks = self.env.cont_agent_mask.to(self.device)
                self.policy_masks = policy_mapping_fn(
                    controlled_masks=self.controlled_masks,
                    config=self.config,
                    device=self.device,
                )

                # Keep per-policy metric masks aligned with latest env masks.
                policy_controlled_masks.zero_()
                for name in self.policies:
                    mask = self.policy_masks[name].to(device)
                    policy_controlled_masks |= mask
                    policy_metrics[name]["mask"] = mask

            obs_t = next_obs_t
            last_dones_flat = dones_flat
            
        
        self.current_obs = obs_t
        obs_flat_last = obs_t.to(device).view(B, self.obs_dim)
        last_values_all = torch.zeros(B, dtype=torch.float32, device=device)
        with torch.no_grad():
            for name, policy in self.policies.items():
                mask_env = self.policy_masks[name].to(device=device)
                mask_flat = mask_env.view(B)
                obs_last_p = obs_flat_last[mask_flat]
                if obs_last_p.numel() == 0:
                    continue
                if name == 'cmtr':
                    # obs_cmtr_last = self.cmtr_collector.collect(self.env)
                    self.cmtr_collector.collect_once(self.env)
                    obs_cmtr_last = self.cmtr_collector.build_batch_dict(
                        env=self.env,
                        waymo_dataset=self.waymo_dataset,
                        future_frame=1,
                    )
                    
                    _, _, _, vals_last_p, _ = policy(
                        obs_cmtr=obs_cmtr_last,
                        controlled_agents_mask=mask_env,
                        deterministic=False,
                        env=self.env,
                    )
                    vals_last_p = vals_last_p.view(-1)
                    last_values_all[mask_flat] = vals_last_p[mask_flat].to(device=device)
                else:
                    _, _, vals_last_p, _, = policy(obs_last_p)
                    vals_last_p = vals_last_p.view(-1)
                    last_values_all[mask_flat] = vals_last_p.to(device=device)
                

        self.buffer.compute_returns_and_advantages(
            last_values=last_values_all,
            last_dones=last_dones_flat,
        )
        self._prepare_cmtr_rollout_targets()

        rollout_info = {
            "policy_metrics": policy_metrics,
            "timing": {
                "cmtr_collect_seconds": cmtr_collect_seconds,
                "cmtr_policy_seconds": cmtr_policy_seconds,
                "cmtr_total_seconds": cmtr_collect_seconds + cmtr_policy_seconds,
                "cmtr_steps": cmtr_steps,
                "cmtr_collect_ms_per_step": (cmtr_collect_seconds / cmtr_steps * 1000.0) if cmtr_steps > 0 else 0.0,
                "cmtr_policy_ms_per_step": (cmtr_policy_seconds / cmtr_steps * 1000.0) if cmtr_steps > 0 else 0.0,
            },
        }
        return rollout_info

    def _prepare_cmtr_rollout_targets(self):
        """Attach center-level advantages/returns to stored CMTR rollout samples."""
        if not self.cmtr_rollout_samples:
            return

        adv_env = self.buffer.advantages.view(
            self.rollout_len, self.num_envs, self.num_agents
        )
        ret_env = self.buffer.returns.view(
            self.rollout_len, self.num_envs, self.num_agents
        )

        adv_for_norm = []
        for t, sample in enumerate(self.cmtr_rollout_samples):
            if sample is None:
                continue
            world_idx = sample["center_world_idx"].to(adv_env.device)
            agent_idx = sample["center_agent_idx"].to(adv_env.device)
            train_mask = sample["train_mask"].to(adv_env.device)

            adv_center = torch.zeros_like(
                sample["old_logp_center"], dtype=torch.float32, device=adv_env.device
            )
            ret_center = torch.zeros_like(
                sample["old_logp_center"], dtype=torch.float32, device=ret_env.device
            )

            if train_mask.any():
                adv_center[train_mask] = adv_env[t, world_idx[train_mask], agent_idx[train_mask]]
                ret_center[train_mask] = ret_env[t, world_idx[train_mask], agent_idx[train_mask]]
                if self.cmtr_check_reward_alignment:
                    adv_expected = adv_env[t, world_idx[train_mask], agent_idx[train_mask]]
                    ret_expected = ret_env[t, world_idx[train_mask], agent_idx[train_mask]]
                    if not torch.allclose(adv_center[train_mask], adv_expected, atol=1e-6, rtol=1e-6):
                        raise RuntimeError(f"CMTR advantage alignment mismatch at rollout step {t}.")
                    if not torch.allclose(ret_center[train_mask], ret_expected, atol=1e-6, rtol=1e-6):
                        raise RuntimeError(f"CMTR return alignment mismatch at rollout step {t}.")
                adv_for_norm.append(adv_center[train_mask].detach().cpu())

            sample["adv_center"] = adv_center.detach().cpu()
            sample["ret_center"] = ret_center.detach().cpu()

        if self.adv_norm and len(adv_for_norm) > 0:
            stacked = torch.cat(adv_for_norm, dim=0)
            mean = stacked.mean()
            std = stacked.std().clamp_min(1e-8)
            for sample in self.cmtr_rollout_samples:
                if sample is None:
                    continue
                sample["adv_center"] = (sample["adv_center"] - mean) / std

    def _update_cmtr_policy(self, stats):
        """Run PPO update for CMTR on center-level samples."""
        if "cmtr" not in self.policies:
            return {"updates": 0, "valid_samples": 0, "total_centers": 0, "seconds": 0.0, "accum_steps": self.cmtr_update_accum_steps, "collate_steps": self.cmtr_collate_batch_steps}
        if not self.config["policies"]["cmtr"].get("trainable", True):
            return {"updates": 0, "valid_samples": 0, "total_centers": 0, "seconds": 0.0, "accum_steps": self.cmtr_update_accum_steps, "collate_steps": self.cmtr_collate_batch_steps}

        t0 = time.time()
        device = self.device
        cmtr_policy = self.policies["cmtr"]
        cmtr_optimizer = self.optimizer["cmtr"]
        valid_samples = [
            s for s in self.cmtr_rollout_samples
            if s is not None and bool(s["train_mask"].any().item())
        ]
        total_centers = int(
            sum(int(s["train_mask"].sum().item()) for s in valid_samples)
        )
        print(
            f"[UPDATE][CMTR] valid_step_samples={len(valid_samples)}, "
            f"total_train_centers={total_centers}"
        )
        if len(valid_samples) == 0:
            return {
                "updates": 0,
                "valid_samples": 0,
                "total_centers": 0,
                "seconds": time.time() - t0,
                "accum_steps": self.cmtr_update_accum_steps,
                "collate_steps": self.cmtr_collate_batch_steps,
            }

        num_updates = 0
        accum_steps = self.cmtr_update_accum_steps
        collate_steps = self.cmtr_collate_batch_steps
        pre_step_logprob_checks = 0
        # Pre-collate rollout step samples once (Causal-style), then reuse in all PPO epochs.
        # Keep cached chunks on CPU to avoid GPU memory spikes.
        pre_collated_chunks = []
        cpu_device = torch.device("cpu")
        for start in range(0, len(valid_samples), collate_steps):
            samples_chunk = valid_samples[start:start + collate_steps]
            chunk_cpu = self._collate_cmtr_step_samples(samples_chunk, device=cpu_device)
            pre_collated_chunks.append(chunk_cpu)

        for _ in range(self.ppo_epochs):
            ep_t0 = time.time()
            random.shuffle(pre_collated_chunks)
            ep_updates = 0
            ep_centers = 0
            ep_grad_norms = []
            cmtr_optimizer.zero_grad()
            accum_count = 0
            has_pending_grad = False
            for chunk_cpu in pre_collated_chunks:
                chunk = self._tree_to_device(chunk_cpu, device=device)
                train_mask = chunk["train_mask"]
                obs_cmtr = chunk["obs_cmtr"]
                actions_center_raw = chunk["actions_center_raw"]
                old_logp_center = chunk["old_logp_center"]
                adv_center = chunk["adv_center"]
                ret_center = chunk["ret_center"]

                if train_mask.any():
                    if not torch.isfinite(adv_center[train_mask]).all():
                        raise RuntimeError("CMTR adv_center contains non-finite values.")
                    if not torch.isfinite(ret_center[train_mask]).all():
                        raise RuntimeError("CMTR ret_center contains non-finite values.")

                ep_centers += int(train_mask.sum().item())
                logp_new, values_new, entropy, valid_action_mask = cmtr_policy.evaluate_actions(
                    obs_cmtr,
                    actions_center_raw,
                    None,
                    env=None,
                    actions_are_raw=True,
                    return_valid_mask=True,
                )
                train_mask = train_mask & valid_action_mask
                if not train_mask.any():
                    continue

                # Pre-update consistency check: old rollout log-prob should align
                # with recomputed log-prob before any optimizer step.
                if (
                    self.cmtr_check_logprob_alignment
                    and num_updates == 0
                    and pre_step_logprob_checks < self.cmtr_logprob_check_chunks
                ):
                    lp_diff = (logp_new[train_mask] - old_logp_center[train_mask]).abs()
                    max_diff = float(lp_diff.max().item())
                    if max_diff > self.cmtr_logprob_atol:
                        raise RuntimeError(
                            f"CMTR old/new log_prob mismatch before update: max_diff={max_diff:.6g}, "
                            f"tol={self.cmtr_logprob_atol:.6g}"
                        )
                    pre_step_logprob_checks += 1

                policy_loss = compute_actor_loss(
                    new_log_probs=logp_new[train_mask],
                    old_log_probs=old_logp_center[train_mask],
                    advantages=adv_center[train_mask],
                    clip_epsilon=self.clip_eps,
                )
                value_loss = (
                    values_new[train_mask] - ret_center[train_mask]
                ).pow(2).mean()
                entropy_mean = entropy[train_mask].mean()
                entropy_loss = -entropy_mean
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )

                # CausalMTR-BC style mini-batch accumulation:
                # backprop several step-samples then take one optimizer step.
                (loss / float(accum_steps)).backward()
                has_pending_grad = True
                accum_count += 1
                if accum_count >= accum_steps:
                    grad_norm = nn.utils.clip_grad_norm_(
                        cmtr_policy.parameters(),
                        self.max_grad_norm,
                    )
                    ep_grad_norms.append(float(grad_norm.item()))
                    cmtr_optimizer.step()
                    cmtr_optimizer.zero_grad()
                    accum_count = 0
                    ep_updates += 1
                    num_updates += 1

                stats["cmtr"]["policy_loss"] += policy_loss.item()
                stats["cmtr"]["value_loss"] += value_loss.item()
                stats["cmtr"]["entropy"] += entropy_mean.item()
                stats["cmtr"]["n"] += 1
            if has_pending_grad and accum_count > 0:
                grad_norm = nn.utils.clip_grad_norm_(
                    cmtr_policy.parameters(),
                    self.max_grad_norm,
                )
                ep_grad_norms.append(float(grad_norm.item()))
                cmtr_optimizer.step()
                cmtr_optimizer.zero_grad()
                ep_updates += 1
                num_updates += 1
            grad_mean = float(np.mean(ep_grad_norms)) if len(ep_grad_norms) > 0 else 0.0
            grad_max = float(np.max(ep_grad_norms)) if len(ep_grad_norms) > 0 else 0.0
            print(
                f"[UPDATE][CMTR] epoch_done updates={ep_updates}, "
                f"centers={ep_centers}, grad_norm(mean/max)={grad_mean:.4f}/{grad_max:.4f}, "
                f"sec={time.time() - ep_t0:.3f}"
            )
        return {
            "updates": num_updates,
            "valid_samples": len(valid_samples),
            "total_centers": total_centers,
            "seconds": time.time() - t0,
            "accum_steps": accum_steps,
            "collate_steps": collate_steps,
        }

    # ------------------ PPO Update ----------------- #

    def update(self):
        update_t0 = time.time()
        device = self.device
        policy_ids = self.buffer.policy_ids
        controlled_masks = self.buffer.controlled_masks
        advantages = self.buffer.advantages
        returns = self.buffer.returns
        old_log_probs = self.buffer.log_probs
        obs = self.buffer.obs
        actions = self.buffer.actions
        old_values = self.buffer.values
        active_masks = self.buffer.active_masks
   
        print(
            f"[UPDATE] start rollout_len={self.rollout_len}, "
            f"buffer_batch={self.buffer.batch_size}"
        )
        valid = controlled_masks.bool() & (policy_ids >= 0) & (active_masks > 0.0)
        obs = obs[valid]
        actions = actions[valid]
        advantages = advantages[valid]
        returns = returns[valid]
        old_log_probs = old_log_probs[valid]
        old_values = old_values[valid]
        policy_ids = policy_ids[valid]
        
        num_samples = obs.shape[0]
        print(f"[UPDATE] valid_agent_samples={num_samples}")
        batch_size = self.minibatch_size
        stats = {
            name: {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "n": 0
                }
            for name in self.policies.keys()
        }
        agent_update_steps = 0
        agent_t0 = time.time()

        if self.adv_norm:
            for name in self.policies.keys():
                pid = self.policy_name_to_id[name]
                m = (policy_ids == pid)
                if m.any():
                    a = advantages[m]
                    advantages[m] = (a - a.mean()) / (a.std() + 1e-8)

        for epoch in range(self.ppo_epochs):
            perm = torch.randperm(num_samples, device=device)

            for start in range(0, num_samples, batch_size):
                end = start + batch_size
                idx = perm[start:end]

                obs_b = obs[idx]
                actions_b = actions[idx]
                adv_b = advantages[idx]
                ret_b = returns[idx]
                old_logp_b = old_log_probs[idx]
                policy_ids_b = policy_ids[idx]
                old_values_b = old_values[idx]

                for name, policy in self.policies.items():
                    pid = self.policy_name_to_id[name]
                    mask = (policy_ids_b == pid)

                    if mask.sum() == 0:
                        continue
                    
                    if not self.config["policies"][name].get("trainable", True):
                        continue
                        
                    if name == 'cmtr':
                        continue           

                    obs_p = obs_b[mask]
                    actions_p = actions_b[mask]
                    adv_p = adv_b[mask]
                    ret_p = ret_b[mask]
                    old_logp_p = old_logp_b[mask]
                    old_val_p = old_values_b[mask]

                    logp_new, values_new, entropy_p = policy.evaluate_actions(obs_p, actions_p)
                    # Policy loss
                    policy_loss = compute_actor_loss(
                        new_log_probs=logp_new,
                        old_log_probs=old_logp_p,
                        advantages=adv_p,
                        clip_epsilon=self.clip_eps,
                    )
                    # Value loss
                    value_loss = (values_new - ret_p).pow(2).mean()

                    # Entropy bonus
                    entropy_mean = entropy_p.mean()
                    entropy_loss = -entropy_mean

                    loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                    self.optimizer[name].zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        policy.parameters(),
                        self.max_grad_norm,
                    )
                    self.optimizer[name].step()
                    stats[name]["policy_loss"] += policy_loss.item()
                    stats[name]["value_loss"]  += value_loss.item()
                    stats[name]["entropy"]     += entropy_mean.item()   
                    stats[name]["n"]           += 1
                    agent_update_steps += 1

        agent_sec = time.time() - agent_t0
        print(
            f"[UPDATE] agent_branch_done steps={agent_update_steps}, sec={agent_sec:.3f}"
        )

        # CMTR uses a dedicated center-level rollout stream.
        cmtr_info = self._update_cmtr_policy(stats)
        print(
            f"[UPDATE] cmtr_branch_done updates={cmtr_info['updates']}, "
            f"valid_samples={cmtr_info['valid_samples']}, centers={cmtr_info['total_centers']}, "
            f"sec={cmtr_info['seconds']:.3f}"
        )
        print(f"[UPDATE] done total_sec={time.time() - update_t0:.3f}")

        out = {}
        for name, s in stats.items():
            if s["n"] == 0:
                out[name] = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
            else:
                out[name] = {
                    "policy_loss": s["policy_loss"] / s["n"],
                    "value_loss":  s["value_loss"]  / s["n"],
                    "entropy":     s["entropy"]     / s["n"],
                }

        return out
    
    # ------------------ Training Loop ----------------- #

    def train(self, num_iteraions: int = 100, num_eval_episodes: int = 100):
        start_time = time.time()
        self.env.reset()
        #self.cmtr_collector.full_reset()

        for it in range(0, num_iteraions):
            eval_results = None

            # if self.eval_interval > 0 and it % self.eval_interval == 0:
            #     eval_results = self.evaluate_policy(num_eval_episodes=num_eval_episodes)

            iter_t0 = time.time()
            rollout_info = self.collect_rollouts()
            time_rollouts = time.time() - iter_t0
            update_info = self.update()
            # for scheduler in self.scheduler.values():
            #     if scheduler is not None:
            #         scheduler.step()
            time_update = time.time() - iter_t0 - time_rollouts

            pm = rollout_info.get("policy_metrics", {})
            rollout_stats = {}
            for name, m in pm.items():
                traj = m["trajectories"].sum().item()
                goals = m["goal_achieved"].sum().item()
                colls = m["collided"].sum().item()
                offrd = m["off_road"].sum().item()
                rewards = m["reward"].sum().item()

                rollout_stats[name] = {
                    "traj": traj,
                    "goal_rate": (goals / traj) if traj > 0 else 0.0,
                    "coll_rate": (colls / traj) if traj > 0 else 0.0,
                    "off_rate": (offrd / traj) if traj > 0 else 0.0,
                    "rewards": (rewards / traj) if traj > 0 else 0.0,
                }

            sec_iter = time.time() - iter_t0
            sec_total = time.time() - start_time
            print(f"\n[Iter {it+1}/{num_iteraions}] sec/iter={sec_iter:.3f} total={sec_total/60:.1f}min, rollouts={time_rollouts:.3f}s, update={time_update:.3f}s")
            timing_stats = {
                "iter_seconds": sec_iter,
                "rollout_seconds": time_rollouts,
                "update_seconds": time_update,
                "total_minutes": sec_total / 60.0,
            }
            
            if self.metric_logger:
                self.metric_logger.log_iteration(
                    iteration=it + 1,
                    rollout_stats=rollout_stats,
                    update_stats=update_info,
                    eval_stats=eval_results,
                    timings=timing_stats,
                )
            
            if self.verbose == True:
                for name in self.policies.keys():
                    policy_config = self.config['policies'][name]

                    if not policy_config['trainable'] or policy_config["num_controlled_agents"] == 0:
                        continue
                    u = update_info.get(name, {})
                    r = rollout_stats.get(name, {})
                    print(
                        f"  {name}: \n"
                        f"Policy Loss   = {u.get('policy_loss',0):.4f}, \n"
                        f"Value Loss    = {u.get('value_loss',0):.4f}, \n"
                        f"Entropy Loss  = {u.get('entropy',0):.4f}, \n"
                        f"Reward        = {r.get('rewards',0):.4f}, \n"
                        f"Success Rate  = {r.get('goal_rate',0):.2%}, \n"
                        f"Collide Rate  = {r.get('coll_rate',0):.2%}, \n"
                        f"Off Road Rate = {r.get('off_rate',0):.2%} \n"
                    )

            if self.save_interval and ((it + 1) % self.save_interval == 0):
                self.checkpoint_manager.save_checkpoint(
                    iteration=it + 1,
                    extra={
                        "rollout_stats": rollout_stats,
                        "update_info": update_info,
                    },
                )

            if eval_results:
                self.checkpoint_manager.save_best(iteration=it + 1, eval_results=eval_results)

            refresh_result = self.scene_refresher.maybe_refresh(iteration=it + 1, env=self.env)
            if refresh_result is not None:
                new_obs, controlled_masks, policy_masks = refresh_result
                self.current_obs = new_obs
                self.controlled_masks = controlled_masks
                self.policy_masks = policy_masks
                self.prev_dones = torch.zeros_like(self.prev_dones)

        # Always store final checkpoint
        self.checkpoint_manager.save_checkpoint(iteration=num_iteraions, extra={"final": True})
        if self.metric_logger:
            self.metric_logger.close()

    # ------------------ Policy Evaluation ----------------- #

    def evaluate_policy(self, num_eval_episodes: int = 10):

        if self.eval_env is None:
            print("No eval_env provided. Skipping evaluation.")
            return {}
            
        for policy in self.policies.values():
            policy.eval()

        print(f"\n--- Starting Evaluation (Target: {num_eval_episodes} episodes) ---")


        obs = self.eval_env.reset()
        obs_t = torch.as_tensor(obs, device=self.device)
        if obs_t.dim() == 2:
            obs_t = obs_t.unsqueeze(0) 
        
        N_envs = obs_t.shape[0]
        N_agents = obs_t.shape[1]
        B = N_envs * N_agents
        action_dim = self.action_dim


        eval_policy_masks = policy_mapping_fn(
            controlled_masks=self.eval_env.cont_agent_mask.to(self.device),
            config = self.config,
            device = self.device,
        )

        eval_metrics = {
            name: {"reward": [], "collided": [], "off_road": [], "goal_achieved": []} 
            for name in self.policies
        }
        
        current_rewards = torch.zeros((N_envs, N_agents), device=self.device)
        current_collided = torch.zeros((N_envs, N_agents), device=self.device)
        current_off_road = torch.zeros((N_envs, N_agents), device=self.device)
        
        # Record which agents have finished their episodes
        has_finished = torch.zeros((N_envs, N_agents), dtype=torch.bool, device=self.device)
        
        total_episodes_collected = 0

        with torch.no_grad():
            while total_episodes_collected < num_eval_episodes:
                
                obs_flat = obs_t.view(B, self.obs_dim)
                
                if self.is_discrete:
                    actions_all = torch.zeros(B, dtype=torch.long, device=self.device)
                else:
                    actions_all = torch.zeros(B, action_dim, device=self.device)

                for name, policy in self.policies.items():
                    mask = eval_policy_masks[name].view(B)
                    obs_p = obs_flat[mask]
                    if obs_p.numel() == 0: continue
                    
                    acts_p, _, _, _ = policy(obs_p, deterministic=True)
                    
                    if self.is_discrete:
                        actions_all[mask] = acts_p.view(-1).long()
                    else:
                        actions_all[mask] = acts_p.view(-1, action_dim)

                if self.is_discrete:
                    actions_env = actions_all.view(N_envs, N_agents)
                else:
                    actions_env = actions_all.view(N_envs, N_agents, action_dim)

                self.eval_env.step_dynamics(actions_env)
                
                next_obs = self.eval_env.get_obs()
                rewards = self.eval_env.get_rewards()
                dones = self.eval_env.get_dones()
                infos = self.eval_env.get_infos()

                rewards_t = torch.as_tensor(rewards, device=self.device)
                dones_t = torch.as_tensor(dones, device=self.device, dtype=torch.bool)
                off_road_t = torch.as_tensor(infos.off_road, device=self.device)
                collided_t = torch.as_tensor(infos.collided, device=self.device)
                goal_t = torch.as_tensor(infos.goal_achieved, device=self.device).float()


                active_mask = ~has_finished
                current_rewards += rewards_t * active_mask.float()
                current_collided += collided_t * active_mask.float()
                current_off_road += off_road_t * active_mask.float()


                newly_done = dones_t & (~has_finished)

                for name in self.policies:
                    mask = eval_policy_masks[name]
                    target_agents = newly_done & mask
                    
                    if target_agents.any():
                        eval_metrics[name]["reward"].extend(current_rewards[target_agents].cpu().tolist())
                        eval_metrics[name]["collided"].extend(current_collided[target_agents].cpu().tolist())
                        eval_metrics[name]["off_road"].extend(current_off_road[target_agents].cpu().tolist())
                        eval_metrics[name]["goal_achieved"].extend(goal_t[target_agents].cpu().tolist())
                        
                        total_episodes_collected += target_agents.sum().item()

                has_finished |= newly_done

                # Only reset environments where all controlled agents are done
                env_done_mask = (has_finished | (~self.eval_env.cont_agent_mask.to(self.device))).all(dim=1)
                
                if env_done_mask.any():
                    done_env_idx = env_done_mask.nonzero(as_tuple=True)[0]                
                    self.eval_env.reset(env_idx_list=done_env_idx.tolist())
                    current_rewards[done_env_idx] = 0.0
                    current_collided[done_env_idx] = 0.0
                    current_off_road[done_env_idx] = 0.0
                    has_finished[done_env_idx] = False
                    
                final_obs = self.eval_env.get_obs()
                obs_t = torch.as_tensor(final_obs, device=self.device)
                if obs_t.dim() == 2:
                    obs_t = obs_t.unsqueeze(0)

        for policy in self.policies.values():
            policy.train() 
        return self.process_eval_results(eval_metrics)
    
    def process_eval_results(self, eval_metrics):
        results = {}
        for name, metrics in eval_metrics.items():
            policy_config = self.config['policies'][name]
            if not policy_config['trainable'] or policy_config["num_controlled_agents"] == 0:
                continue
            results[name] = {
                "eval/mean_reward": np.mean(metrics["reward"]) if metrics["reward"] else 0.0,
                "eval/mean_collided": np.mean(metrics["collided"]) if metrics["collided"] else 0.0,
                "eval/mean_off_road": np.mean(metrics["off_road"]) if metrics["off_road"] else 0.0,
                "eval/success_rate": np.mean(metrics["goal_achieved"]) if metrics["goal_achieved"] else 0.0,
            }
            
        print(f"Eval Finished. Reward: {results[list(self.policies.keys())[0]]['eval/mean_reward']:.2f}, Success Rate: {results[list(self.policies.keys())[0]]['eval/success_rate']:.2f}, Collide Rate: {results[list(self.policies.keys())[0]]['eval/mean_collided']:.2f}, Off Road Rate: {results[list(self.policies.keys())[0]]['eval/mean_off_road']:.2f}")
        return results
    


        



            

        
