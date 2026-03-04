import os
import pickle
import logging
import torch
from gpudrive.networks.late_fusion import NeuralNet
from algorithms.ppo.backbone_policy import BackbonePolicy
from algorithms.ppo.imported_policy import ImportedPolicy
from models.backbone.mlp import mlp
from utils.cmtr.load_cmtr import load_cmtr_model
from utils.cmtr.policy import CMTRPolicy
from mtr.models.model import MotionTransformer

def load_models_ppo(config, obs_dim, action_dim, device="cpu"):
    logger = logging.getLogger("load_models_ppo")

    algo = config.get("training", {}).get("algorithm", "ppo").lower()
    if algo != "ppo":
        raise NotImplementedError(f"Only PPO supported now, got {algo}")

    policies_cfg = config["policies"]
    ppo_cfg = config.get("ppo", {})
    default_lr = ppo_cfg.get("learning_rate", 3e-4)

    policies = {}
    optimizers = {}
    schedulers = {}

    for name, pcfg_raw in policies_cfg.items():
        pcfg = dict(pcfg_raw)
        pcfg.setdefault("name", name)

        library = pcfg.get("library", "ActorCriticPolicy")
        mode = pcfg.get("mode", "pretrained")
        model_type = pcfg.get("type", "policy")
        pretrained_path = pcfg.get("pretrained_path", None)
        trainable = pcfg.get("trainable", True)
        lr = float(pcfg.get("learning_rate", default_lr)) 
        start_lr = float(pcfg.get("start_lr", lr))
        end_lr = float(pcfg.get("end_lr", lr / 10))

        backbone = None

        if library == "CMTR":
            # Option A: load from config.pkl + ckpt (preferred when available)
            model_folder = pcfg.get("model_folder")
            config_pkl = pcfg.get("config_pkl")
            ckpt_path = pcfg.get("ckpt_path") or pretrained_path

            cmtr_model = None
            if model_folder is not None:
                config_pkl = config_pkl or os.path.join(model_folder, "config.pkl")
                ckpt_path = ckpt_path or os.path.join(model_folder, "ckpt", "best_model.pth")

            if config_pkl and ckpt_path and os.path.isfile(config_pkl):
                with open(config_pkl, "rb") as f:
                    cfg = pickle.load(f)
                model_cfg = cfg.MODEL
                cmtr_model = MotionTransformer(config=model_cfg).to(device)
                # load on CPU first to avoid mismatched CUDA device ids
                it, epoch = cmtr_model.load_params_with_optimizer(ckpt_path, to_cpu=True, logger=logger)
                cmtr_model = cmtr_model.to(device)
                cmtr_model.set_epoch(epoch)
                print(f"[DEBUG] Loaded Successfully from {config_pkl} and {ckpt_path}, epoch={epoch}, it={it}")
                # cmtr_model.eval()
            else:
                # Option B: fallback to existing yaml-based loader
                cmtr_cfg_file = pcfg.get("cfg_file")
                overrides = pcfg.get("overrides", {})
                if ckpt_path is None:
                    raise ValueError(f"[{name}] CMTR requires ckpt_path or pretrained_path")
                cmtr_model, _ = load_cmtr_model(
                    device=device,
                    cfg_file=cmtr_cfg_file,
                    ckpt_path=ckpt_path,
                    overrides=overrides,
                )
            policy = CMTRPolicy(
                model=cmtr_model,
                device=device,
                trainable=trainable,
                pred_traj_len=pcfg.get("pred_traj_len", 1),
                critic_hidden = 128,
            )
            policy.to(device)
            policies[name] = policy
            if not trainable:
                for p in policy.parameters():
                    p.requires_grad_(False)
                optimizers[name] = None
            else:
                optimizers[name] = torch.optim.Adam(policy.parameters(), lr=lr)
            continue

        if mode == "pretrained":
            if pretrained_path is None:
                raise ValueError(f"[{name}] mode=pretrained but no pretrained_path")
            if model_type == "policy":         
                if library == "NeuralNet":
                    backbone = NeuralNet.from_pretrained(pretrained_path)  
                elif library == "huggingface":
                    pass
                else:
                    pass

            elif model_type == "backbone":
                if library == "local":
                    if name == 'mlp':
                        backbone = mlp(obs_dim, action_dim)
                    elif name == 'other':
                        pass


        elif mode == "from_scratch":
            if model_type == "policy":
                pass
            if model_type == "backbone":
                if library == "local":
                    if name == 'mlp':
                        # Define mlp backbone from scratch
                        backbone = mlp(obs_dim, action_dim)
                    elif name == 'other':
                        # Handle other backbones if needed
                        pass

        if backbone is None:
            raise ValueError(f"[{name}] Backbone is not defined. Ensure correct library and mode.")

        if model_type == "policy":
            policy_cls = ImportedPolicy
        elif model_type == "backbone":
            policy_cls = BackbonePolicy
        else:
            raise ValueError(f"Unsupported policy type '{model_type}' for {name}")

        policy = policy_cls(
            obs_dim=obs_dim,
            action_dim=action_dim,
            is_discrete=True,
            backbone=backbone,
            policy_config=pcfg,
            freeze_backbone=not trainable,
        )
        policy.to(device)

        should_load_local = (library == "local" and mode == "pretrained")
        if should_load_local:
            checkpoint_path = pcfg.get("checkpoint_path") or pretrained_path
            if not checkpoint_path:
                raise ValueError(f"[{name}] local pretrained policy requires checkpoint_path or pretrained_path.")

            if not os.path.isfile(checkpoint_path):
                raise FileNotFoundError(f"[{name}] checkpoint_path not found: {checkpoint_path}")

            _load_checkpoint(policy, checkpoint_path, model_type=model_type, device=device)

        if not trainable:
            for p in policy.parameters():
                p.requires_grad_(False)
            optimizers[name] = None
        else:
            optimizers[name] = torch.optim.Adam(policy.parameters(), lr=lr)
            # scheduler = torch.optim.lr_scheduler.LinearLR(
            #     optimizers[name],
            #     start_factor=start_lr,
            #     end_factor=end_lr,
            #     total_iters=ppo_cfg.get("num_iterations", 1000),
            # )
            # schedulers[name] = scheduler

        policies[name] = policy

    return policies, optimizers, schedulers


def _load_checkpoint(policy, checkpoint_path, model_type: str, device):
    state = torch.load(checkpoint_path, map_location=device)
    if model_type == "policy":
        weights = state.get("model_state_dict", state)
        policy.load_state_dict(weights, strict=False)
    elif model_type == "backbone":
        backbone_state = state.get("backbone_state_dict")
        actor_state = state.get("actor_state_dict")
        critic_state = state.get("critic_state_dict")
        if backbone_state is not None:
            policy.backbone.load_state_dict(backbone_state, strict=False)
        if actor_state is not None and policy.actor is not None:
            policy.actor.load_state_dict(actor_state, strict=False)
        if critic_state is not None:
            policy.critic.load_state_dict(critic_state, strict=False)
    else:
        raise ValueError(f"Unknown policy type '{model_type}' for checkpoint loading.")
