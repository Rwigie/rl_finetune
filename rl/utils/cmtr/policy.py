import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpudrive.datatypes.observation import LocalEgoState

class CMTRPolicy(nn.Module):
    """Policy wrapper around CMTR that matches the PPO policy interface."""

    def __init__(
        self,
        model,
        device="cuda",
        trainable=True,
        name="cmtr_policy",
        critic_hidden=128,
        pred_traj_len=1,
    ):
        super().__init__()
        self.model = model
        self.device = device
        self.trainable = trainable
        self.model_name = name
        self.is_discrete = True
        self.deterministic = True
        self.pred_traj_len = 1
        self.debug_pred_scores = os.getenv("CMTR_DEBUG_SCORES", "0").lower() in ("1", "true", "yes", "on")
        self.debug_pred_scores_full = os.getenv("CMTR_DEBUG_SCORES_FULL", "0").lower() in ("1", "true", "yes", "on")
        self.debug_pred_scores_rows = int(os.getenv("CMTR_DEBUG_SCORES_ROWS", "8"))
        self.critic = nn.Sequential(
            nn.Linear(256, critic_hidden),
            nn.ReLU(),
            nn.Linear(critic_hidden, 1),
        ).to(device)

    def _build_value_features(self, model_output: dict, probs: torch.Tensor | None = None):
        """
        Build state-only features for value estimation V(s), independent of sampled actions.
        Preferred source is center_objects_feature from the encoder output.
        """
        center_feat = model_output.get("center_objects_feature", None)
        if torch.is_tensor(center_feat) and center_feat.numel() > 0:
            if center_feat.dim() == 1:
                center_feat = center_feat.unsqueeze(0)
            elif center_feat.dim() > 2:
                center_feat = center_feat.reshape(center_feat.shape[0], -1)
            return center_feat

        # Fallback: expected trajectory feature under current mode distribution.
        pred_trajs = model_output.get("pred_trajs", None)
        if not torch.is_tensor(pred_trajs):
            raise ValueError("CMTRPolicy: cannot build value features; missing center_objects_feature and pred_trajs.")

        k, m = pred_trajs.shape[:2]
        fut = min(int(self.pred_traj_len), int(pred_trajs.shape[2]))
        traj_feat_all = pred_trajs[:, :, :fut].reshape(k, m, -1)
        if probs is None:
            probs = torch.full(
                (k, m),
                fill_value=1.0 / float(m),
                device=traj_feat_all.device,
                dtype=traj_feat_all.dtype,
            )
        else:
            probs = probs.to(device=traj_feat_all.device, dtype=traj_feat_all.dtype)
        return (probs.unsqueeze(-1) * traj_feat_all).sum(dim=1)

    def _critic_value(self, model_output: dict, probs: torch.Tensor | None = None):
        value_feat = self._build_value_features(model_output, probs=probs).to(self.device)
        return self.critic(value_feat).squeeze(-1)

    def _debug_scores(self, scores: torch.Tensor, probs: torch.Tensor, selected_idxs: torch.Tensor = None):
        if not self.debug_pred_scores:
            return
        with torch.no_grad():
            s = scores.detach().cpu()
            p = probs.detach().cpu()
            print(f"[DEBUG] pred_scores shape={tuple(s.shape)}")
            if self.debug_pred_scores_full:
                print(f"[DEBUG] pred_scores(full): {s}")
            else:
                n = min(int(self.debug_pred_scores_rows), s.shape[0])
                print(f"[DEBUG] pred_scores(head {n}): {s[:n]}")
            if selected_idxs is not None:
                print(f"[DEBUG] selected_idxs: {selected_idxs}")
            print(f"[DEBUG] probs row-sum head: {p.sum(dim=1)[:min(8, p.shape[0])]}")

    def _build_id_maps(self, env, device):
        le = LocalEgoState.from_tensor(
            self_obs_tensor=env.sim.self_observation_tensor(),
            backend=env.backend,
            device=device,
        )
        sim_ids_mat = le.id.to(torch.long)  # (B, A)
        id2loc = []
        for w in range(sim_ids_mat.shape[0]):
            ids_w = sim_ids_mat[w].tolist()
            id2loc.append({int(sid): idx for idx, sid in enumerate(ids_w)})
        return sim_ids_mat, id2loc

    def _expand_world_idx(self, batch_dict, device):
        counts = batch_dict.get("batch_sample_count", None)
        world_idx = batch_dict["input_dict"]["world_idx"]
        if not torch.is_tensor(world_idx):
            world_idx = torch.as_tensor(world_idx, device=device)
        else:
            world_idx = world_idx.to(device)

        if counts is None:
            # fallback: assume world_idx already per-center
            return world_idx

        # expand per-world -> per-center
        expanded = torch.repeat_interleave(world_idx, torch.as_tensor(counts, device=device))
        return expanded

    def _scatter_center_to_env(self, values_center, batch_dict, env, B, A, device):
        out = torch.zeros(B, A, device=device, dtype=values_center.dtype)
        world_idx = self._expand_world_idx(batch_dict, device)

        center_ids = batch_dict["input_dict"]["center_objects_id"]
        if not torch.is_tensor(center_ids):
            center_ids = torch.as_tensor(center_ids, device=device)
        else:
            center_ids = center_ids.to(device)

        _, id2loc = self._build_id_maps(env, device)
        for k in range(values_center.shape[0]):
            w = int(world_idx[k].item())
            sid = int(center_ids[k].item())
            j = id2loc[w].get(sid, None)
            if j is not None:
                out[w, j] = values_center[k]
        return out

    def _gather_env_to_center(self, values_env, batch_dict, env, device):
        world_idx = self._expand_world_idx(batch_dict, device)

        center_ids = batch_dict["input_dict"]["center_objects_id"]
        if not torch.is_tensor(center_ids):
            center_ids = torch.as_tensor(center_ids, device=device)
        else:
            center_ids = center_ids.to(device)

        _, id2loc = self._build_id_maps(env, device)
        out = torch.zeros(world_idx.shape[0], device=device, dtype=values_env.dtype)
        for k in range(world_idx.shape[0]):
            w = int(world_idx[k].item())
            sid = int(center_ids[k].item())
            j = id2loc[w].get(sid, None)
            if j is not None:
                out[k] = values_env[w, j]
        return out

    def _ensure_placeholder_gt(self, obs_cmtr, device):
        """
        CMTR decoder expects GT fields even in inference. For RL-only training,
        provide zero placeholders if missing or empty.
        """
        idict = obs_cmtr.get("input_dict", {})
        if not idict:
            return

        if "center_objects_id" in idict:
            if torch.is_tensor(idict["center_objects_id"]):
                K = idict["center_objects_id"].numel()
            else:
                K = len(idict["center_objects_id"])
        else:
            return

        # Infer num_objects from obj_trajs if present
        num_objects = None
        if "obj_trajs" in idict and torch.is_tensor(idict["obj_trajs"]):
            num_objects = idict["obj_trajs"].shape[1]
        T = int(self.pred_traj_len)

        def _needs_fix(key):
            if key not in idict:
                return True
            v = idict[key]
            if torch.is_tensor(v) and v.numel() == 0:
                return True
            if isinstance(v, (list, tuple)) and len(v) == 0:
                return True
            return False

        if _needs_fix("center_gt_trajs"):
            idict["center_gt_trajs"] = torch.zeros((K, T, 4), device=device)
        if _needs_fix("center_gt_trajs_mask"):
            idict["center_gt_trajs_mask"] = torch.zeros((K, T), device=device, dtype=torch.bool)
        if _needs_fix("center_gt_final_valid_idx"):
            idict["center_gt_final_valid_idx"] = torch.zeros((K,), device=device, dtype=torch.long)

        # Also ensure future GT tensors exist (decoder may touch these even in RL-only)
        if num_objects is not None:
            if _needs_fix("obj_trajs_future_state"):
                idict["obj_trajs_future_state"] = torch.zeros((K, num_objects, T, 4), device=device)
            if _needs_fix("obj_trajs_future_mask"):
                idict["obj_trajs_future_mask"] = torch.zeros((K, num_objects, T), device=device, dtype=torch.bool)

    def _get_center_index_info(self, batch_dict, env, controlled_agents_mask, device):
        """Map each center object to (world_idx, agent_idx_in_world, is_controlled)."""
        world_idx = self._expand_world_idx(batch_dict, device)
        center_ids = batch_dict["input_dict"]["center_objects_id"]
        if not torch.is_tensor(center_ids):
            center_ids = torch.as_tensor(center_ids, device=device)
        else:
            center_ids = center_ids.to(device)

        _, id2loc = self._build_id_maps(env, device)
        k = world_idx.shape[0]
        agent_idx = torch.full((k,), -1, dtype=torch.long, device=device)
        controlled = torch.zeros((k,), dtype=torch.bool, device=device)

        for i in range(k):
            w = int(world_idx[i].item())
            sid = int(center_ids[i].item())
            j = id2loc[w].get(sid, None)
            if j is None:
                continue
            agent_idx[i] = j
            if controlled_agents_mask is not None:
                controlled[i] = bool(controlled_agents_mask[w, j].item())

        return world_idx, agent_idx, controlled

    def forward(
        self,
        obs_cmtr: dict,
        controlled_agents_mask: torch.Tensor,
        deterministic: bool = False,
        env=None,
        return_aux: bool = False,
    ):
        """
        Args:
            obs_cmtr: dict, CMTR input dict
            controlled_agents_mask: bool tensor of shape (B, A), indicating which agents are controlled
            deterministic: bool, whether to select actions deterministically
        Returns:
            actions: tensor of shape (B, A), discrete action indices
            actions_env: tensor of shape (B, A, traj_len, 3), continuous actions for the env
            log_probs: tensor of shape (B, A), log probabilities of selected actions
            values: tensor of shape (B, A), state values from the critic
            entropy: tensor of shape (B, A), action distribution entropy
        """
        if obs_cmtr is None:
            raise ValueError("CMTRPolicy.forward requires obs_cmtr.")
        if env is None:
            raise ValueError("CMTRPolicy.forward requires env for action mapping.")
        self.deterministic = deterministic

        #self._ensure_placeholder_gt(obs_cmtr, device=self.device)
        was_training = self.model.training
        self.model.eval()
        output = self.model(obs_cmtr, compute_loss=False)
        if was_training:
            self.model.train()
        # output = self.model(obs_cmtr, compute_loss=False)
        pred_trajs = output["pred_trajs"]
        scores = output["pred_scores"]
        selected_idxs = output.get("selected_idxs", None)
        # CMTR decoder returns probabilities; fallback to softmax only if input is not normalized.
        row_sum = scores.sum(dim=1, keepdim=True)
        is_prob_like = (
            torch.all(scores >= -1e-6)
            and torch.all(scores <= 1.0 + 1e-6)
            and torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-3, rtol=1e-3)
        )
        probs = scores if is_prob_like else F.softmax(scores, dim=1)
        #self._debug_scores(scores, probs, selected_idxs)
    
        if deterministic:
            mode_idx = probs.argmax(dim=1)
        else:
            mode_idx = torch.distributions.Categorical(probs=probs).sample()

        log_probs_center = torch.log(torch.gather(probs, 1, mode_idx[:, None]) + 1e-8).squeeze(1)
        entropy_center = torch.distributions.Categorical(probs=probs).entropy()
        selected_traj = pred_trajs[
            torch.arange(pred_trajs.shape[0], device=pred_trajs.device), mode_idx
        ]
        fut = int(self.pred_traj_len)
        traj = torch.cat(
            [torch.zeros_like(selected_traj[:, :1, :2]), selected_traj[:, :fut, :2]],
            dim=1,
        )
        act_xy = traj[:, 1:] - traj[:, :-1]  # (K, T, 2)
        vel_xy = selected_traj[:, :fut, 5:7]
        dyaw = torch.atan2(vel_xy[..., 1], vel_xy[..., 0])
        dyaw = torch.cat([torch.zeros_like(dyaw[:, :1]), dyaw], dim=1)
        act_dyaw = dyaw[:, 1:] - dyaw[:, :-1]  # (K, T)
        actions_center_traj = torch.cat([act_xy, act_dyaw.unsqueeze(-1)], dim=-1)  # (K, T, 3)

        B, A = controlled_agents_mask.shape
        actions_env = torch.zeros(B, A, fut, 3, device=probs.device, dtype=actions_center_traj.dtype)
        world_idx = self._expand_world_idx(output, probs.device)
        center_ids = output["input_dict"]["center_objects_id"]
        if not torch.is_tensor(center_ids):
            center_ids = torch.as_tensor(center_ids, device=probs.device)
        else:
            center_ids = center_ids.to(probs.device)
        _, id2loc = self._build_id_maps(env, probs.device)
        for k in range(actions_center_traj.shape[0]):
            w = int(world_idx[k].item())
            sid = int(center_ids[k].item())
            j = id2loc[w].get(sid, None)
            if j is not None:
                actions_env[w, j] = actions_center_traj[k]

        values_center = self._critic_value(output, probs=probs)
        k_idx = torch.arange(mode_idx.shape[0], device=mode_idx.device)
        mode_raw_idx = selected_idxs[k_idx, mode_idx]  # (K,)
        actions = self._scatter_center_to_env(mode_raw_idx, output, env, B, A, probs.device).long()
        log_probs = self._scatter_center_to_env(log_probs_center, output, env, B, A, probs.device)
        values = self._scatter_center_to_env(values_center, output, env, B, A, probs.device)
        entropy = self._scatter_center_to_env(entropy_center, output, env, B, A, probs.device)

        if not return_aux:
            return actions, actions_env, log_probs, values, entropy

        center_world_idx, center_agent_idx, center_controlled = self._get_center_index_info(
            batch_dict=output,
            env=env,
            controlled_agents_mask=controlled_agents_mask,
            device=probs.device,
        )
        aux = {
            "center_mode_idx": mode_idx.detach(),
            "center_mode_raw_idx": mode_raw_idx.detach(),
            "center_log_probs": log_probs_center.detach(),
            "center_values": values_center.detach(),
            "center_entropy": entropy_center.detach(),
            "center_world_idx": center_world_idx.detach(),
            "center_agent_idx": center_agent_idx.detach(),
            "center_controlled_mask": center_controlled.detach(),
            "center_selected_idxs": selected_idxs.detach() if selected_idxs is not None else None,
        }
        return actions, actions_env, log_probs, values, entropy, aux

    def act(self, obs_cmtr: dict, controlled_agents_mask: torch.Tensor, env=None):
        actions, actions_env, log_probs, values, entropy = self.forward(
            obs_cmtr, controlled_agents_mask, deterministic=self.deterministic, env=env
        )
        return actions, actions_env,log_probs, values, entropy
    

    def evaluate_actions(
        self,
        obs_cmtr: dict,
        actions,
        controlled_agents_mask: torch.Tensor,
        env=None,
        actions_are_raw: bool = False,
        return_valid_mask: bool = False,
    ):
        """
        Evaluate given actions.
        Args:
            obs_cmtr: dict, CMTR input dict
            actions: tensor of shape (B, A), discrete action indices (mode here)
            controlled_agents_mask: bool tensor of shape (B, A), indicating which agents are controlled
        Returns:
            log_probs: tensor of shape (B, A), log probabilities of given actions
            values: tensor of shape (B, A), state values from the critic
            entropy: tensor of shape (B, A), action distribution entropy
        """
        if obs_cmtr is None:
            raise ValueError("CMTRPolicy.evaluate_actions requires obs_cmtr.")
        self._ensure_placeholder_gt(obs_cmtr, device=self.device)
        # Keep gradients but force inference branch in MotionTransformer.forward.
        was_training = self.model.training
        self.model.eval()
        output = self.model(obs_cmtr, compute_loss=False)
        if was_training:
            self.model.train()
        scores = output["pred_scores"]
        row_sum = scores.sum(dim=1, keepdim=True)
        is_prob_like = (
            torch.all(scores >= -1e-6)
            and torch.all(scores <= 1.0 + 1e-6)
            and torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-3, rtol=1e-3)
        )
        probs = scores if is_prob_like else F.softmax(scores, dim=1)
        actions = actions.to(probs.device).long()

        # Update path: actions are center-mode indices of shape (K,)
        if actions.dim() == 1:
            pred_trajs = output["pred_trajs"]
            entropy = torch.distributions.Categorical(probs=probs).entropy()
            k = actions.shape[0]
            values_center_all = self._critic_value(output, probs=probs)

            # Raw action ids refer to global mode ids before top-k/NMS.
            if actions_are_raw:
                selected_idxs = output.get("selected_idxs", None)
                if selected_idxs is None:
                    raise ValueError("CMTRPolicy.evaluate_actions(actions_are_raw=True) requires selected_idxs in model output.")
                selected_idxs = selected_idxs.to(probs.device).long()
                actions_raw = actions
                match = (selected_idxs == actions_raw[:, None])
                valid = match.any(dim=1)

                actions_center = torch.zeros_like(actions_raw)
                if valid.any():
                    actions_center[valid] = match[valid].float().argmax(dim=1).long()

                log_probs = torch.full((k,), -18.420680743952367, dtype=probs.dtype, device=probs.device)
                values = torch.zeros((k,), dtype=pred_trajs.dtype, device=pred_trajs.device)
                if valid.any():
                    idx_valid = torch.arange(k, device=probs.device)[valid]
                    log_probs[valid] = torch.log(
                        torch.gather(probs[valid], 1, actions_center[valid, None]) + 1e-8
                    ).squeeze(1)
                    values[valid] = values_center_all[idx_valid]

                if return_valid_mask:
                    return log_probs, values, entropy, valid
                return log_probs, values, entropy

            actions_center = actions
            log_probs = torch.log(torch.gather(probs, 1, actions_center[:, None]) + 1e-8).squeeze(1)
            values = values_center_all
            if return_valid_mask:
                valid = torch.ones((k,), dtype=torch.bool, device=probs.device)
                return log_probs, values, entropy, valid
            return log_probs, values, entropy

        # Fallback path: actions are env-shaped and need gather/scatter mapping.
        if env is None:
            raise ValueError("CMTRPolicy.evaluate_actions with env-shaped actions requires env.")
        if controlled_agents_mask is None:
            raise ValueError("CMTRPolicy.evaluate_actions with env-shaped actions requires controlled_agents_mask.")

        actions_center = self._gather_env_to_center(actions, output, env, probs.device).long()
        log_probs = torch.log(torch.gather(probs, 1, actions_center[:, None]) + 1e-8).squeeze(1)
        entropy = torch.distributions.Categorical(probs=probs).entropy()
        values = self._critic_value(output, probs=probs)
        B, A = controlled_agents_mask.shape
        log_probs = self._scatter_center_to_env(log_probs, output, env, B, A, probs.device)
        values = self._scatter_center_to_env(values, output, env, B, A, probs.device)
        entropy = self._scatter_center_to_env(entropy, output, env, B, A, probs.device)
        return log_probs, values, entropy
    
    def get_metadata(self):
        return {
            "name": self.model_name,
            "is_discrete": True,
            "trainable": self.trainable,
            "type": "policy",
        }
