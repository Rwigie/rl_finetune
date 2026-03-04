import importlib.util
import numpy as np
from pathlib import Path
import sys
import torch

from gpudrive.datatypes.observation import GlobalEgoState, LocalEgoState
from gpudrive.datatypes.roadgraph import LocalRoadGraphPoints

def _load_create_infos_from_rl_eval():
    """Load create_infos from rl/eval/producer/data_utils.py by absolute path."""
    rl_root = Path(__file__).resolve().parents[2]
    data_utils_path = rl_root / "eval" / "producer" / "data_utils.py"
    module_name = "rl_eval_producer_data_utils"

    mod = sys.modules.get(module_name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(module_name, data_utils_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load module spec from {data_utils_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)

    if not hasattr(mod, "create_infos"):
        raise ImportError(f"create_infos not found in {data_utils_path}")
    return mod.create_infos


create_infos = _load_create_infos_from_rl_eval()


class NewCMTRCollector:
    """Collector aligned with eval/producer data flow: collect -> create_infos."""

    def __init__(self, device="cuda", prior_frame=41, max_history=None):
        self.device = device
        self.prior_frame = int(prior_frame)
        self.max_history = int(max_history) if max_history is not None else self.prior_frame * 2

        self.trajectories = None
        self.local_polylines = None

    def reset(self, env):
        self.trajectories = [[] for _ in range(env.num_worlds)]
        self.local_polylines = None

    def _ensure_state(self, env):
        if self.trajectories is None or len(self.trajectories) != env.num_worlds:
            self.reset(env)

    @staticmethod
    def _patch_waymo_dataset_once(waymo_dataset):
        """
        make create_scene_level_data return world_idx as ndarray,
        so collate_batch can torch.from_numpy it.
        """
        if getattr(waymo_dataset, "_patched_world_idx", False):
            return

        orig = waymo_dataset.__class__.create_scene_level_data
        def patched(self, index, info=None):
            ret = orig(self, index, info)
            if "world_idx" in ret and not isinstance(ret["world_idx"], np.ndarray):
                ret["world_idx"] = np.array([ret["world_idx"]], dtype=np.int64)
            return ret

        waymo_dataset.create_scene_level_data = patched.__get__(waymo_dataset, waymo_dataset.__class__)
        waymo_dataset._patched_world_idx = True

    @torch.no_grad()
    def collect_once(self, env, world_ids=None):
        self._ensure_state(env)
        target_worlds = None if world_ids is None else {int(w) for w in world_ids}

        global_ego = GlobalEgoState.from_tensor(
            abs_self_obs_tensor=env.sim.absolute_self_observation_tensor(),
            backend=env.backend,
            device=self.device,
        )
        local_ego = LocalEgoState.from_tensor(
            self_obs_tensor=env.sim.self_observation_tensor(),
            backend=env.backend,
            device=self.device,
        )
        roadgraph = LocalRoadGraphPoints.from_tensor(
            local_roadgraph_tensor=env.sim.agent_roadmap_tensor(),
            backend=env.backend,
            device=env.device,
        )
        type_ = env.sim.info_tensor().to_torch()[..., -1]

        vel_x = local_ego.speed * torch.cos(global_ego.rotation_angle)
        vel_y = local_ego.speed * torch.sin(global_ego.rotation_angle)

        roadgraph.one_hot_encode_road_point_types()
        
        for wi in range(env.num_worlds):
            if target_worlds is not None and wi not in target_worlds:
                continue
            t = type_[wi]
            # Keep valid-flag logic identical to eval/producer/simulation.py
            is_valid = ((t != 0).bool() & (abs(global_ego.pos_x[wi]) < 1_000))

            traj = torch.concat(
                [
                    global_ego.pos_x[wi].to(self.device).unsqueeze(-1),
                    global_ego.pos_y[wi].to(self.device).unsqueeze(-1),
                    torch.zeros_like(global_ego.pos_y[wi].to(self.device).unsqueeze(-1)),
                    global_ego.vehicle_length[wi].to(self.device).unsqueeze(-1),
                    global_ego.vehicle_width[wi].to(self.device).unsqueeze(-1),
                    global_ego.vehicle_height[wi].to(self.device).unsqueeze(-1),
                    global_ego.rotation_angle[wi].to(self.device).unsqueeze(-1),
                    vel_x[wi].to(self.device).unsqueeze(-1),
                    vel_y[wi].to(self.device).unsqueeze(-1),
                    #((type_[wi] != 0).bool() & (abs(global_ego.pos_x[wi]) < 1_000)).int().unsqueeze(-1),
                    is_valid.int().to(self.device).unsqueeze(-1),
                    local_ego.id[wi].int().to(self.device).unsqueeze(-1),
                    type_.to(self.device)[wi].unsqueeze(-1),
                ],
                dim=-1,
            )
            self.trajectories[wi].append(traj.unsqueeze(1))

            if len(self.trajectories[wi]) > self.max_history:
                self.trajectories[wi] = self.trajectories[wi][-self.max_history :]

        self.local_polylines = torch.concat(
            [
                roadgraph.x.unsqueeze(-1),
                roadgraph.y.unsqueeze(-1),
                torch.zeros_like(roadgraph.x.unsqueeze(-1)),
                roadgraph.segment_length.unsqueeze(-1),
                roadgraph.segment_width.unsqueeze(-1),
                roadgraph.orientation.unsqueeze(-1),
                roadgraph.type,
            ],
            dim=-1,
        ).unsqueeze(-2)

        return self.local_polylines

    @torch.no_grad()
    def warmup_worlds(self, env, world_ids, steps=None):
        """
        Rebuild history only for selected worlds without stepping the simulator.
        This avoids disturbing non-reset worlds during PPO rollout.
        """
        self._ensure_state(env)
        target = [int(w) for w in world_ids]
        if len(target) == 0:
            return

        need = self.prior_frame if steps is None else int(steps)
        need = max(1, need)

        # Snapshot current frame for target worlds once.
        self.collect_once(env, world_ids=target)

        # Pad with repeated current frame until enough history.
        for wi in target:
            tlist = self.trajectories[wi]
            if len(tlist) == 0:
                continue
            last = tlist[-1]
            while len(tlist) < need:
                tlist.append(last.clone())
            if len(tlist) > self.max_history:
                self.trajectories[wi] = tlist[-self.max_history:]

    @torch.no_grad()
    def warmup(self, env, steps=None):
        """Fill history with expert actions before closed-loop control."""
        self._ensure_state(env)

        num_steps = self.prior_frame if steps is None else int(steps)
        expert_actions, _, _, _ = env.get_expert_actions()

        for t in range(num_steps):
            self.collect_once(env)
            env.step_dynamics(expert_actions[:, :, t, :])

    @torch.no_grad()
    def build_batch_dict(
        self,
        env,
        waymo_dataset,
        future_frame=1,
        include_goals=False,
        local_goals=None,
        prior_frame=None,
    ):
        self._ensure_state(env)
        self._patch_waymo_dataset_once(waymo_dataset)

        if self.local_polylines is None:
            self.collect_once(env)

        pf = self.prior_frame if prior_frame is None else int(prior_frame)

        # Match eval flow: require caller to warmup before building CMTR batch.
        for wi in range(len(self.trajectories)):
            tlist = self.trajectories[wi]
            if len(tlist) == 0:
                continue
            if len(tlist) < pf:
                raise RuntimeError(
                    f"Insufficient history for world {wi}: have {len(tlist)} < prior_frame {pf}. "
                    "Call warmup(env, steps=prior_frame) before build_batch_dict."
                )

        batch_dict = create_infos(
            trajectories=self.trajectories,
            local_polylines=self.local_polylines,
            local_goals=local_goals,
            env=env,
            waymo_dataset=waymo_dataset,
            prior_frame=pf,
            future_frame=int(future_frame),
            include_goals=include_goals,
        )

        # model forward requires bool masks
        idict = batch_dict["input_dict"]
        idict["obj_trajs_mask"] = idict["obj_trajs_mask"].bool()
        idict["map_polylines_mask"] = idict["map_polylines_mask"].bool()

        return batch_dict

    def reset_worlds(self, world_ids):
        if self.trajectories is None:
            return
        for wi in world_ids:
            self.trajectories[int(wi)] = []

    @torch.no_grad()
    def debug_invalid_agents(self, env, max_rows=10):
        """
        Print why agents are invalid at the current frame.
        Invalid rule matches collect_once:
          valid = (type != 0) and (abs(pos_x) < 1000)
        """
        global_ego = GlobalEgoState.from_tensor(
            abs_self_obs_tensor=env.sim.absolute_self_observation_tensor(),
            backend=env.backend,
            device=self.device,
        )
        local_ego = LocalEgoState.from_tensor(
            self_obs_tensor=env.sim.self_observation_tensor(),
            backend=env.backend,
            device=self.device,
        )
        type_ = env.sim.info_tensor().to_torch()[..., -1].to(self.device)

        for wi in range(env.num_worlds):
            pos_x = global_ego.pos_x[wi].to(self.device)
            ids = local_ego.id[wi].to(torch.long).to(self.device)
            t = type_[wi]

            reason_type_zero = (t == 0)
            reason_pos_oob = pos_x.abs() >= 1000
            invalid = reason_type_zero | reason_pos_oob

            n_invalid = int(invalid.sum().item())
            if n_invalid == 0:
                continue

            print(f"[world {wi}] invalid_agents={n_invalid}")
            idxs = torch.where(invalid)[0][:max_rows]
            for idx in idxs.tolist():
                sid = int(ids[idx].item())
                px = float(pos_x[idx].item())
                tt = int(t[idx].item())
                reasons = []
                if bool(reason_type_zero[idx].item()):
                    reasons.append("type==0")
                if bool(reason_pos_oob[idx].item()):
                    reasons.append("|pos_x|>=1000")
                reason_str = ",".join(reasons) if reasons else "unknown"
                print(f"  slot={idx} sim_id={sid} type={tt} pos_x={px:.3f} reason={reason_str}")
