import torch

from gpudrive.datatypes.observation import GlobalEgoState, LocalEgoState
from gpudrive.datatypes.roadgraph import LocalRoadGraphPoints

from utils.cmtr.new_cmtr_collector import NewCMTRCollector, create_infos


def _eval_collect_once(env, trajectories, device):
    """
    Eval-style per-step collection copied from eval/producer/simulation.py.
    Returns local_polylines for the current step.
    """
    global_ego = GlobalEgoState.from_tensor(
        abs_self_obs_tensor=env.sim.absolute_self_observation_tensor(),
        backend=env.backend,
        device=device,
    )
    local_ego = LocalEgoState.from_tensor(
        self_obs_tensor=env.sim.self_observation_tensor(),
        backend=env.backend,
        device=device,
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
        traj = torch.concat(
            [
                global_ego.pos_x[wi].to(device).unsqueeze(-1),
                global_ego.pos_y[wi].to(device).unsqueeze(-1),
                torch.zeros_like(global_ego.pos_y[wi].to(device).unsqueeze(-1)),
                global_ego.vehicle_length[wi].to(device).unsqueeze(-1),
                global_ego.vehicle_width[wi].to(device).unsqueeze(-1),
                global_ego.vehicle_height[wi].to(device).unsqueeze(-1),
                global_ego.rotation_angle[wi].to(device).unsqueeze(-1),
                vel_x[wi].to(device).unsqueeze(-1),
                vel_y[wi].to(device).unsqueeze(-1),
                ((type_[wi] != 0).bool() & (abs(global_ego.pos_x[wi]) < 1_000)).int().unsqueeze(-1),
                local_ego.id[wi].int().to(device).unsqueeze(-1),
                type_.to(device)[wi].unsqueeze(-1),
            ],
            dim=-1,
        )
        trajectories[wi].append(traj.unsqueeze(1))

    local_polylines = torch.concat(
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
    return local_polylines


def _to_bool_masks(batch_dict):
    idict = batch_dict["input_dict"]
    idict["obj_trajs_mask"] = idict["obj_trajs_mask"].bool()
    idict["map_polylines_mask"] = idict["map_polylines_mask"].bool()


def _compare_tensor(a: torch.Tensor, b: torch.Tensor, atol: float = 1e-6):
    if a.shape != b.shape:
        return False, f"shape {tuple(a.shape)} != {tuple(b.shape)}"
    if a.dtype in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
        ok = torch.allclose(a, b, atol=atol, rtol=0.0)
        if ok:
            return True, ""
        max_diff = (a - b).abs().max().item()
        return False, f"max_abs_diff={max_diff:.6g}"
    ok = torch.equal(a, b)
    if ok:
        return True, ""
    return False, "values differ"


def compare_batch_dict_inputs(batch_a, batch_b, atol: float = 1e-6):
    """
    Compare key input tensors in batch_dict["input_dict"].
    Returns a list of mismatch messages.
    """
    mismatches = []
    ia = batch_a["input_dict"]
    ib = batch_b["input_dict"]

    keys = [
        "obj_trajs",
        "obj_trajs_mask",
        "obj_trajs_pos",
        "obj_trajs_last_pos",
        "map_polylines",
        "map_polylines_mask",
        "map_polylines_center",
        "center_objects_world",
        "track_index_to_predict",
        "center_gt_trajs",
        "center_gt_trajs_mask",
        "center_gt_final_valid_idx",
    ]

    for k in keys:
        if k not in ia or k not in ib:
            mismatches.append(f"{k}: missing key")
            continue
        a = ia[k]
        b = ib[k]
        if not torch.is_tensor(a):
            a = torch.as_tensor(a)
        if not torch.is_tensor(b):
            b = torch.as_tensor(b)
        ok, msg = _compare_tensor(a.cpu(), b.cpu(), atol=atol)
        if not ok:
            mismatches.append(f"{k}: {msg}")
    return mismatches


@torch.no_grad()
def run_collector_vs_eval_parity_test(
    env,
    waymo_dataset,
    *,
    device="cuda",
    prior_frame=41,
    future_frame=1,
    steps=3,
    atol=1e-6,
):
    """
    End-to-end parity test between:
      1) NewCMTRCollector.build_batch_dict
      2) eval-style trajectories + create_infos

    Returns a dict with per-step mismatch report.
    """
    env.reset()

    collector = NewCMTRCollector(device=device, prior_frame=prior_frame)
    collector.reset(env)

    eval_trajectories = [[] for _ in range(env.num_worlds)]
    eval_local_polylines = None

    expert_actions, _, _, _ = env.get_expert_actions()

    # Warmup both paths using the same expert transitions.
    for t in range(prior_frame):
        collector.collect_once(env)
        eval_local_polylines = _eval_collect_once(env, eval_trajectories, device=device)
        env.step_dynamics(expert_actions[:, :, t, :])

    reports = []
    for step_idx in range(steps):
        # Collect current frame in both paths.
        collector.collect_once(env)
        eval_local_polylines = _eval_collect_once(env, eval_trajectories, device=device)

        batch_collector = collector.build_batch_dict(
            env=env,
            waymo_dataset=waymo_dataset,
            future_frame=future_frame,
            prior_frame=prior_frame,
        )

        try:
            batch_eval = create_infos(
                trajectories=eval_trajectories,
                local_polylines=eval_local_polylines,
                local_goals=None,
                env=env,
                waymo_dataset=waymo_dataset,
                prior_frame=prior_frame,
                future_frame=future_frame,
                include_goals=False,
            )
        except AssertionError as e:
            reports.append(
                {
                    "step": step_idx,
                    "ok": False,
                    "mismatches": [f"create_infos assertion: {e}"],
                }
            )
            break
        _to_bool_masks(batch_eval)

        mismatches = compare_batch_dict_inputs(batch_collector, batch_eval, atol=atol)
        reports.append(
            {
                "step": step_idx,
                "ok": len(mismatches) == 0,
                "mismatches": mismatches,
            }
        )

        # Keep stepping with aligned expert timestep.
        # expert_actions shape is (num_world, num_obj, T, action_dim), the 3rd dim is time index.
        t_idx = int(prior_frame + step_idx)
        t_idx = min(t_idx, expert_actions.shape[2] - 1)
        env.step_dynamics(expert_actions[:, :, t_idx, :])

    return {
        "all_ok": all(r["ok"] for r in reports),
        "reports": reports,
    }
