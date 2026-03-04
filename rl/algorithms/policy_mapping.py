import torch
from typing import Dict, Union, Optional


def policy_mapping_fn(
    controlled_masks: torch.Tensor,
    config: dict,
    device: Optional[Union[torch.device, str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Create per-policy masks over agents based on a global controlled mask and config.

    Args:
        controlled_masks:
            Boolean-like tensor of shape [num_envs, num_agents].
            True means this agent can be controlled by some RL policy.
        config:
            Configuration dict with structure:
            {
                "policies": {
                    "policy_0": {"trainable": True,  "num_controlled_agents": 2},
                    "policy_1": {"trainable": False, "num_controlled_agents": 3},
                    "policy_2": {"trainable": True,  "num_controlled_agents": None},
                    ...
                }
            }

            Semantics of num_controlled_agents:
                > 0   : per-env quota (max number of agents controlled in each env)
                == 0  : policy does not control any agent (mask will be all False)
                None : fallback policy, used to take the remaining controllable agents
        device:
            Target device. If None, uses controlled_masks.device.

    Returns:
        policy_masks: dict mapping
            {
                policy_name: mask  # mask shape [num_envs, num_agents], dtype=bool
            }
            where mask[e, a] == True means (env e, agent a) is controlled by that policy.
    """
    if device is None:
        device = controlled_masks.device

    controlled_masks = controlled_masks.to(device=device, dtype=torch.bool)
    num_envs, num_agents = controlled_masks.shape

    policy_names = list(config["policies"].keys())
    name_to_pid = {name: pid for pid, name in enumerate(policy_names)}

    policy_index = torch.full(
        (num_envs, num_agents),
        fill_value=-1,
        dtype=torch.long,
        device=device,
    )

    # Split policies into:
    explicit_policies = []  
    fallback_policies = []   
    skipped_policies = []    

    for name in policy_names:
        quota = config["policies"][name].get("num_controlled_agents", 'any')
        if quota == 'any':
            fallback_policies.append(name)
        else:
            quota = int(quota)
            if quota <= 0:
                skipped_policies.append(name)
            else:
                explicit_policies.append((name, quota))

    # Assign agents per environment
    for e in range(num_envs):
        mask_e = controlled_masks[e]                    
        agent_ids = mask_e.nonzero(as_tuple=True)[0]    
        N_e = agent_ids.numel()

        if N_e == 0:
            continue

        ptr = 0
        remaining = N_e

        # Assign agents to explicit policies based on their quotas
        for name, quota in explicit_policies:
            if remaining <= 0:
                break

            # Number of agents we can assign to this policy in this env
            assign = min(quota, remaining)
            pid = name_to_pid[name]

            sel_agents = agent_ids[ptr:ptr + assign]
            policy_index[e, sel_agents] = pid

            ptr += assign
            remaining -= assign

        # Evenly distribute remaining agents among fallback policies
        if remaining > 0 and len(fallback_policies) > 0:
            per_policy = (remaining + len(fallback_policies) - 1) // len(fallback_policies)
            for name in fallback_policies:
                if remaining <= 0:
                    break

                assign = min(per_policy, remaining)
                pid = name_to_pid[name]

                sel_agents = agent_ids[ptr:ptr + assign]
                policy_index[e, sel_agents] = pid

                ptr += assign
                remaining -= assign


    policy_masks: Dict[str, torch.Tensor] = {}
    for name, pid in name_to_pid.items():
        policy_masks[name] = (policy_index == pid)  

    return policy_masks