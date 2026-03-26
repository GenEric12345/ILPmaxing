"""
Baseline methods for comparison.

1. Random baseline: randomly select operator and variables
2. Heuristic baseline: greedy selection based on LP solution
3. No-reformulation: original ILP (trivial baseline)
"""

from __future__ import annotations
import random
from typing import List, Optional

import numpy as np

from ..data.ilp_instance import ILPInstance
from ..operators.registry import OperatorRegistry
from ..operators.base import OperatorAction
from ..rewards.lp_gap import compute_lp_relaxation, compute_reward


def random_baseline(
    ilp: ILPInstance,
    registry: OperatorRegistry,
    max_steps: int = 3,
    n_var_select: int = 5,
    n_con_select: int = 3,
    seed: Optional[int] = None,
) -> dict:
    """Randomly select operators and apply them."""
    rng = random.Random(seed)
    current_ilp = ilp.copy()
    total_reward = 0.0
    op_sequence = []

    for _ in range(max_steps):
        op_idx = rng.randrange(len(registry))
        var_indices = rng.sample(range(ilp.n_vars), min(n_var_select, ilp.n_vars))
        con_indices = rng.sample(range(ilp.n_constrs), min(n_con_select, ilp.n_constrs))
        action = OperatorAction(var_indices=var_indices, con_indices=con_indices)
        result = registry[op_idx].apply(current_ilp, action)
        r = compute_reward(current_ilp, result.ilp, normalize=True)
        total_reward += r
        if result.success:
            current_ilp = result.ilp
        op_sequence.append(op_idx)

    lp_orig = compute_lp_relaxation(ilp)
    lp_final = compute_lp_relaxation(current_ilp)

    return {
        "total_reward": total_reward,
        "lp_improvement": (lp_final.obj - lp_orig.obj) if (lp_orig.feasible and lp_final.feasible) else 0.0,
        "op_sequence": op_sequence,
    }


def heuristic_baseline(
    ilp: ILPInstance,
    registry: OperatorRegistry,
    max_steps: int = 3,
    n_var_select: int = 5,
    n_con_select: int = 3,
) -> dict:
    """
    Greedy heuristic: at each step, try all operators with the LP-guided
    action and pick the one with the best reward.
    """
    current_ilp = ilp.copy()
    total_reward = 0.0
    op_sequence = []

    for _ in range(max_steps):
        lp = compute_lp_relaxation(current_ilp)
        if not lp.feasible:
            break

        # Build LP-guided action: select most-fractional variables
        if lp.x is not None:
            frac = np.array([
                min(lp.x[j], 1 - lp.x[j]) if j in current_ilp.int_vars else 0.0
                for j in range(current_ilp.n_vars)
            ])
            var_indices = list(np.argsort(-frac)[:n_var_select])
        else:
            var_indices = list(range(min(n_var_select, current_ilp.n_vars)))

        # Select densest constraints
        density = (current_ilp.A_ub != 0).mean(axis=1)
        con_indices = list(np.argsort(-density)[:n_con_select])

        # Try all operators
        best_op = 0
        best_reward = -float("inf")
        best_ilp = current_ilp

        for op_idx, op in enumerate(registry.operators):
            action = OperatorAction(var_indices=var_indices, con_indices=con_indices)
            result = op.apply(current_ilp, action)
            r = compute_reward(current_ilp, result.ilp, lp_before=lp, normalize=True)
            if r > best_reward:
                best_reward = r
                best_op = op_idx
                if result.success:
                    best_ilp = result.ilp

        total_reward += best_reward
        op_sequence.append(best_op)
        current_ilp = best_ilp

    lp_orig = compute_lp_relaxation(ilp)
    lp_final = compute_lp_relaxation(current_ilp)

    return {
        "total_reward": total_reward,
        "lp_improvement": (lp_final.obj - lp_orig.obj) if (lp_orig.feasible and lp_final.feasible) else 0.0,
        "op_sequence": op_sequence,
    }


def evaluate_baselines(
    instances: List[ILPInstance],
    registry: OperatorRegistry,
    max_steps: int = 3,
    n_trials: int = 5,
) -> dict:
    """Compare baselines across a list of instances."""
    random_rewards = []
    heuristic_rewards = []

    for ilp in instances:
        # Random: average over multiple trials
        rand_r = np.mean([
            random_baseline(ilp, registry, max_steps, seed=t)["total_reward"]
            for t in range(n_trials)
        ])
        random_rewards.append(rand_r)
        heuristic_rewards.append(
            heuristic_baseline(ilp, registry, max_steps)["total_reward"]
        )

    return {
        "random": {
            "mean_reward": float(np.mean(random_rewards)),
            "std_reward": float(np.std(random_rewards)),
        },
        "heuristic": {
            "mean_reward": float(np.mean(heuristic_rewards)),
            "std_reward": float(np.std(heuristic_rewards)),
        },
    }
