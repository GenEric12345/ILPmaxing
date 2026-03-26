"""
Evaluation metrics.

Primary metrics (fast, LP-only):
  - LP bound improvement:    lp_obj_after - lp_obj_before
  - LP gap reduction:        (gap_before - gap_after) / gap_before  (if opt known)
  - Fractional var reduction: n_frac_before - n_frac_after

Secondary metrics (expensive, requires B&B solver):
  - B&B node count reduction (requires PuLP or similar)
  - Solve time reduction

We focus on LP metrics during training; B&B metrics on held-out evaluation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict

import numpy as np

from ..data.ilp_instance import ILPInstance
from ..data.graph import ilp_to_graph_with_lp
from ..operators.registry import OperatorRegistry
from ..operators.base import OperatorAction
from ..rewards.lp_gap import compute_lp_relaxation, LPResult, compute_lp_gap
from ..models.policy import ReformulationPolicy


@dataclass
class EvalResult:
    """Evaluation result for a single instance."""
    instance_name: str

    # LP metrics (before reformulation)
    lp_obj_orig: Optional[float]
    lp_frac_orig: int
    gap_orig: Optional[float]

    # LP metrics (after reformulation)
    lp_obj_final: Optional[float]
    lp_frac_final: int
    gap_final: Optional[float]

    # Improvement
    lp_improvement: float         # lp_obj_final - lp_obj_orig (positive = better)
    gap_reduction: Optional[float]  # (gap_orig - gap_final) / |gap_orig|
    frac_reduction: int           # n_frac_orig - n_frac_final

    # Operator choices
    op_sequence: List[int] = field(default_factory=list)
    op_descriptions: List[str] = field(default_factory=list)


def evaluate_instance(
    ilp: ILPInstance,
    policy: ReformulationPolicy,
    registry: OperatorRegistry,
    max_steps: int = 3,
    greedy: bool = True,
) -> EvalResult:
    """Evaluate the policy on a single ILP instance."""
    lp_orig = compute_lp_relaxation(ilp)
    gap_orig = compute_lp_gap(ilp, lp_orig)

    current_ilp = ilp.copy()
    op_sequence = []
    descriptions = []

    policy.eval()
    import torch
    with torch.no_grad():
        for _ in range(max_steps):
            graph = ilp_to_graph_with_lp(current_ilp)
            op_idx, var_indices, con_indices, _ = policy.sample_action(graph, greedy=greedy)
            action = OperatorAction(var_indices=var_indices, con_indices=con_indices)
            result = registry[op_idx].apply(current_ilp, action)
            op_sequence.append(op_idx)
            descriptions.append(result.description)
            if result.success:
                current_ilp = result.ilp

    lp_final = compute_lp_relaxation(current_ilp)
    gap_final = compute_lp_gap(current_ilp, lp_final)

    lp_imp = 0.0
    if lp_orig.feasible and lp_final.feasible:
        lp_imp = lp_final.obj - lp_orig.obj

    gap_red = None
    if gap_orig is not None and gap_final is not None and abs(gap_orig) > 1e-9:
        gap_red = (gap_orig - gap_final) / abs(gap_orig)

    return EvalResult(
        instance_name=ilp.name,
        lp_obj_orig=lp_orig.obj if lp_orig.feasible else None,
        lp_frac_orig=lp_orig.n_fractional,
        gap_orig=gap_orig,
        lp_obj_final=lp_final.obj if lp_final.feasible else None,
        lp_frac_final=lp_final.n_fractional,
        gap_final=gap_final,
        lp_improvement=lp_imp,
        gap_reduction=gap_red,
        frac_reduction=lp_orig.n_fractional - lp_final.n_fractional,
        op_sequence=op_sequence,
        op_descriptions=descriptions,
    )


def evaluate_policy(
    instances: List[ILPInstance],
    policy: ReformulationPolicy,
    registry: OperatorRegistry,
    max_steps: int = 3,
    greedy: bool = True,
    verbose: bool = True,
) -> Dict:
    """Evaluate policy over a list of instances and aggregate metrics."""
    results = []
    for i, ilp in enumerate(instances):
        r = evaluate_instance(ilp, policy, registry, max_steps, greedy)
        results.append(r)
        if verbose and i % 20 == 0:
            print(f"  Evaluated {i}/{len(instances)}: {ilp.name}")

    lp_imps = [r.lp_improvement for r in results]
    gap_reds = [r.gap_reduction for r in results if r.gap_reduction is not None]
    frac_reds = [r.frac_reduction for r in results]

    op_freq = {}
    for r in results:
        for op in r.op_sequence:
            op_freq[op] = op_freq.get(op, 0) + 1

    summary = {
        "n_instances": len(results),
        "lp_improvement_mean": float(np.mean(lp_imps)),
        "lp_improvement_std": float(np.std(lp_imps)),
        "lp_improvement_pct_positive": float(np.mean(np.array(lp_imps) > 1e-6)),
        "gap_reduction_mean": float(np.mean(gap_reds)) if gap_reds else None,
        "frac_reduction_mean": float(np.mean(frac_reds)),
        "op_frequency": op_freq,
        "results": results,
    }

    if verbose:
        print(f"\n=== Evaluation Summary ({len(results)} instances) ===")
        print(f"  LP improvement: {summary['lp_improvement_mean']:.4f} +/- {summary['lp_improvement_std']:.4f}")
        print(f"  % instances improved: {summary['lp_improvement_pct_positive']:.1%}")
        if gap_reds:
            print(f"  Gap reduction: {summary['gap_reduction_mean']:.4f}")
        print(f"  Frac. var reduction: {summary['frac_reduction_mean']:.2f}")
        print(f"  Operator frequency: {op_freq}")

    return summary
