"""
LP relaxation gap computation — the core reward signal.

For a minimization ILP:
  - LP relaxation gives a LOWER BOUND on the optimal integer value.
  - A tighter LP relaxation => higher LP bound => smaller integrality gap.
  - Reward = LP_obj(after) - LP_obj(before)   [positive = tighter = better]

Gap (when optimal is known):
  gap = (ILP_opt - LP_obj) / |ILP_opt|
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linprog, OptimizeResult

from ..data.ilp_instance import ILPInstance


@dataclass
class LPResult:
    feasible: bool
    obj: Optional[float]         # LP objective value (None if infeasible)
    x: Optional[np.ndarray]      # LP solution vector
    n_fractional: int = 0        # number of fractional variables in int_vars


def compute_lp_relaxation(ilp: ILPInstance) -> LPResult:
    """
    Solve the LP relaxation of an ILP instance using scipy.

    LP relaxation: drop integrality constraints, keep all bounds.
    """
    bounds = ilp.bounds_list()

    try:
        res: OptimizeResult = linprog(
            c=ilp.c,
            A_ub=ilp.A_ub if ilp.A_ub.shape[0] > 0 else None,
            b_ub=ilp.b_ub if ilp.A_ub.shape[0] > 0 else None,
            A_eq=ilp.A_eq,
            b_eq=ilp.b_eq,
            bounds=bounds,
            method="highs",
            options={"disp": False},
        )
    except Exception:
        return LPResult(feasible=False, obj=None, x=None)

    if not res.success:
        return LPResult(feasible=False, obj=None, x=None)

    x = res.x
    # Count fractional integer variables
    n_frac = 0
    for j in ilp.int_vars:
        frac_part = abs(x[j] - round(x[j]))
        if frac_part > 1e-4:
            n_frac += 1

    return LPResult(feasible=True, obj=float(res.fun), x=x, n_fractional=n_frac)


def compute_lp_gap(ilp: ILPInstance, lp_result: Optional[LPResult] = None) -> Optional[float]:
    """
    Compute the LP integrality gap when ILP optimal is known.

    gap = (ILP_opt - LP_obj) / |ILP_opt|

    Returns None if ILP optimal unknown or LP is infeasible.
    """
    if ilp.optimal_value is None:
        return None
    if lp_result is None:
        lp_result = compute_lp_relaxation(ilp)
    if not lp_result.feasible:
        return None

    iopt = ilp.optimal_value
    lp_obj = lp_result.obj
    if abs(iopt) < 1e-8:
        return abs(iopt - lp_obj)
    return (iopt - lp_obj) / abs(iopt)


def compute_reward(
    ilp_before: ILPInstance,
    ilp_after: ILPInstance,
    lp_before: Optional[LPResult] = None,
    lp_after: Optional[LPResult] = None,
    normalize: bool = True,
) -> float:
    """
    Compute the reward for applying a reformulation operator.

    Reward = LP_obj(after) - LP_obj(before)
      - Positive reward: LP bound improved (tighter relaxation)
      - Negative reward: LP bound degraded (reformulation hurt)
      - Zero: no change

    If the reformulation makes the LP infeasible: large negative penalty.
    """
    if lp_before is None:
        lp_before = compute_lp_relaxation(ilp_before)
    if lp_after is None:
        lp_after = compute_lp_relaxation(ilp_after)

    if not lp_before.feasible:
        return 0.0  # can't evaluate — treat as no-op

    if not lp_after.feasible:
        return -10.0  # penalty: reformulation broke feasibility

    reward = lp_after.obj - lp_before.obj

    if normalize:
        scale = max(abs(lp_before.obj), 1.0)
        reward = reward / scale

    return float(reward)


def compute_auxiliary_rewards(
    lp_before: LPResult,
    lp_after: LPResult,
) -> dict:
    """
    Compute auxiliary reward signals (for logging / ablation).
    """
    if not lp_before.feasible or not lp_after.feasible:
        return {"bound_improvement": 0.0, "frac_reduction": 0.0}

    bound_imp = lp_after.obj - lp_before.obj
    frac_red = lp_before.n_fractional - lp_after.n_fractional

    return {
        "bound_improvement": bound_imp,
        "frac_reduction": frac_red,
    }
