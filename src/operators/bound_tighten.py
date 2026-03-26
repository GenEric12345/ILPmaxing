"""
Bound Tightening Operator.

For a selected constraint i and variable j with A[i,j] > 0:

  From: sum_k A[i,k] x_k <= b[i]
  We derive: A[i,j] x_j <= b[i] - sum_{k != j, A[i,k] > 0} A[i,k] * lb[k]
                                  - sum_{k != j, A[i,k] < 0} A[i,k] * ub[k]
  => x_j <= (b[i] - slack_min) / A[i,j]

If this implied upper bound is tighter than the current ub[j], update it.

Similarly for A[i,j] < 0, tighten lb[j].

This is a valid reformulation that tightens the LP relaxation.
"""

from __future__ import annotations
import numpy as np

from .base import BaseOperator, OperatorAction, OperatorResult
from ..data.ilp_instance import ILPInstance


class BoundTighteningOperator(BaseOperator):
    """
    Tighten variable bounds using constraint information.

    Action:
      con_indices[0]: the constraint to use
      var_indices:    variables to attempt tightening (all if empty)
    """

    name = "bound_tighten"

    @property
    def requires_cons(self) -> int:
        return 1

    def apply(self, ilp: ILPInstance, action: OperatorAction) -> OperatorResult:
        if not action.con_indices:
            return OperatorResult(success=False, ilp=ilp, description="No constraint selected")

        i = action.con_indices[0]
        if i >= ilp.n_constrs:
            return OperatorResult(success=False, ilp=ilp, description="Constraint index OOB")

        new_ilp = ilp.copy()
        improved = False
        n_tightened = 0

        # Variables to try: selected or all
        var_subset = action.var_indices if action.var_indices else list(range(ilp.n_vars))

        a = ilp.A_ub[i]   # constraint coefficients
        b = ilp.b_ub[i]   # RHS

        for j in var_subset:
            if j >= ilp.n_vars:
                continue
            a_ij = a[j]
            if abs(a_ij) < 1e-9:
                continue

            # Compute the minimum of the "other" terms
            # other_min = sum_{k != j} A[i,k] * (lb[k] if A[i,k]>0 else ub[k])
            other_min = 0.0
            for k in range(ilp.n_vars):
                if k == j:
                    continue
                a_ik = a[k]
                if a_ik > 0:
                    other_min += a_ik * ilp.lb[k]
                else:
                    other_min += a_ik * ilp.ub[k]

            if a_ij > 0:
                # x_j <= (b - other_min) / a_ij
                new_ub = (b - other_min) / a_ij
                if new_ub < new_ilp.ub[j] - 1e-6:
                    new_ilp.ub[j] = min(new_ub, new_ilp.ub[j])
                    new_ilp.ub[j] = max(new_ilp.ub[j], new_ilp.lb[j])  # keep lb <= ub
                    improved = True
                    n_tightened += 1
            else:
                # a_ij < 0: x_j >= (b - other_min) / a_ij  (inequality flips)
                # other_max = sum_{k != j} A[i,k] * (ub[k] if A[i,k]>0 else lb[k])
                other_max = 0.0
                for k in range(ilp.n_vars):
                    if k == j:
                        continue
                    a_ik = a[k]
                    if a_ik > 0:
                        other_max += a_ik * ilp.ub[k]
                    else:
                        other_max += a_ik * ilp.lb[k]
                new_lb = (b - other_max) / a_ij
                if new_lb > new_ilp.lb[j] + 1e-6:
                    new_ilp.lb[j] = max(new_lb, new_ilp.lb[j])
                    new_ilp.lb[j] = min(new_ilp.lb[j], new_ilp.ub[j])
                    improved = True
                    n_tightened += 1

        if improved:
            return OperatorResult(
                success=True, ilp=new_ilp,
                description=f"Tightened {n_tightened} bounds via constraint {i}",
            )
        return OperatorResult(
            success=False, ilp=ilp,
            description=f"No bounds improved from constraint {i}",
        )
