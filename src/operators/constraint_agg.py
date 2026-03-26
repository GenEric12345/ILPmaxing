"""
Constraint Aggregation Operator (Chvátal-Gomory Cut).

Takes an integer non-negative combination of selected constraints and then
applies Chvátal-Gomory (CG) rounding: floor the RHS.

For integer ILPs with integer coefficients:
  Given: a_1^T x <= b_1  and  a_2^T x <= b_2
  Sum:   (a_1 + a_2)^T x <= b_1 + b_2
  CG:    (a_1 + a_2)^T x <= floor((b_1 + b_2) / gcd(coefficients)) * gcd

The CG-rounded constraint is valid (all-integer LHS + integer x => floor ok)
and is strictly tighter than the plain sum when gcd > 1 or the sum RHS is
not an integer multiple of the gcd.

Reference: Chvátal (1973), Gomory (1958).
"""

from __future__ import annotations
import math
import numpy as np

from .base import BaseOperator, OperatorAction, OperatorResult
from ..data.ilp_instance import ILPInstance


def _gcd_array(vals: np.ndarray) -> int:
    g = 0
    for v in vals:
        iv = int(round(abs(v)))
        if iv > 0:
            g = math.gcd(g, iv)
    return max(g, 1)


class ConstraintAggOperator(BaseOperator):
    """
    Add a Chvátal-Gomory cut from a sum of selected constraints.

    Action:
      con_indices: constraints to aggregate (need >= 2)
      var_indices: (unused; included for interface uniformity)
    """

    name = "constraint_agg"

    @property
    def requires_cons(self) -> int:
        return 2

    def apply(self, ilp: ILPInstance, action: OperatorAction) -> OperatorResult:
        con_subset = [i for i in action.con_indices if 0 <= i < ilp.n_constrs]
        if len(con_subset) < 2:
            return OperatorResult(
                success=False, ilp=ilp,
                description=f"Need >= 2 constraints, got {len(con_subset)}",
            )

        # Integer sum of selected rows (multipliers all = 1)
        A_sel = ilp.A_ub[con_subset]   # (k, n_vars)
        b_sel = ilp.b_ub[con_subset]   # (k,)

        new_row = A_sel.sum(axis=0)    # (n_vars,)
        sum_rhs = float(b_sel.sum())

        # CG rounding: valid only when all coefficients are (approximately) integer
        nz = new_row[np.abs(new_row) > 1e-9]
        all_int = len(nz) > 0 and all(abs(v - round(v)) < 1e-6 for v in nz)

        if all_int:
            g = _gcd_array(nz)
            new_rhs = math.floor(sum_rhs / g) * g
        else:
            new_rhs = sum_rhs

        # Only add if the new constraint is genuinely tighter than the RHS sum
        # (i.e., CG rounding actually bit, or the plain sum is non-trivial)
        trivially_satisfied = new_rhs >= new_row[new_row > 0].sum() - 1e-6
        if trivially_satisfied:
            return OperatorResult(
                success=False, ilp=ilp,
                description="CG aggregate is trivially satisfied",
            )

        cg_tightened = all_int and (new_rhs < sum_rhs - 1e-6)

        new_ilp = ilp.copy()
        new_ilp.A_ub = np.vstack([new_ilp.A_ub, new_row[None, :]])
        new_ilp.b_ub = np.append(new_ilp.b_ub, new_rhs)

        tag = f" [CG-rounded {sum_rhs:.2f}->{new_rhs:.2f}]" if cg_tightened else ""
        return OperatorResult(
            success=True, ilp=new_ilp,
            description=(
                f"Added CG cut from {len(con_subset)} constraints "
                f"(RHS={new_rhs:.3f}){tag}"
            ),
        )
