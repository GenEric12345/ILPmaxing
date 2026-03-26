"""
Coefficient Strengthening Operator.

For a binary ILP constraint: sum_j a_j x_j <= b, x_j in {0,1}, a_j >= 0

If a_j > b, then x_j = 1 alone exceeds the RHS.
Combined with all other variables at their minimum (0), this means
we can strengthen: replace a_j with b.

More generally, the strengthening is:
  new_a_j = min(a_j, b - sum_{k: k != j, a_k < 0} a_k * ub_k)

This gives a tighter coefficient that doesn't cut off any feasible
integer point but restricts the LP polytope.

Reference: Nemhauser & Wolsey, "Integer and Combinatorial Optimization," Ch. 9.

Additionally: if GCD of all coefficients divides into RHS with remainder,
we can floor the RHS (GCD strengthening).
"""

from __future__ import annotations
import math
import numpy as np

from .base import BaseOperator, OperatorAction, OperatorResult
from ..data.ilp_instance import ILPInstance


def _gcd_list(nums: list) -> int:
    g = 0
    for n in nums:
        g = math.gcd(g, int(abs(round(n))))
    return g if g > 0 else 1


class CoeffStrengthOperator(BaseOperator):
    """
    Tighten coefficients in selected constraints for binary ILPs.

    Action:
      con_indices: constraints to strengthen (applies to all if empty)
      var_indices: specific variables to strengthen (all if empty)
    """

    name = "coeff_strengthen"

    @property
    def requires_cons(self) -> int:
        return 1

    def apply(self, ilp: ILPInstance, action: OperatorAction) -> OperatorResult:
        if not action.con_indices:
            return OperatorResult(success=False, ilp=ilp, description="No constraint selected")

        new_ilp = ilp.copy()
        n_changes = 0

        con_subset = [i for i in action.con_indices if 0 <= i < ilp.n_constrs]
        if not con_subset:
            return OperatorResult(success=False, ilp=ilp, description="No valid constraints")

        for i in con_subset:
            a = new_ilp.A_ub[i].copy()
            b = new_ilp.b_ub[i]

            # Only apply to constraints with non-negative coefficients for binary vars
            var_subset = action.var_indices if action.var_indices else list(range(ilp.n_vars))

            for j in var_subset:
                if j >= ilp.n_vars:
                    continue
                if j not in ilp.int_vars:
                    continue
                if abs(ilp.lb[j]) > 1e-9 or abs(ilp.ub[j] - 1) > 1e-9:
                    continue  # Only for binary variables
                if a[j] <= 1e-9:
                    continue

                # Minimum value the other terms can contribute
                other_min = sum(
                    a[k] * ilp.lb[k] if a[k] > 0 else a[k] * ilp.ub[k]
                    for k in range(ilp.n_vars) if k != j
                )
                # Maximum a_j can be while remaining valid
                max_valid_coef = b - other_min

                if max_valid_coef < a[j] - 1e-6:
                    new_val = max(max_valid_coef, 0.0)
                    if abs(new_val - a[j]) > 1e-6:
                        new_ilp.A_ub[i, j] = new_val
                        n_changes += 1

            # GCD strengthening: floor RHS if all non-zero coefficients are integer
            # and GCD > 1
            nz_coefs = new_ilp.A_ub[i][np.abs(new_ilp.A_ub[i]) > 1e-9]
            if len(nz_coefs) > 0:
                are_integer = all(abs(v - round(v)) < 1e-6 for v in nz_coefs)
                if are_integer:
                    g = _gcd_list(nz_coefs.tolist())
                    if g > 1:
                        new_rhs = math.floor(new_ilp.b_ub[i] / g) * g
                        if new_rhs < new_ilp.b_ub[i] - 1e-6:
                            new_ilp.b_ub[i] = new_rhs
                            n_changes += 1

        if n_changes > 0:
            return OperatorResult(
                success=True, ilp=new_ilp,
                description=f"Strengthened {n_changes} coefficients/RHS values",
            )
        return OperatorResult(
            success=False, ilp=ilp,
            description="No coefficients could be strengthened",
        )
