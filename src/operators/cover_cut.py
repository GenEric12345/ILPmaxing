"""
Cover Cut Operator.

For a knapsack-type constraint:  sum_{j in S} a_j x_j <= b,  x_j in {0,1}

A subset C is a COVER if:  sum_{j in C} a_j > b

The cover inequality:  sum_{j in C} x_j <= |C| - 1

is a valid cut (at most |C|-1 of the cover variables can be 1).

This strictly tightens the LP relaxation whenever the LP solution
violates the cover inequality.

The operator:
  1. Selects a constraint (con_indices[0])
  2. Selects a subset of its variables (var_indices)
  3. Checks if it forms a cover
  4. If so, adds the cover inequality as a new constraint
"""

from __future__ import annotations
import numpy as np

from .base import BaseOperator, OperatorAction, OperatorResult
from ..data.ilp_instance import ILPInstance


class CoverCutOperator(BaseOperator):
    """
    Add a cover inequality derived from a selected constraint and variable subset.
    """

    name = "cover_cut"

    @property
    def requires_vars(self) -> int:
        return 2

    @property
    def requires_cons(self) -> int:
        return 1

    def apply(self, ilp: ILPInstance, action: OperatorAction) -> OperatorResult:
        if not action.con_indices or not action.var_indices:
            return OperatorResult(success=False, ilp=ilp, description="No indices selected")

        i = action.con_indices[0]
        if i >= ilp.n_constrs:
            return OperatorResult(success=False, ilp=ilp, description="Constraint OOB")

        var_subset = [j for j in action.var_indices if 0 <= j < ilp.n_vars]
        if len(var_subset) < 2:
            return OperatorResult(success=False, ilp=ilp, description="Need >= 2 variables")

        a = ilp.A_ub[i]
        b = ilp.b_ub[i]

        # Only works cleanly for non-negative coefficients (knapsack form)
        coefs = np.array([a[j] for j in var_subset])
        if not (coefs >= -1e-9).all():
            # Try to find a subset with non-negative coefficients
            var_subset = [j for j in var_subset if a[j] > 1e-9]
            coefs = np.array([a[j] for j in var_subset])
            if len(var_subset) < 2:
                return OperatorResult(
                    success=False, ilp=ilp,
                    description="No valid non-negative cover subset found",
                )

        # Check if this subset forms a cover: sum of coefficients > RHS
        cover_sum = coefs.sum()
        if cover_sum <= b + 1e-6:
            # Not a cover. Try to minimally extend to make it a cover.
            # (Heuristic: not always possible with the given subset)
            return OperatorResult(
                success=False, ilp=ilp,
                description=f"Subset sum {cover_sum:.3f} <= RHS {b:.3f}, not a cover",
            )

        # Valid cover: add sum_{j in C} x_j <= |C| - 1
        cover_size = len(var_subset)
        new_row = np.zeros(ilp.n_vars)
        for j in var_subset:
            new_row[j] = 1.0
        new_rhs = float(cover_size - 1)

        # Check if this cut is already implied by existing bounds
        # (trivially: if ub sum <= cover_size - 1, cut is redundant)
        ub_sum = sum(ilp.ub[j] for j in var_subset)
        if ub_sum <= new_rhs + 1e-6:
            return OperatorResult(
                success=False, ilp=ilp,
                description="Cover cut already implied by variable bounds",
            )

        new_ilp = ilp.copy()
        new_ilp.A_ub = np.vstack([new_ilp.A_ub, new_row[None, :]])
        new_ilp.b_ub = np.append(new_ilp.b_ub, new_rhs)

        return OperatorResult(
            success=True, ilp=new_ilp,
            description=(
                f"Added cover cut: sum of {cover_size} vars <= {cover_size - 1} "
                f"(cover sum {cover_sum:.2f} > RHS {b:.2f})"
            ),
        )

    def find_minimal_cover(
        self,
        ilp: ILPInstance,
        con_idx: int,
        lp_x: np.ndarray | None = None,
    ) -> list:
        """
        Greedily find a minimal cover for constraint con_idx.
        If lp_x given, prioritize variables most fractional in LP solution.
        """
        a = ilp.A_ub[con_idx]
        b = ilp.b_ub[con_idx]

        # Candidate variables: those with positive coefficients
        candidates = [(j, a[j]) for j in range(ilp.n_vars) if a[j] > 1e-9]
        if not candidates:
            return []

        # Sort by coefficient descending (largest contributions first)
        if lp_x is not None:
            # Weight by LP value to find violated covers
            candidates.sort(key=lambda x: -x[1] * lp_x[x[0]])
        else:
            candidates.sort(key=lambda x: -x[1])

        # Greedy: add variables until we exceed RHS
        cover = []
        total = 0.0
        for j, a_j in candidates:
            cover.append(j)
            total += a_j
            if total > b + 1e-6:
                break

        return cover if total > b + 1e-6 else []
