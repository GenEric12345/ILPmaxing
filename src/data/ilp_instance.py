"""
Core ILP data structure.

Represents:  min  c^T x
             s.t. A_ub x <= b_ub
                  A_eq x  = b_eq   (optional)
                  lb <= x <= ub
                  x_j in Z  for j in int_vars  (0/1 if binary)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Set
import numpy as np
import copy


@dataclass
class ILPInstance:
    # Objective (minimization)
    c: np.ndarray                          # shape (n_vars,)

    # Inequality constraints: A_ub x <= b_ub
    A_ub: np.ndarray                       # shape (n_constrs, n_vars)
    b_ub: np.ndarray                       # shape (n_constrs,)

    # Equality constraints (optional)
    A_eq: Optional[np.ndarray] = None     # shape (n_eq, n_vars)
    b_eq: Optional[np.ndarray] = None     # shape (n_eq,)

    # Variable bounds
    lb: Optional[np.ndarray] = None       # shape (n_vars,), default 0
    ub: Optional[np.ndarray] = None       # shape (n_vars,), default 1

    # Integrality: set of variable indices that are integer
    int_vars: Set[int] = field(default_factory=set)

    # Optional metadata
    name: str = ""
    optimal_value: Optional[float] = None  # known optimal (for reward computation)

    def __post_init__(self):
        n = self.c.shape[0]
        if self.lb is None:
            self.lb = np.zeros(n)
        if self.ub is None:
            self.ub = np.ones(n)
        # Ensure arrays are float64
        self.c = self.c.astype(np.float64)
        self.A_ub = self.A_ub.astype(np.float64)
        self.b_ub = self.b_ub.astype(np.float64)
        self.lb = self.lb.astype(np.float64)
        self.ub = self.ub.astype(np.float64)

    @property
    def n_vars(self) -> int:
        return self.c.shape[0]

    @property
    def n_constrs(self) -> int:
        return self.A_ub.shape[0]

    @property
    def n_eq_constrs(self) -> int:
        return 0 if self.A_eq is None else self.A_eq.shape[0]

    @property
    def is_binary(self) -> bool:
        """True if all integer variables have lb=0, ub=1."""
        for j in self.int_vars:
            if self.lb[j] != 0 or self.ub[j] != 1:
                return False
        return True

    def copy(self) -> ILPInstance:
        return copy.deepcopy(self)

    def bounds_list(self):
        """Return bounds as list of (lb, ub) tuples for scipy."""
        return list(zip(self.lb.tolist(), self.ub.tolist()))

    def describe(self) -> str:
        return (
            f"ILP '{self.name}': {self.n_vars} vars, "
            f"{self.n_constrs} ineq constrs, "
            f"{len(self.int_vars)} integer vars"
        )

    def variable_features(self, lp_x: np.ndarray | None = None) -> np.ndarray:
        """
        Per-variable features for GNN input.
        Returns shape (n_vars, 7):
          [obj_coef_norm, lb, ub, is_integer, constraint_degree,
           lp_value (0 if unknown), lp_fractionality (0 if unknown)]
        """
        n = self.n_vars
        obj_norm = self.c / (np.abs(self.c).max() + 1e-8)
        is_int = np.array([1.0 if j in self.int_vars else 0.0 for j in range(n)])
        degree = (self.A_ub != 0).sum(axis=0).astype(np.float64)
        degree = degree / (degree.max() + 1e-8)

        if lp_x is not None:
            lp_val = np.clip(lp_x, 0.0, 1.0)
            frac = np.array([
                min(lp_x[j], 1.0 - lp_x[j]) if j in self.int_vars else 0.0
                for j in range(n)
            ])
        else:
            lp_val = np.zeros(n)
            frac = np.zeros(n)

        return np.stack([obj_norm, self.lb, self.ub, is_int, degree, lp_val, frac], axis=1)

    def constraint_features(self) -> np.ndarray:
        """
        Per-constraint features for GNN input.
        Returns shape (n_constrs, 4):
          [rhs_norm, mean_coef, density, max_coef_norm]
        """
        rhs_norm = self.b_ub / (np.abs(self.b_ub).max() + 1e-8)
        mean_coef = self.A_ub.mean(axis=1)
        density = (self.A_ub != 0).mean(axis=1)
        max_coef = np.abs(self.A_ub).max(axis=1)
        max_coef_norm = max_coef / (max_coef.max() + 1e-8)
        return np.stack([rhs_norm, mean_coef, density, max_coef_norm], axis=1)

    def edge_features(self):
        """
        Returns (row_indices, col_indices, values) for nonzero entries of A_ub.
        Used to build the bipartite graph.
        """
        rows, cols = np.nonzero(self.A_ub)
        vals = self.A_ub[rows, cols]
        # Normalize values
        scale = np.abs(vals).max() + 1e-8
        vals_norm = vals / scale
        return rows, cols, vals_norm
