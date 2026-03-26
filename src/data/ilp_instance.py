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
    def n_all_constrs(self) -> int:
        """Total constraints: inequality + equality."""
        return self.n_constrs + self.n_eq_constrs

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
        """Return bounds as list of (lb, ub) tuples for scipy linprog.
        Converts ±1e15+ to None (scipy's sentinel for no bound)."""
        result = []
        for lo, hi in zip(self.lb, self.ub):
            lo = None if lo <= -1e15 else float(lo)
            hi = None if hi >=  1e15 else float(hi)
            result.append((lo, hi))
        return result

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
          [obj_coef_norm, lb_norm, ub_norm, is_integer, constraint_degree,
           lp_value_norm (0 if unknown), lp_fractionality (0 if unknown)]

        Works for general MIP: bounds are log-clipped; lp_val is normalized
        by each variable's own [lb, ub] range.
        """
        n = self.n_vars
        obj_norm = self.c / (np.abs(self.c).max() + 1e-8)
        is_int = np.array([1.0 if j in self.int_vars else 0.0 for j in range(n)])

        # Degree: count appearances in both ineq and eq constraints
        degree = (self.A_ub != 0).sum(axis=0).astype(np.float64)
        if self.A_eq is not None and self.n_eq_constrs > 0:
            degree += (self.A_eq != 0).sum(axis=0).astype(np.float64)
        degree = degree / (degree.max() + 1e-8)

        # Normalize bounds: clip to [-1000, 1000] and scale to [-1, 1]
        lb_norm = np.clip(self.lb, -1000.0, 1000.0) / 1000.0
        ub_norm = np.clip(self.ub, -1000.0, 1000.0) / 1000.0

        if lp_x is not None:
            # Normalize LP value by variable's own range
            lb_c = np.where(self.lb > -1e9, self.lb, 0.0)
            ub_c = np.where(self.ub <  1e9, self.ub, 1.0)
            span = np.maximum(ub_c - lb_c, 1e-8)
            lp_val = np.clip((lp_x - lb_c) / span, 0.0, 1.0)
            # Fractionality: distance to nearest integer, in [0, 0.5]
            frac_raw = np.array([
                abs(lp_x[j] - round(lp_x[j])) if j in self.int_vars else 0.0
                for j in range(n)
            ])
            frac = np.minimum(frac_raw, 1.0 - frac_raw)
        else:
            lp_val = np.zeros(n)
            frac = np.zeros(n)

        return np.stack([obj_norm, lb_norm, ub_norm, is_int, degree, lp_val, frac], axis=1)

    def constraint_features(self) -> np.ndarray:
        """
        Per-constraint features for GNN input — includes both ineq and eq rows.
        Returns shape (n_all_constrs, 5):
          [rhs_norm, mean_coef, density, max_coef_norm, is_equality]

        Row order: all A_ub rows first, then all A_eq rows.
        """
        parts = []

        if self.n_constrs > 0:
            rhs_norm = self.b_ub / (np.abs(self.b_ub).max() + 1e-8)
            mean_coef = self.A_ub.mean(axis=1)
            density = (self.A_ub != 0).mean(axis=1)
            max_coef = np.abs(self.A_ub).max(axis=1)
            max_norm = max_coef / (max_coef.max() + 1e-8)
            is_eq = np.zeros(self.n_constrs)
            parts.append(np.stack([rhs_norm, mean_coef, density, max_norm, is_eq], axis=1))

        if self.A_eq is not None and self.n_eq_constrs > 0:
            rhs_norm = self.b_eq / (np.abs(self.b_eq).max() + 1e-8)
            mean_coef = self.A_eq.mean(axis=1)
            density = (self.A_eq != 0).mean(axis=1)
            max_coef = np.abs(self.A_eq).max(axis=1)
            max_norm = max_coef / (max_coef.max() + 1e-8)
            is_eq = np.ones(self.n_eq_constrs)
            parts.append(np.stack([rhs_norm, mean_coef, density, max_norm, is_eq], axis=1))

        if not parts:
            return np.zeros((0, 5), dtype=np.float64)
        return np.concatenate(parts, axis=0)

    def edge_features(self):
        """
        Returns (row_indices, col_indices, values) for all constraint edges.

        Row indices:
          [0 .. n_constrs-1]             -> A_ub (inequality) rows
          [n_constrs .. n_all_constrs-1] -> A_eq (equality) rows

        Values are normalized by the global max absolute coefficient.
        """
        parts = []

        if self.n_constrs > 0:
            rows, cols = np.nonzero(self.A_ub)
            vals = self.A_ub[rows, cols]
            parts.append((rows, cols, vals))

        if self.A_eq is not None and self.n_eq_constrs > 0:
            rows, cols = np.nonzero(self.A_eq)
            vals = self.A_eq[rows, cols]
            parts.append((rows + self.n_constrs, cols, vals))

        if not parts:
            empty = np.array([], dtype=np.int64)
            return empty, empty, np.array([], dtype=np.float64)

        all_rows = np.concatenate([p[0] for p in parts])
        all_cols = np.concatenate([p[1] for p in parts])
        all_vals = np.concatenate([p[2] for p in parts])
        scale = np.abs(all_vals).max() + 1e-8
        return all_rows, all_cols, all_vals / scale
