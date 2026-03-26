"""
Converts an ILPInstance to a bipartite graph representation for GNN input.

Graph structure:
  - Variable nodes  (n_vars)     features: [obj, lb, ub, is_int, degree, lp_val, lp_frac]
  - Constraint nodes (n_constrs) features: [rhs_norm, mean_coef, density, max_coef_norm]
  - Edges: (constraint_i, variable_j) for each nonzero A_ub[i, j]
    - Edge features: normalized coefficient value

If lp_x is provided (LP relaxation solution), LP value and fractionality
are included as variable node features — critical for learning which variables
to target with cover cuts and bound tightening.
"""

from __future__ import annotations
from typing import Optional

import numpy as np
from .ilp_instance import ILPInstance


def ilp_to_graph(ilp: ILPInstance, lp_x: Optional[np.ndarray] = None) -> dict:
    """
    Returns a dict with:
      var_feats:      (n_vars, 7)        -- includes LP solution features
      con_feats:      (n_all_constrs, 5) -- ineq rows then eq rows; is_equality flag
      edge_src:       (n_edges,)         -- constraint node indices
      edge_dst:       (n_edges,)         -- variable node indices
      edge_feats:     (n_edges, 1)       -- normalized coefficient
      n_vars:         int
      n_constrs:      int  -- total constraint nodes (ineq + eq)
      n_ineq_constrs: int  -- ineq-only count; operators act on [0..n_ineq_constrs)
    """
    var_feats = ilp.variable_features(lp_x=lp_x)  # (n_vars, 7)
    con_feats = ilp.constraint_features()           # (n_all_constrs, 5)

    rows, cols, vals = ilp.edge_features()
    edge_feats = vals[:, None]                      # (n_edges, 1)

    return {
        "var_feats":      var_feats.astype(np.float32),
        "con_feats":      con_feats.astype(np.float32),
        "edge_src":       rows.astype(np.int64),
        "edge_dst":       cols.astype(np.int64),
        "edge_feats":     edge_feats.astype(np.float32),
        "n_vars":         ilp.n_vars,
        "n_constrs":      ilp.n_all_constrs,   # total (ineq + eq) for GNN
        "n_ineq_constrs": ilp.n_constrs,       # A_ub rows only; for operator action selection
    }


def ilp_to_graph_with_lp(ilp: ILPInstance) -> dict:
    """
    Convenience wrapper: solves LP relaxation first, then builds graph.
    Used during training/evaluation when LP features are needed.
    """
    from ..rewards.lp_gap import compute_lp_relaxation
    lp = compute_lp_relaxation(ilp)
    lp_x = lp.x if lp.feasible else None
    return ilp_to_graph(ilp, lp_x=lp_x)
