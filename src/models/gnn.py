"""
Bipartite Graph Neural Network for ILP instances.

Graph structure (follows Gasse et al., NeurIPS 2019):
  - Variable nodes: features from ILPInstance.variable_features()
  - Constraint nodes: features from ILPInstance.constraint_features()
  - Edges: (constraint_i -> variable_j) with coefficient as edge weight

Message passing (K rounds):
  1. Constraint -> Variable:  h_v += Agg({ e_ij * h_c_i })
  2. Variable -> Constraint:  h_c += Agg({ e_ij * h_v_j })

Aggregation: sum (then passed through MLP with LayerNorm + ReLU).
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BipartiteMPLayer(nn.Module):
    """One round of bipartite message passing."""

    def __init__(self, var_dim: int, con_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__()
        # Con -> Var messages
        self.c2v_msg = nn.Linear(con_dim + edge_dim, hidden_dim)
        self.v_update = nn.Sequential(
            nn.Linear(var_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        # Var -> Con messages
        self.v2c_msg = nn.Linear(var_dim + edge_dim, hidden_dim)
        self.c_update = nn.Sequential(
            nn.Linear(con_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        h_var: torch.Tensor,      # (n_vars, var_dim)
        h_con: torch.Tensor,      # (n_cons, con_dim)
        edge_src: torch.Tensor,   # (n_edges,) constraint indices
        edge_dst: torch.Tensor,   # (n_edges,) variable indices
        edge_feat: torch.Tensor,  # (n_edges, edge_dim)
    ):
        n_vars = h_var.shape[0]
        n_cons = h_con.shape[0]

        # --- Constraint -> Variable ---
        c2v_input = torch.cat([h_con[edge_src], edge_feat], dim=-1)  # (n_edges, con_dim+edge_dim)
        c2v_msgs = self.c2v_msg(c2v_input)                           # (n_edges, hidden_dim)

        # Aggregate to variable nodes (sum)
        agg_to_var = torch.zeros(n_vars, c2v_msgs.shape[-1], device=h_var.device)
        agg_to_var.scatter_add_(0, edge_dst.unsqueeze(-1).expand_as(c2v_msgs), c2v_msgs)

        new_h_var = self.v_update(torch.cat([h_var, agg_to_var], dim=-1))

        # --- Variable -> Constraint ---
        v2c_input = torch.cat([new_h_var[edge_dst], edge_feat], dim=-1)  # (n_edges, var_dim+edge_dim)
        v2c_msgs = self.v2c_msg(v2c_input)                               # (n_edges, hidden_dim)

        agg_to_con = torch.zeros(n_cons, v2c_msgs.shape[-1], device=h_con.device)
        agg_to_con.scatter_add_(0, edge_src.unsqueeze(-1).expand_as(v2c_msgs), v2c_msgs)

        new_h_con = self.c_update(torch.cat([h_con, agg_to_con], dim=-1))

        return new_h_var, new_h_con


class BipartiteGNN(nn.Module):
    """
    K-layer bipartite GNN over ILP graphs.

    Produces per-node embeddings:
      var_emb:  (n_vars, hidden_dim)
      con_emb:  (n_cons, hidden_dim)
      graph_emb: (hidden_dim,)  -- global graph embedding (mean pooling)
    """

    def __init__(
        self,
        var_feat_dim: int = 5,
        con_feat_dim: int = 4,
        edge_feat_dim: int = 1,
        hidden_dim: int = 64,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # Input projections
        self.var_proj = nn.Linear(var_feat_dim, hidden_dim)
        self.con_proj = nn.Linear(con_feat_dim, hidden_dim)

        # Message passing layers
        self.mp_layers = nn.ModuleList([
            BipartiteMPLayer(hidden_dim, hidden_dim, edge_feat_dim, hidden_dim)
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: dict) -> dict:
        """
        Args:
            graph: dict with keys:
              var_feats (n_vars, var_feat_dim) -- already a tensor or numpy
              con_feats (n_cons, con_feat_dim)
              edge_src  (n_edges,)
              edge_dst  (n_edges,)
              edge_feats (n_edges, edge_feat_dim)

        Returns dict:
          var_emb:   (n_vars, hidden_dim)
          con_emb:   (n_cons, hidden_dim)
          graph_emb: (hidden_dim,)
        """
        device = next(self.parameters()).device

        var_feats = _to_tensor(graph["var_feats"], device)
        con_feats = _to_tensor(graph["con_feats"], device)
        edge_src = _to_tensor(graph["edge_src"], device, dtype=torch.long)
        edge_dst = _to_tensor(graph["edge_dst"], device, dtype=torch.long)
        edge_feats = _to_tensor(graph["edge_feats"], device)

        h_var = self.var_proj(var_feats)   # (n_vars, hidden_dim)
        h_con = self.con_proj(con_feats)   # (n_cons, hidden_dim)

        for layer in self.mp_layers:
            h_var_new, h_con_new = layer(h_var, h_con, edge_src, edge_dst, edge_feats)
            # Residual connections after first layer
            h_var = self.dropout(h_var_new) + h_var
            h_con = self.dropout(h_con_new) + h_con

        graph_emb = torch.cat([h_var.mean(0), h_con.mean(0)], dim=-1)  # (2*hidden_dim,)

        return {
            "var_emb": h_var,
            "con_emb": h_con,
            "graph_emb": graph_emb,
        }


def _to_tensor(x, device, dtype=torch.float32):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.tensor(x, dtype=dtype, device=device)
