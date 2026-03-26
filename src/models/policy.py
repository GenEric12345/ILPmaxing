"""
Reformulation Policy Network.

Factored action space:
  a = (operator_type, var_indices, con_indices)

Output distributions:
  1. operator_dist:  Categorical over K operators  [from graph_emb]
  2. var_scores:     Score per variable node       [from var_emb + query]
  3. con_scores:     Score per constraint node     [from con_emb + query]

Variable/constraint selection:
  - Score each node via attention: score_j = MLP(var_emb_j || graph_emb)
  - Take top-k by score (differentiable via Gumbel-softmax at training)
  - At inference: argmax top-k

The policy is conditioned on the operator type:
  - Each operator type has its own attention head for var/con selection.
"""

from __future__ import annotations
from typing import Tuple, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gnn import BipartiteGNN


class ReformulationPolicy(nn.Module):
    """
    Full policy: GNN encoder + operator type head + node selection heads.

    Args:
        gnn:           BipartiteGNN instance
        n_operators:   number of reformulation operators
        n_var_select:  how many variable indices to select per action
        n_con_select:  how many constraint indices to select per action
        hidden_dim:    must match gnn.hidden_dim
    """

    def __init__(
        self,
        gnn: BipartiteGNN,
        n_operators: int = 4,
        n_var_select: int = 5,
        n_con_select: int = 3,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.gnn = gnn
        self.n_operators = n_operators
        self.n_var_select = n_var_select
        self.n_con_select = n_con_select
        self.hidden_dim = hidden_dim

        graph_emb_dim = 2 * hidden_dim  # var_mean + con_mean

        # Operator type head
        self.op_head = nn.Sequential(
            nn.Linear(graph_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_operators),
        )

        # Per-operator attention heads for variable selection
        self.var_attn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + graph_emb_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(n_operators)
        ])

        # Per-operator attention heads for constraint selection
        self.con_attn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + graph_emb_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(n_operators)
        ])

    def forward(
        self,
        graph: dict,
        op_idx: Optional[int] = None,
        temperature: float = 1.0,
    ) -> dict:
        """
        Forward pass.

        Args:
            graph:       bipartite graph dict (from ilp_to_graph)
            op_idx:      if given, use this operator and only compute node selection
            temperature: softmax temperature (higher = more exploration)

        Returns dict:
            op_logits:     (n_operators,)
            op_probs:      (n_operators,)
            var_logits:    (n_vars,)       -- scores for each variable
            con_logits:    (n_constrs,)    -- scores for each constraint
            var_emb:       (n_vars, H)
            con_emb:       (n_constrs, H)
            graph_emb:     (2H,)
        """
        enc = self.gnn(graph)
        var_emb = enc["var_emb"]    # (n_vars, H)
        con_emb = enc["con_emb"]    # (n_cons, H)
        g_emb = enc["graph_emb"]   # (2H,)

        # Operator type distribution
        op_logits = self.op_head(g_emb) / temperature    # (n_operators,)
        op_probs = F.softmax(op_logits, dim=-1)

        # Determine which operator head to use for node attention
        if op_idx is None:
            # Use expected attention (soft combination over operators)
            use_op = int(op_probs.argmax().item())
        else:
            use_op = op_idx

        # Variable attention
        g_expand_var = g_emb.unsqueeze(0).expand(var_emb.shape[0], -1)  # (n_vars, 2H)
        var_input = torch.cat([var_emb, g_expand_var], dim=-1)           # (n_vars, H+2H)
        var_logits = self.var_attn[use_op](var_input).squeeze(-1)        # (n_vars,)

        # Constraint attention
        g_expand_con = g_emb.unsqueeze(0).expand(con_emb.shape[0], -1)
        con_input = torch.cat([con_emb, g_expand_con], dim=-1)
        con_logits = self.con_attn[use_op](con_input).squeeze(-1)        # (n_cons,)

        return {
            "op_logits": op_logits,
            "op_probs": op_probs,
            "var_logits": var_logits,
            "con_logits": con_logits,
            "var_emb": var_emb,
            "con_emb": con_emb,
            "graph_emb": g_emb,
        }

    def sample_action(
        self,
        graph: dict,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> Tuple[int, List[int], List[int], dict]:
        """
        Sample a factored action (op_idx, var_indices, con_indices).

        Returns:
            op_idx:      chosen operator index
            var_indices: list of selected variable indices
            con_indices: list of selected constraint indices
            out:         full policy forward output (for log-prob computation)
        """
        out = self.forward(graph, temperature=temperature)

        n_vars = graph["n_vars"]
        # n_ineq_constrs: operators act on A_ub rows only (indices 0..n_ineq-1).
        # Falls back to n_constrs for graphs that pre-date this field.
        n_ineq = graph.get("n_ineq_constrs", graph["n_constrs"])

        if greedy:
            op_idx = int(out["op_probs"].argmax().item())
        else:
            op_idx = int(torch.multinomial(out["op_probs"], 1).item())

        # Re-run node attention with the chosen operator
        out2 = self.forward(graph, op_idx=op_idx, temperature=temperature)

        var_logits = out2["var_logits"]
        con_logits = out2["con_logits"]

        k_var = min(self.n_var_select, n_vars)
        k_con = min(self.n_con_select, n_ineq)

        if greedy:
            var_indices = torch.topk(var_logits, k_var).indices.tolist()
            con_indices = torch.topk(con_logits[:n_ineq], k_con).indices.tolist()
        else:
            var_probs = F.softmax(var_logits, dim=-1)
            con_probs = F.softmax(con_logits[:n_ineq], dim=-1)
            var_indices = torch.multinomial(var_probs, k_var, replacement=False).tolist()
            con_indices = torch.multinomial(con_probs, k_con, replacement=False).tolist()

        return op_idx, var_indices, con_indices, out2

    def log_prob(
        self,
        out: dict,
        op_idx: int,
        var_indices: List[int],
        con_indices: List[int],
    ) -> torch.Tensor:
        """
        Compute log P(action | state) for REINFORCE.

        Factored: log P = log P(op) + sum_k log P(var_k) + sum_k log P(con_k)
        (Treating as independent selections — tractable approximation.)
        """
        log_p_op = F.log_softmax(out["op_logits"], dim=-1)[op_idx]

        var_log_probs = F.log_softmax(out["var_logits"], dim=-1)
        log_p_var = var_log_probs[var_indices].sum()

        con_log_probs = F.log_softmax(out["con_logits"], dim=-1)
        log_p_con = con_log_probs[con_indices].sum()

        return log_p_op + log_p_var + log_p_con

    def entropy(self, out: dict) -> torch.Tensor:
        """Policy entropy for exploration regularization."""
        h_op = -(out["op_probs"] * (out["op_probs"] + 1e-9).log()).sum()
        var_probs = F.softmax(out["var_logits"], dim=-1)
        h_var = -(var_probs * (var_probs + 1e-9).log()).sum()
        con_probs = F.softmax(out["con_logits"], dim=-1)
        h_con = -(con_probs * (con_probs + 1e-9).log()).sum()
        return h_op + h_var + h_con
