from __future__ import annotations

from typing import Dict

import torch


def summarize_graph(mask: torch.Tensor, top_k: int) -> Dict[str, float]:
    degrees = mask.sum(dim=-1).float()
    if degrees.numel() == 0:
        return {
            "mean_degree": 0.0,
            "max_degree": 0.0,
            "rich_club_coeff": 0.0,
        }
    top = degrees.topk(min(top_k, degrees.numel())).indices
    rich_subgraph = mask[top][:, top]
    possible = max(top.numel() * max(top.numel() - 1, 1), 1)
    rich_club = float(rich_subgraph.sum().item() / possible)
    return {
        "mean_degree": float(degrees.mean().item()),
        "max_degree": float(degrees.max().item()),
        "rich_club_coeff": rich_club,
    }
