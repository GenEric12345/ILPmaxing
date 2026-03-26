from __future__ import annotations

from typing import Dict

import torch


def degree_histogram(mask: torch.Tensor) -> torch.Tensor:
    degrees = mask.sum(dim=-1)
    values, counts = torch.unique(degrees, return_counts=True)
    hist = torch.zeros(int(values.max().item()) + 1, dtype=torch.long)
    hist[values.long()] = counts
    return hist


def rich_club_coefficient(mask: torch.Tensor, top_k: int) -> float:
    degrees = mask.sum(dim=-1)
    top = degrees.topk(min(top_k, mask.shape[0])).indices
    subgraph = mask[top][:, top]
    possible = max(top.numel() * (top.numel() - 1), 1)
    return float(subgraph.sum().item() / possible)


def graph_stats(mask: torch.Tensor, top_k: int) -> Dict[str, float]:
    hist = degree_histogram(mask)
    return {
        "mean_degree": float(mask.sum(dim=-1).float().mean().item()),
        "rich_club": rich_club_coefficient(mask, top_k=top_k),
        "degree_histogram_bins": float(hist.numel()),
    }

