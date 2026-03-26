from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch


def summarize_hub_usage(upload_weights: torch.Tensor | None) -> Dict[str, float]:
    if upload_weights is None:
        return {
            "hub_utilization_mean": 0.0,
            "hub_utilization_max": 0.0,
        }
    usage = upload_weights.mean(dim=(0, 1, 3))
    return {
        "hub_utilization_mean": float(usage.mean().item()),
        "hub_utilization_max": float(usage.max().item()),
    }


def summarize_tensor_norms(name: str, tensor: torch.Tensor | None) -> Dict[str, float]:
    if tensor is None:
        return {f"{name}_norm": 0.0}
    return {f"{name}_norm": float(tensor.norm(dim=-1).mean().item())}


class JsonlLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, payload: Dict[str, float]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
