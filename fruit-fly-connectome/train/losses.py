from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from utils.config import TrainerConfig


def compute_loss(
    outputs: Dict[str, torch.Tensor | Dict[str, float]],
    labels: torch.Tensor,
    train_cfg: TrainerConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits = outputs["logits"]
    loss = F.cross_entropy(logits, labels)
    metrics = {
        "loss": float(loss.detach().cpu()),
    }

    if train_cfg.hub_usage_weight > 0.0:
        diagnostics = outputs.get("diagnostics", {})
        weights = diagnostics.get("upload_attn_weights") if isinstance(diagnostics, dict) else None
        if weights is not None:
            usage = weights.mean(dim=(0, 1, 3))
            target = torch.full_like(usage, 1.0 / max(usage.numel(), 1))
            hub_usage_penalty = F.mse_loss(usage, target)
            loss = loss + train_cfg.hub_usage_weight * hub_usage_penalty
            metrics["hub_usage_penalty"] = float(hub_usage_penalty.detach().cpu())

    return loss, metrics
