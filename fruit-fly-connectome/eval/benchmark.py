from __future__ import annotations

import time
from typing import Dict

import torch

from train.losses import compute_loss


def _to_float(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


@torch.no_grad()
def evaluate_loader(model, loader, stage: str, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_examples = 0
    last_stats: Dict[str, float] = {}

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids, padding_mask=padding_mask, stage=stage, need_weights=True)
        loss, _ = compute_loss(outputs, labels, train_cfg=type("Cfg", (), {"hub_usage_weight": 0.0})())
        preds = outputs["logits"].argmax(dim=-1)
        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).float().sum().item()
        total_examples += labels.size(0)
        last_stats = {key: _to_float(value) for key, value in outputs.get("scalar_stats", {}).items()}

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
        **last_stats,
    }


@torch.no_grad()
def benchmark_throughput(model, loader, stage: str, device: torch.device, max_batches: int = 10) -> Dict[str, float]:
    model.eval()
    total_tokens = 0
    start = time.perf_counter()
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        _ = model(input_ids, padding_mask=padding_mask, stage=stage, need_weights=False)
        total_tokens += (~padding_mask).sum().item()
    elapsed = max(time.perf_counter() - start, 1e-6)
    return {
        "tokens_per_second": total_tokens / elapsed,
        "measured_batches": float(min(max_batches, len(loader))),
    }
