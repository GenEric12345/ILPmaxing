from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def plot_training_curves(records: List[Dict[str, float]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [record["step"] for record in records]
    losses = [record["train_loss"] for record in records]
    plt.figure(figsize=(8, 4))
    plt.plot(steps, losses, label="train")
    val_records = [record for record in records if "val_loss" in record]
    if val_records:
        plt.plot([record["step"] for record in val_records], [record["val_loss"] for record in val_records], label="val")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
