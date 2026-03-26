"""
Run supervised pretraining on oracle-labeled ILP instances.

Usage:
    python scripts/run_pretrain.py [--config config/default.yaml] [--data data/]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import torch

from src.data.dataset import ILPDataset
from src.models.gnn import BipartiteGNN
from src.models.policy import ReformulationPolicy
from src.operators.registry import build_default_registry
from src.train.pretrain import PretrainTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data", default="data")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    pt_cfg = cfg["pretrain"]
    device = args.device

    print("Loading datasets...")
    train_ds = ILPDataset.load(Path(args.data) / "train.pkl")
    val_ds = ILPDataset.load(Path(args.data) / "val.pkl")

    train_inst = train_ds.instances
    val_inst = val_ds.instances
    train_labels = train_ds.labels
    val_labels = val_ds.labels

    print(f"Train: {len(train_inst)} instances, Val: {len(val_inst)} instances")

    registry = build_default_registry()

    # Build model
    gnn = BipartiteGNN(
        var_feat_dim=model_cfg["var_feat_dim"],
        con_feat_dim=model_cfg["con_feat_dim"],
        edge_feat_dim=model_cfg["edge_feat_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        n_layers=model_cfg["n_gnn_layers"],
        dropout=model_cfg["dropout"],
    )
    policy = ReformulationPolicy(
        gnn=gnn,
        n_operators=model_cfg["n_operators"],
        n_var_select=model_cfg["n_var_candidates"],
        n_con_select=model_cfg["n_con_candidates"],
        hidden_dim=model_cfg["hidden_dim"],
    )

    n_params = sum(p.numel() for p in policy.parameters())
    print(f"Policy parameters: {n_params:,}")

    trainer = PretrainTrainer(
        policy=policy,
        registry=registry,
        lr=pt_cfg["lr"],
        weight_decay=pt_cfg["weight_decay"],
        device=device,
        ckpt_dir=pt_cfg["ckpt_dir"],
    )

    print("\nStarting pretraining...")
    history = trainer.train(
        train_instances=train_inst,
        val_instances=val_inst,
        train_labels=train_labels,
        val_labels=val_labels,
        n_epochs=pt_cfg["n_epochs"],
        patience=pt_cfg["patience"],
    )

    # Save history
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "pretrain_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nPretraining complete.")
    print(f"Best val accuracy: {max(history['val_acc']):.3f}")
    print(f"Checkpoint saved to: {pt_cfg['ckpt_dir']}/best.pt")


if __name__ == "__main__":
    main()
