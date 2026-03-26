"""
RL fine-tuning of the reformulation policy.

Usage:
    python scripts/run_rl.py [--config config/default.yaml] [--data data/]
                             [--pretrain-ckpt checkpoints/pretrain/best.pt]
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
from src.train.rl_trainer import RLTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data", default="data")
    parser.add_argument("--pretrain-ckpt", default=None,
                        help="Path to pretrained checkpoint (optional)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    rl_cfg = cfg["rl"]
    device = args.device

    print("Loading datasets...")
    train_ds = ILPDataset.load(Path(args.data) / "train.pkl")
    val_ds = ILPDataset.load(Path(args.data) / "val.pkl")

    train_inst = train_ds.instances
    val_inst = val_ds.instances
    print(f"Train: {len(train_inst)}, Val: {len(val_inst)}")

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
    ).to(device)

    # Load pretrained weights if provided
    if args.pretrain_ckpt and Path(args.pretrain_ckpt).exists():
        print(f"Loading pretrained weights from {args.pretrain_ckpt}")
        policy.load_state_dict(torch.load(args.pretrain_ckpt, map_location=device))
    else:
        print("Training from scratch (no pretrained checkpoint)")

    trainer = RLTrainer(
        policy=policy,
        registry=registry,
        lr=rl_cfg["lr"],
        weight_decay=rl_cfg["weight_decay"],
        gamma=rl_cfg["gamma"],
        entropy_coef=rl_cfg["entropy_coef"],
        baseline_decay=rl_cfg["baseline_decay"],
        max_steps=rl_cfg["max_steps"],
        device=device,
        ckpt_dir=rl_cfg["ckpt_dir"],
    )

    print("\nStarting RL training...")
    history = trainer.train(
        instances=train_inst,
        n_episodes=rl_cfg["n_episodes"],
        log_every=rl_cfg["log_every"],
        eval_every=rl_cfg["eval_every"],
        val_instances=val_inst,
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Serialize history (op_distribution contains lists, already JSON-serializable)
    with open(results_dir / "rl_history.json", "w") as f:
        json.dump(
            {k: v for k, v in history.items() if k != "results"},
            f, indent=2
        )

    print(f"\nRL training complete.")
    print(f"Best checkpoint saved to: {rl_cfg['ckpt_dir']}/best.pt")


if __name__ == "__main__":
    main()
