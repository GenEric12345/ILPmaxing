"""
Generate and save synthetic ILP datasets.

Usage:
    python scripts/generate_data.py [--config config/default.yaml] [--output data/]
"""

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import numpy as np

from src.data.generator import generate_dataset
from src.data.dataset import ILPDataset
from src.operators.registry import build_default_registry
from src.train.pretrain import generate_oracle_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--output", default="data")
    parser.add_argument("--no-labels", action="store_true",
                        help="Skip oracle label generation (faster)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    print("Generating training instances...")
    train_inst = generate_dataset(
        n_instances=data_cfg["n_train"],
        n_vars_range=data_cfg["n_vars_range"],
        n_constrs_range=data_cfg["n_constrs_range"],
        density=data_cfg["density"],
        seed=data_cfg["seed"],
    )

    print("Generating validation instances...")
    val_inst = generate_dataset(
        n_instances=data_cfg["n_val"],
        n_vars_range=data_cfg["n_vars_range"],
        n_constrs_range=data_cfg["n_constrs_range"],
        density=data_cfg["density"],
        seed=data_cfg["seed"] + 1,
    )

    print("Generating test instances...")
    test_inst = generate_dataset(
        n_instances=data_cfg["n_test"],
        n_vars_range=data_cfg["n_vars_range"],
        n_constrs_range=data_cfg["n_constrs_range"],
        density=data_cfg["density"],
        seed=data_cfg["seed"] + 2,
    )

    registry = build_default_registry()

    if not args.no_labels:
        print("\nGenerating oracle labels for pretraining...")
        print("  Training set:")
        train_labels = generate_oracle_labels(
            train_inst, registry,
            n_var_select=model_cfg["n_var_candidates"],
            n_con_select=model_cfg["n_con_candidates"],
        )
        print("  Validation set:")
        val_labels = generate_oracle_labels(
            val_inst, registry,
            n_var_select=model_cfg["n_var_candidates"],
            n_con_select=model_cfg["n_con_candidates"],
        )
    else:
        train_labels = [-1] * len(train_inst)
        val_labels = [-1] * len(val_inst)

    print("\nBuilding datasets (precomputing LP relaxations)...")
    train_ds = ILPDataset(train_inst, labels=train_labels, precompute_lp=True)
    val_ds = ILPDataset(val_inst, labels=val_labels, precompute_lp=True)
    test_ds = ILPDataset(test_inst, labels=None, precompute_lp=True)

    train_ds.save(out_dir / "train.pkl")
    val_ds.save(out_dir / "val.pkl")
    test_ds.save(out_dir / "test.pkl")

    print(f"\nSaved to {out_dir}/")
    print(f"  train: {len(train_ds)} instances")
    print(f"  val:   {len(val_ds)} instances")
    print(f"  test:  {len(test_ds)} instances")

    # Label distribution
    from collections import Counter
    dist = Counter(train_labels)
    print(f"\nTraining label distribution: {dict(dist)}")
    print(f"  ({registry.names})")


if __name__ == "__main__":
    main()
