"""
Evaluate a trained policy against baselines and report metrics.

Usage:
    python scripts/run_eval.py [--config config/default.yaml]
                               [--data data/] [--ckpt checkpoints/rl/best.pt]
                               [--output results/eval.json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import numpy as np
import torch

from src.data.dataset import ILPDataset
from src.models.gnn import BipartiteGNN
from src.models.policy import ReformulationPolicy
from src.operators.registry import build_default_registry
from src.eval.metrics import evaluate_policy
from src.eval.baselines import evaluate_baselines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data", default="data")
    parser.add_argument("--ckpt", default="checkpoints/rl/best.pt")
    parser.add_argument("--output", default="results/eval.json")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    rl_cfg = cfg["rl"]
    eval_cfg = cfg["eval"]
    max_steps = args.max_steps or rl_cfg["max_steps"]
    device = args.device

    print(f"Loading {args.split} dataset...")
    ds = ILPDataset.load(Path(args.data) / f"{args.split}.pkl")
    instances = ds.instances[:eval_cfg["n_instances"]]
    print(f"Evaluating on {len(instances)} instances")

    registry = build_default_registry()

    # Build and load policy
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

    ckpt_path = Path(args.ckpt)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "policy" in ckpt:
            policy.load_state_dict(ckpt["policy"])
        else:
            policy.load_state_dict(ckpt)
        print(f"Loaded checkpoint: {args.ckpt}")
    else:
        print(f"WARNING: No checkpoint found at {args.ckpt}. Using random weights.")

    # Evaluate policy
    print("\n=== Policy Evaluation ===")
    policy_results = evaluate_policy(
        instances, policy, registry, max_steps=max_steps, greedy=True, verbose=True
    )

    # Evaluate baselines
    print("\n=== Baseline Evaluation ===")
    baseline_results = evaluate_baselines(instances, registry, max_steps=max_steps)
    print(f"Random baseline:    {baseline_results['random']['mean_reward']:.4f} +/- {baseline_results['random']['std_reward']:.4f}")
    print(f"Heuristic baseline: {baseline_results['heuristic']['mean_reward']:.4f} +/- {baseline_results['heuristic']['std_reward']:.4f}")
    print(f"Policy:             {policy_results['lp_improvement_mean']:.4f} +/- {policy_results['lp_improvement_std']:.4f}")

    # Operator ablation
    print("\n=== Operator Ablation ===")
    ablation_results = {}
    for op_idx, op in enumerate(registry.operators):
        from src.models.policy import ReformulationPolicy
        from src.eval.baselines import heuristic_baseline
        op_rewards = []
        for ilp in instances:
            from src.operators.base import OperatorAction
            from src.rewards.lp_gap import compute_lp_relaxation, compute_reward
            n_var = min(model_cfg["n_var_candidates"], ilp.n_vars)
            n_con = min(model_cfg["n_con_candidates"], ilp.n_constrs)
            density = (ilp.A_ub != 0).mean(axis=1)
            con_idx = list(np.argsort(-density)[:n_con])
            var_idx = list(np.argsort(-np.abs(ilp.c))[:n_var])
            action = OperatorAction(var_indices=var_idx, con_indices=con_idx)
            result = op.apply(ilp, action)
            r = compute_reward(ilp, result.ilp, normalize=True)
            op_rewards.append(r)
        mean_r = float(np.mean(op_rewards))
        ablation_results[op.name] = {"mean_reward": mean_r}
        print(f"  {op.name:25s}: {mean_r:.4f}")

    # Save results
    output = {
        "policy": {
            "lp_improvement_mean": policy_results["lp_improvement_mean"],
            "lp_improvement_std": policy_results["lp_improvement_std"],
            "pct_improved": policy_results["lp_improvement_pct_positive"],
            "frac_reduction_mean": policy_results["frac_reduction_mean"],
            "op_frequency": policy_results["op_frequency"],
        },
        "baselines": baseline_results,
        "ablation": ablation_results,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
