"""
Quick end-to-end demo — no data files needed.
Generates 20 instances, runs 200 RL episodes, prints metrics.

Usage:
    python scripts/quick_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from src.data.generator import generate_dataset
from src.data.graph import ilp_to_graph_with_lp
from src.models.gnn import BipartiteGNN
from src.models.policy import ReformulationPolicy
from src.operators.registry import build_default_registry
from src.operators.base import OperatorAction
from src.rewards.lp_gap import compute_lp_relaxation, compute_reward
from src.train.rl_trainer import RLTrainer
from src.eval.metrics import evaluate_policy
from src.eval.baselines import evaluate_baselines


def main():
    print("=== ILPmaxing Quick Demo ===\n")

    # 1. Generate instances
    print("1. Generating ILP instances...")
    train_inst = generate_dataset(n_instances=50, seed=0)
    val_inst = generate_dataset(n_instances=20, seed=999)
    print(f"   Train: {len(train_inst)}, Val: {len(val_inst)}")

    # Show a sample instance
    inst = train_inst[0]
    print(f"   Sample: {inst.describe()}")
    lp = compute_lp_relaxation(inst)
    print(f"   LP obj={lp.obj:.3f}, fractional vars={lp.n_fractional}")

    # 2. Build model
    print("\n2. Building GNN policy...")
    gnn = BipartiteGNN(var_feat_dim=7, hidden_dim=32, n_layers=2)
    policy = ReformulationPolicy(gnn=gnn, n_operators=4, n_var_select=4, n_con_select=2, hidden_dim=32)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"   Parameters: {n_params:,}")

    # 3. Show one forward pass
    print("\n3. Single policy forward pass on sample instance...")
    graph = ilp_to_graph_with_lp(inst)
    registry = build_default_registry()

    op_idx, var_idx, con_idx, out = policy.sample_action(graph)
    op = registry[op_idx]
    action = OperatorAction(var_indices=var_idx, con_indices=con_idx)
    result = op.apply(inst, action)
    reward = compute_reward(inst, result.ilp, normalize=True)

    print(f"   Operator: {op.name}")
    print(f"   Action: vars={var_idx}, cons={con_idx}")
    print(f"   Result: {result.description}")
    print(f"   Reward: {reward:.4f}")

    if result.success:
        lp_after = compute_lp_relaxation(result.ilp)
        print(f"   LP before: {lp.obj:.3f}, LP after: {lp_after.obj:.3f}")

    # 4. RL training (short)
    print("\n4. RL training (200 episodes)...")
    trainer = RLTrainer(
        policy=policy,
        registry=registry,
        lr=3e-4,
        max_steps=2,
        ckpt_dir="checkpoints/demo",
    )
    history = trainer.train(
        instances=train_inst,
        n_episodes=200,
        log_every=50,
        eval_every=100,
        val_instances=val_inst,
        verbose=True,
    )

    # 5. Evaluate vs baselines
    print("\n5. Evaluation vs baselines...")
    policy_results = evaluate_policy(val_inst, policy, registry, max_steps=2, verbose=False)
    baseline_results = evaluate_baselines(val_inst, registry, max_steps=2, n_trials=3)

    print(f"\n   {'Method':<25} {'Mean LP Improvement':>20}")
    print(f"   {'-'*45}")
    print(f"   {'Random baseline':<25} {baseline_results['random']['mean_reward']:>20.4f}")
    print(f"   {'Heuristic baseline':<25} {baseline_results['heuristic']['mean_reward']:>20.4f}")
    print(f"   {'RL Policy (ours)':<25} {policy_results['lp_improvement_mean']:>20.4f}")
    print(f"\n   % instances improved: {policy_results['lp_improvement_pct_positive']:.1%}")
    print(f"   Frac. var reduction:  {policy_results['frac_reduction_mean']:.2f}")

    print("\n=== Demo complete! ===")
    print("Next steps:")
    print("  python scripts/generate_data.py  # generate full dataset")
    print("  python scripts/run_pretrain.py   # supervised pretraining")
    print("  python scripts/run_rl.py --pretrain-ckpt checkpoints/pretrain/best.pt")
    print("  python scripts/run_eval.py       # full evaluation")


if __name__ == "__main__":
    main()
