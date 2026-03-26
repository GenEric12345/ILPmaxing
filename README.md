# ILPmaxing

**Learning to Select Reformulation Operators for Mixed-Integer Programs**

A GNN-based reinforcement learning system that selects a small set of structured reformulation operators to tighten LP relaxations of binary ILPs — improving solver performance without running branch-and-bound during training.

---

## Core idea

Instead of learning arbitrary ILP rewriting, we learn *which* well-defined operators to apply *where*:

```
state  = ILP instance (as bipartite variable-constraint graph)
action = (operator_type, variable_subset, constraint_subset)
reward = LP_bound_after - LP_bound_before   [positive = tighter]
```

Training uses only LP solves (fast), never full B&B solves.

---

## Operator library

| Index | Operator | What it does |
|-------|----------|--------------|
| 0 | `BoundTightening` | Derives tighter variable bounds from constraint propagation |
| 1 | `CoverCut` | Adds a cover inequality for knapsack-type constraints |
| 2 | `CoeffStrengthening` | Tightens coefficients + GCD-based RHS rounding |
| 3 | `ConstraintAggregation` | Adds a surrogate constraint (weighted combination) |

All operators are valid reformulations: they never cut off feasible integer solutions.

---

## Architecture

```
ILP instance
    |
    v
Bipartite GNN (K layers of variable <-> constraint message passing)
    |
    +---> graph_emb --> Operator head --> P(operator type)
    |
    +---> var_emb   --> Attention head --> scores over variables
    |
    +---> con_emb   --> Attention head --> scores over constraints
```

**Factored action**: `log P(action) = log P(op) + sum log P(var_k) + sum log P(con_k)`

---

## Training pipeline

```
1. Generate ILP instances (random, knapsack, set cover, MIS)
2. Oracle labeling: try each operator, label = best LP improvement
3. Supervised pretraining: train operator-type head to predict oracle labels
4. RL fine-tuning: REINFORCE with LP-gap reward + entropy regularization
5. Evaluation: LP improvement, gap reduction, fractional variable reduction
```

---

## Quick start

```bash
# Install dependencies
pip install -e .

# Run end-to-end demo (no data files needed, ~30 seconds)
python scripts/quick_demo.py

# Full pipeline
python scripts/generate_data.py          # generates data/ (train/val/test)
python scripts/run_pretrain.py           # supervised pretraining
python scripts/run_rl.py \
    --pretrain-ckpt checkpoints/pretrain/best.pt
python scripts/run_eval.py               # evaluation vs baselines
```

---

## Project structure

```
src/
  data/
    ilp_instance.py      ILPInstance dataclass (c, A_ub, b_ub, bounds, int_vars)
    graph.py             ILP -> bipartite graph (for GNN input)
    generator.py         Synthetic generators: random, knapsack, set cover, MIS
    dataset.py           ILPDataset with precomputed LP relaxations
  operators/
    base.py              BaseOperator, OperatorAction, OperatorResult
    bound_tighten.py     Constraint-propagation bound tightening
    cover_cut.py         Cover inequality generation
    coeff_strengthen.py  Coefficient + GCD strengthening
    constraint_agg.py    Surrogate constraint aggregation
    registry.py          Operator registry (index -> operator)
  models/
    gnn.py               BipartiteGNN with K-layer message passing
    policy.py            ReformulationPolicy: GNN + operator/node heads
  rewards/
    lp_gap.py            LP relaxation solving + reward computation
  train/
    pretrain.py          Supervised pretraining on oracle labels
    rl_trainer.py        REINFORCE with EMA baseline
  eval/
    metrics.py           LP improvement, gap reduction, frac. var metrics
    baselines.py         Random and heuristic baselines
scripts/
  quick_demo.py          End-to-end demo (no setup needed)
  generate_data.py       Generate + label dataset
  run_pretrain.py        Supervised pretraining
  run_rl.py              RL fine-tuning
  run_eval.py            Full evaluation + ablation
config/
  default.yaml           All hyperparameters
```

---

## Key hyperparameters (config/default.yaml)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.hidden_dim` | 64 | GNN hidden dimension |
| `model.n_gnn_layers` | 3 | Message passing rounds |
| `model.n_operators` | 4 | Operator library size |
| `rl.max_steps` | 3 | Max reformulation steps per episode |
| `rl.entropy_coef` | 0.01 | Exploration bonus |
| `rl.n_episodes` | 5000 | Training episodes |

---

## Metrics

**Primary (fast, LP-only):**
- LP bound improvement: `LP_obj_after - LP_obj_before`
- LP gap reduction: `(gap_orig - gap_final) / |gap_orig|` (when optimum known)
- Fractional variable reduction

**Secondary (held-out, expensive):**
- B&B node count reduction
- Solve time reduction

**Baselines:**
- No reformulation (identity)
- Random operator selection
- Heuristic (LP-guided greedy)
- Per-operator ablation

---

## Dependencies

- `torch >= 2.0` (GNN, RL training)
- `scipy >= 1.10` (LP solver via HiGHS)
- `numpy`, `pyyaml`, `tqdm`

No `torch_geometric` required — bipartite message passing is implemented in pure PyTorch.

---

## Research framing

> "A graph neural network policy that selects parameterized reformulation operators to improve LP relaxation quality of MILPs, trained with reinforcement learning using LP-gap rewards."

**What this is NOT:** a new ILP solver. We operate at the *modeling* layer, not the solving layer.

**Contribution:** a learnable decision layer between problem formulation and the solver — analogous to learned cut selection or branching, but at the formulation level.
