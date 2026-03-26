# HubRoute-Fly

PyTorch implementation of a fruit-fly-connectome-inspired sparse transformer encoder. Everything in this directory is self-contained so it can be trained over remote GPU login without touching the rest of the repository.

## Layout

- `configs/`: YAML configs for the default experiment and ablations.
- `data/`: synthetic long-context retrieval task and collator.
- `models/`: local attention, gateways, hub graph routing, HubRoute-Fly encoder, and dense reference baseline.
- `train/`: trainer, losses, scheduler, and checkpoints.
- `eval/`: evaluation, throughput benchmarking, ablation runner, and plotting.
- `utils/`: config parsing, masks, graph stats, seeding, and logging.
- `tests/`: mask, shape, and smoke tests.

## Run

Short single-run experiment:

```bash
python fruit-fly-connectome/run_experiment.py --config fruit-fly-connectome/configs/default.yaml --mode single
```

Stage schedule from local-only to full hub routing:

```bash
python fruit-fly-connectome/run_experiment.py --config fruit-fly-connectome/configs/default.yaml --mode staged
```

Dense baseline:

```bash
python fruit-fly-connectome/run_experiment.py --config fruit-fly-connectome/configs/default.yaml --mode dense
```

Unit tests:

```bash
python -m unittest discover fruit-fly-connectome/tests
```

## GPU Notes

- Training is written in pure PyTorch.
- `train.device` supports `cpu`, `cuda`, and `auto`.
- `train.mixed_precision` enables CUDA AMP.
- The trainer and model use standard `torch.nn.Module` code paths, so running on a remote GPU host is just a matter of pointing the config at `cuda`.
