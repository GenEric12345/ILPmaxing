from __future__ import annotations

import argparse
from pathlib import Path

from train.trainer import run_dense_baseline, run_experiment, run_stage_schedule
from utils.config import ExperimentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HubRoute-Fly experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "default.yaml",
        help="Path to an experiment YAML file.",
    )
    parser.add_argument(
        "--mode",
        choices=["single", "staged", "dense"],
        default="single",
        help="Train one HubRoute-Fly model, the staged schedule, or a dense baseline.",
    )
    args = parser.parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.mode == "single":
        result = run_experiment(cfg)
    elif args.mode == "staged":
        result = run_stage_schedule(cfg)
    else:
        result = run_dense_baseline(cfg)
    print(result)


if __name__ == "__main__":
    main()
