from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ablation_runner import run_ablation_suite
from utils.config import ExperimentConfig


def main() -> None:
    cfg = ExperimentConfig.from_yaml(ROOT / "configs" / "default.yaml")
    print(json.dumps(run_ablation_suite(cfg), indent=2))


if __name__ == "__main__":
    main()
