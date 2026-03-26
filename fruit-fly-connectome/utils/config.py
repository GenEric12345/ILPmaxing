from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass
class HubRouteConfig:
    vocab_size: int = 256
    n_classes: int = 8
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.1
    max_position_embeddings: int = 4096
    seq_len: int = 1024
    module_size: int = 64
    gateways_per_module: int = 4
    n_hubs: int = 16
    n_rich_hubs: int = 4
    n_hub_communities: int = 8
    hub_rounds: int = 2
    pad_token_id: int = 0
    cls_token_id: int = 1
    hub_graph_variant: str = "fly"
    graph_seed: int = 17
    use_gateways: bool = True
    use_hubs: bool = True

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "HubRouteConfig":
        return cls(**values)


@dataclass
class SyntheticDataConfig:
    train_examples: int = 512
    val_examples: int = 128
    test_examples: int = 128
    min_seq_len: int = 256
    max_seq_len: int = 1024
    module_size: int = 64
    n_classes: int = 8
    noise_vocab_size: int = 64
    seed: int = 7
    pad_token_id: int = 0
    cls_token_id: int = 1
    local_signal_tokens_per_class: int = 6

    @classmethod
    def from_dict(cls, values: Dict[str, Any], model_cfg: HubRouteConfig) -> "SyntheticDataConfig":
        merged = dict(values)
        merged.setdefault("module_size", model_cfg.module_size)
        merged.setdefault("n_classes", model_cfg.n_classes)
        merged.setdefault("pad_token_id", model_cfg.pad_token_id)
        merged.setdefault("cls_token_id", model_cfg.cls_token_id)
        return cls(**merged)


@dataclass
class TrainerConfig:
    batch_size: int = 16
    epochs: int = 6
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    stage: str = "full"
    hub_usage_weight: float = 0.0
    rich_club_weight: float = 0.0
    checkpoint_dir: str = "checkpoints"
    mixed_precision: bool = False
    device: str = "auto"
    log_every: int = 25

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "TrainerConfig":
        return cls(**values)


@dataclass
class EvalConfig:
    batch_size: int = 16
    variants: List[str] = field(
        default_factory=lambda: ["full", "local_only", "random_hubs", "no_rich_club", "no_communities"]
    )

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "EvalConfig":
        return cls(**values)


@dataclass
class ExperimentConfig:
    seed: int = 7
    output_dir: str = "fruit-fly-connectome/runs/default"
    model: HubRouteConfig = field(default_factory=HubRouteConfig)
    data: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    train: TrainerConfig = field(default_factory=TrainerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "ExperimentConfig":
        model_cfg = HubRouteConfig.from_dict(values.get("model", {}))
        data_cfg = SyntheticDataConfig.from_dict(values.get("data", {}), model_cfg=model_cfg)
        train_cfg = TrainerConfig.from_dict(values.get("train", {}))
        eval_cfg = EvalConfig.from_dict(values.get("eval", {}))
        return cls(
            seed=values.get("seed", 7),
            output_dir=values.get("output_dir", "fruit-fly-connectome/runs/default"),
            model=model_cfg,
            data=data_cfg,
            train=train_cfg,
            eval=eval_cfg,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig.from_yaml(path)
