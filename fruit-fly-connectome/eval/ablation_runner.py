from __future__ import annotations

from dataclasses import replace
from typing import Dict

from data.synthetic import build_dataloaders
from eval.benchmark import evaluate_loader
from models.baselines import DenseReferenceEncoder
from models.hubroute_encoder import HubRouteEncoder
from train.trainer import Trainer
from utils.config import ExperimentConfig
from utils.seed import set_seed


def _variant_config(cfg: ExperimentConfig, variant: str) -> ExperimentConfig:
    if variant == "local_only":
        return replace(cfg, train=replace(cfg.train, stage="local_only"))
    if variant == "random_hubs":
        return replace(cfg, model=replace(cfg.model, hub_graph_variant="random"))
    if variant == "no_rich_club":
        return replace(cfg, model=replace(cfg.model, hub_graph_variant="no_rich_club"))
    if variant == "no_communities":
        return replace(cfg, model=replace(cfg.model, hub_graph_variant="no_communities"))
    return cfg


def run_ablation_suite(cfg: ExperimentConfig) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    for index, variant in enumerate(cfg.eval.variants):
        variant_cfg = _variant_config(cfg, variant)
        set_seed(variant_cfg.seed + index)
        train_loader, val_loader, test_loader = build_dataloaders(variant_cfg)
        if variant == "dense_reference":
            trainer = Trainer(DenseReferenceEncoder(variant_cfg.model), variant_cfg)
        else:
            trainer = Trainer(HubRouteEncoder(variant_cfg.model), variant_cfg)
        history = trainer.fit(train_loader, val_loader)
        results[variant] = {
            "best_val_loss": float(history["best_val_loss"]),
            **evaluate_loader(trainer.model, test_loader, trainer.stage, trainer.device),
        }
    return results
