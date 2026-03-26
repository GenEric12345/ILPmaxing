from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import torch
from torch.optim import AdamW

from data.synthetic import build_dataloaders
from eval.benchmark import evaluate_loader
from models.baselines import DenseReferenceEncoder
from models.hubroute_encoder import HubRouteEncoder
from train.checkpoints import save_checkpoint
from train.losses import compute_loss
from train.schedules import make_warmup_scheduler
from utils.config import ExperimentConfig
from utils.logging import JsonlLogger
from utils.seed import set_seed


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


class Trainer:
    def __init__(self, model: torch.nn.Module, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.model = model.to(self.device)
        self.stage = cfg.train.stage
        self.optimizer = AdamW(self.model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        self.logger = JsonlLogger(Path(cfg.output_dir) / "metrics.jsonl")
        self.best_val_loss = float("inf")
        self.use_amp = cfg.train.mixed_precision and self.device.type == "cuda"
        self.autocast_device = "cuda" if self.device.type == "cuda" else "cpu"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def fit(self, train_loader, val_loader) -> Dict[str, object]:
        total_steps = max(len(train_loader) * self.cfg.train.epochs, 1)
        scheduler = make_warmup_scheduler(self.optimizer, total_steps=total_steps, warmup_ratio=self.cfg.train.warmup_ratio)
        history: List[Dict[str, float]] = []
        global_step = 0

        for epoch in range(self.cfg.train.epochs):
            self.model.train()
            for batch in train_loader:
                global_step += 1
                start = time.perf_counter()
                input_ids = batch["input_ids"].to(self.device)
                padding_mask = batch["padding_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(self.autocast_device, enabled=self.use_amp):
                    outputs = self.model(
                        input_ids,
                        padding_mask=padding_mask,
                        stage=self.stage,
                        need_weights=False,
                    )
                    loss, loss_metrics = compute_loss(outputs, labels, self.cfg.train)

                if self.use_amp:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
                    self.optimizer.step()
                scheduler.step()

                preds = outputs["logits"].argmax(dim=-1)
                duration = max(time.perf_counter() - start, 1e-6)
                record = {
                    "step": float(global_step),
                    "epoch": float(epoch + 1),
                    "train_loss": float(loss.detach().cpu()),
                    "train_accuracy": float((preds == labels).float().mean().item()),
                    "tokens_per_second": float((~padding_mask).sum().item() / duration),
                    "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                    **loss_metrics,
                }
                for key, value in outputs.get("scalar_stats", {}).items():
                    record[key] = float(value)

                if global_step % self.cfg.train.log_every == 0 or global_step == total_steps:
                    self.logger.log(record)
                history.append(record)

            val_metrics = evaluate_loader(self.model, val_loader, self.stage, self.device)
            val_record = {
                "step": float(global_step),
                "epoch": float(epoch + 1),
                "val_loss": float(val_metrics["loss"]),
                "val_accuracy": float(val_metrics["accuracy"]),
            }
            for key, value in val_metrics.items():
                if key not in {"loss", "accuracy"}:
                    val_record[f"val_{key}"] = float(value)
            self.logger.log(val_record)
            history.append(val_record)

            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = float(val_metrics["loss"])
                save_checkpoint(
                    Path(self.cfg.output_dir) / self.cfg.train.checkpoint_dir / "best.pt",
                    {
                        "model_state": self.model.state_dict(),
                        "config": self.cfg.to_dict(),
                        "epoch": epoch + 1,
                        "step": global_step,
                        "stage": self.stage,
                    },
                )

        return {
            "history": history,
            "best_val_loss": self.best_val_loss,
        }


def run_experiment(cfg: ExperimentConfig) -> Dict[str, object]:
    set_seed(cfg.seed)
    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    trainer = Trainer(HubRouteEncoder(cfg.model), cfg)
    result = trainer.fit(train_loader, val_loader)
    result["test"] = evaluate_loader(trainer.model, test_loader, trainer.stage, trainer.device)
    return result


def run_stage_schedule(cfg: ExperimentConfig) -> Dict[str, Dict[str, object]]:
    set_seed(cfg.seed)
    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    results: Dict[str, Dict[str, object]] = {}
    checkpoint_state = None
    for stage in ["local_only", "gateways", "full"]:
        stage_cfg = replace(cfg, train=replace(cfg.train, stage=stage))
        trainer = Trainer(HubRouteEncoder(stage_cfg.model), stage_cfg)
        if checkpoint_state is not None:
            trainer.model.load_state_dict(checkpoint_state, strict=False)
        stage_result = trainer.fit(train_loader, val_loader)
        stage_result["test"] = evaluate_loader(trainer.model, test_loader, trainer.stage, trainer.device)
        results[stage] = stage_result
        checkpoint_state = trainer.model.state_dict()
    return results


def run_dense_baseline(cfg: ExperimentConfig) -> Dict[str, object]:
    set_seed(cfg.seed)
    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    trainer = Trainer(DenseReferenceEncoder(cfg.model), cfg)
    result = trainer.fit(train_loader, val_loader)
    result["test"] = evaluate_loader(trainer.model, test_loader, trainer.stage, trainer.device)
    return result
