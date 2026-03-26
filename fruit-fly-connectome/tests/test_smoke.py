from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synthetic import build_dataloaders
from models.hubroute_encoder import HubRouteEncoder
from train.losses import compute_loss
from utils.config import ExperimentConfig, EvalConfig, HubRouteConfig, SyntheticDataConfig, TrainerConfig
from utils.seed import set_seed


class SmokeTests(unittest.TestCase):
    def test_ten_steps_without_nans(self) -> None:
        cfg = ExperimentConfig(
            seed=11,
            output_dir=str(ROOT / "runs" / "smoke"),
            model=HubRouteConfig(
                vocab_size=256,
                n_classes=8,
                d_model=64,
                n_layers=2,
                n_heads=4,
                d_ff=128,
                max_position_embeddings=256,
                seq_len=128,
                module_size=16,
                gateways_per_module=2,
                n_hubs=8,
                n_rich_hubs=4,
                n_hub_communities=4,
                hub_rounds=1,
            ),
            data=SyntheticDataConfig(
                train_examples=32,
                val_examples=16,
                test_examples=16,
                min_seq_len=64,
                max_seq_len=128,
                module_size=16,
                n_classes=8,
                noise_vocab_size=32,
                seed=11,
                local_signal_tokens_per_class=4,
            ),
            train=TrainerConfig(
                batch_size=4,
                epochs=1,
                lr=3e-4,
                weight_decay=0.01,
                warmup_ratio=0.1,
                grad_clip=1.0,
                stage="full",
                mixed_precision=False,
                device="cpu",
                log_every=10,
            ),
            eval=EvalConfig(batch_size=4),
        )
        set_seed(cfg.seed)
        model = HubRouteEncoder(cfg.model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
        train_loader, _, _ = build_dataloaders(cfg)
        iterator = itertools.cycle(train_loader)

        for _ in range(10):
            batch = next(iterator)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["input_ids"], padding_mask=batch["padding_mask"], stage="full", need_weights=False)
            loss, _ = compute_loss(outputs, batch["labels"], cfg.train)
            self.assertTrue(math.isfinite(loss.item()))
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    unittest.main()
