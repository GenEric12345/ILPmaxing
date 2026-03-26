from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.hubroute_encoder import HubRouteEncoder
from utils.config import HubRouteConfig


class ShapeTests(unittest.TestCase):
    def test_encoder_shapes(self) -> None:
        cfg = HubRouteConfig(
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
        )
        model = HubRouteEncoder(cfg)
        input_ids = torch.randint(0, cfg.vocab_size, (2, 64))
        padding_mask = torch.zeros(2, 64, dtype=torch.bool)
        outputs = model(input_ids, padding_mask=padding_mask, stage="full", need_weights=True)
        self.assertEqual(outputs["logits"].shape, (2, cfg.n_classes))
        self.assertEqual(outputs["hidden_states"].shape, (2, 64, cfg.d_model))
        self.assertIsNotNone(outputs["hub_states"])
        self.assertEqual(outputs["hub_states"].shape, (2, cfg.n_hubs, cfg.d_model))


if __name__ == "__main__":
    unittest.main()
