from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from utils.config import HubRouteConfig


class DenseReferenceEncoder(nn.Module):
    def __init__(self, cfg: HubRouteConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        self.position_embedding = nn.Embedding(cfg.max_position_embeddings, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.classifier = nn.Linear(cfg.d_model, cfg.n_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        stage: str = "full",
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del stage, need_weights
        batch, seq_len = input_ids.shape
        device = input_ids.device
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, -1)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        cls_state = x[:, 0]
        return {
            "logits": self.classifier(cls_state),
            "hidden_states": x,
            "token_states": x,
            "scalar_stats": {},
        }
