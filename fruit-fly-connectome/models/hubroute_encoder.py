from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from models.gateways import GatewaySummarizer
from models.hub_graph import HubGraphRouting
from models.local_attention import LocalBlockSelfAttention
from utils.config import HubRouteConfig
from utils.graph_stats import summarize_graph
from utils.logging import summarize_hub_usage, summarize_tensor_norms
from utils.masks import zero_padded_positions


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _normalize_stage(stage: str) -> str:
    if stage == "hub_route":
        return "full"
    return stage


class HubRouteEncoderLayer(nn.Module):
    def __init__(self, cfg: HubRouteConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.local_norm = nn.LayerNorm(cfg.d_model)
        self.local_attn = LocalBlockSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.module_size)
        self.gateway_norm = nn.LayerNorm(cfg.d_model)
        self.broadcast_norm = nn.LayerNorm(cfg.d_model)
        self.ffn_norm = nn.LayerNorm(cfg.d_model)
        self.gateway_builder = GatewaySummarizer(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            module_size=cfg.module_size,
            gateways_per_module=cfg.gateways_per_module,
        )
        self.hub_router = HubGraphRouting(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            n_hubs=cfg.n_hubs,
            n_rich_hubs=cfg.n_rich_hubs,
            n_communities=cfg.n_hub_communities,
            hub_rounds=cfg.hub_rounds,
            graph_seed=cfg.graph_seed,
            variant=cfg.hub_graph_variant,
        )
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None,
        stage: str,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor | float]]:
        stage = _normalize_stage(stage)
        diagnostics: Dict[str, torch.Tensor | float] = {}

        local_delta, local_diag = self.local_attn(self.local_norm(x), padding_mask=padding_mask, need_weights=need_weights)
        x = x + local_delta
        diagnostics.update(local_diag)

        use_gateways = self.cfg.use_gateways and stage in {"gateways", "hubs", "full"}
        use_hubs = self.cfg.use_hubs and stage in {"hubs", "full"}

        gateways = None
        hubs = None
        if use_gateways:
            gateways, gateway_diag = self.gateway_builder.summarize(
                self.gateway_norm(x),
                padding_mask=padding_mask,
                need_weights=need_weights,
            )
            diagnostics.update(gateway_diag)

        if use_hubs and gateways is not None:
            gateways, hubs, hub_diag = self.hub_router(gateways, need_weights=need_weights)
            diagnostics.update(hub_diag)

        if gateways is not None:
            broadcast_delta, broadcast_diag = self.gateway_builder.broadcast_to_tokens(
                self.broadcast_norm(x),
                gateways,
                padding_mask=padding_mask,
                need_weights=need_weights,
            )
            x = x + broadcast_delta
            diagnostics.update(broadcast_diag)

        x = x + self.ffn(self.ffn_norm(x))
        x = zero_padded_positions(x, padding_mask)

        if gateways is not None:
            diagnostics.update(summarize_tensor_norms("gateway", gateways))
        if hubs is not None:
            diagnostics["hub_states"] = hubs
            diagnostics.update(summarize_tensor_norms("hub", hubs))
            diagnostics.update(summarize_hub_usage(diagnostics.get("upload_attn_weights")))
            diagnostics.update(summarize_graph(self.hub_router.hub_allow_mask, top_k=self.cfg.n_rich_hubs))
        return x, diagnostics


class HubRouteEncoder(nn.Module):
    def __init__(self, cfg: HubRouteConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        self.pos_embed = nn.Embedding(cfg.max_position_embeddings, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([HubRouteEncoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.classifier = nn.Linear(cfg.d_model, cfg.n_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        stage: str = "full",
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor | Dict[str, float]]:
        batch, seq_len = input_ids.shape
        device = input_ids.device
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, -1)
        x = self.token_embed(input_ids) + self.pos_embed(positions)
        x = self.dropout(x)
        x = zero_padded_positions(x, padding_mask)

        layer_diags = []
        last_hubs = None
        for layer in self.layers:
            x, layer_diag = layer(x, padding_mask=padding_mask, stage=stage, need_weights=need_weights)
            last_hubs = layer_diag.get("hub_states")
            layer_diags.append(layer_diag)

        x = self.final_norm(x)
        cls_state = x[:, 0]
        logits = self.classifier(cls_state)

        scalar_stats: Dict[str, float] = {}
        if layer_diags:
            last_diag = layer_diags[-1]
            for key, value in last_diag.items():
                if isinstance(value, (float, int)):
                    scalar_stats[key] = float(value)

        return {
            "logits": logits,
            "hidden_states": x,
            "token_states": x,
            "hub_states": last_hubs,
            "diagnostics": layer_diags[-1] if layer_diags else {},
            "scalar_stats": scalar_stats,
        }
