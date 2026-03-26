from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from utils.masks import (
    make_safe_key_padding_mask,
    merge_modules,
    reshape_padding_mask,
    reshape_to_modules,
    zero_padded_positions,
)


class GatewaySummarizer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, module_size: int, gateways_per_module: int) -> None:
        super().__init__()
        self.module_size = module_size
        self.gateways_per_module = gateways_per_module
        self.gateway_queries = nn.Parameter(torch.randn(1, gateways_per_module, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.broadcast_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

    def summarize(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch, seq_len, d_model = x.shape
        x_mod = reshape_to_modules(x, self.module_size)
        n_modules = x_mod.shape[1]
        x_flat = x_mod.reshape(batch * n_modules, self.module_size, d_model)

        query = self.gateway_queries.expand(batch * n_modules, -1, -1)
        key_padding = None
        empty_rows = None
        if padding_mask is not None:
            padding_mod = reshape_padding_mask(padding_mask, self.module_size)
            key_padding = padding_mod.reshape(batch * n_modules, self.module_size)
            key_padding, empty_rows = make_safe_key_padding_mask(key_padding)

        gateways, weights = self.attn(
            query,
            x_flat,
            x_flat,
            key_padding_mask=key_padding,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        if empty_rows is not None and empty_rows.any():
            gateways = gateways.masked_fill(empty_rows.view(-1, 1, 1), 0.0)
            if weights is not None:
                weights = weights.masked_fill(empty_rows.view(-1, 1, 1, 1), 0.0)

        gateways = gateways.reshape(batch, n_modules, self.gateways_per_module, d_model)
        diag: Dict[str, torch.Tensor] = {}
        if weights is not None:
            diag["gateway_attn_weights"] = weights.reshape(batch, n_modules, *weights.shape[1:])
        return gateways, diag

    def broadcast_to_tokens(
        self,
        x: torch.Tensor,
        gateways: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch, seq_len, d_model = x.shape
        n_modules = gateways.shape[1]
        x_mod = reshape_to_modules(x, self.module_size).reshape(batch * n_modules, self.module_size, d_model)
        gate_flat = gateways.reshape(batch * n_modules, self.gateways_per_module, d_model)

        key_padding = None
        empty_rows = None
        if padding_mask is not None:
            token_padding = reshape_padding_mask(padding_mask, self.module_size).reshape(batch * n_modules, self.module_size)
            token_padding, empty_rows = make_safe_key_padding_mask(token_padding)
        else:
            token_padding = None

        out, weights = self.broadcast_attn(
            x_mod,
            gate_flat,
            gate_flat,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        if empty_rows is not None and empty_rows.any():
            out = out.masked_fill(empty_rows.view(-1, 1, 1), 0.0)
            if weights is not None:
                weights = weights.masked_fill(empty_rows.view(-1, 1, 1, 1), 0.0)

        out = merge_modules(out.reshape(batch, n_modules, self.module_size, d_model))
        out = zero_padded_positions(out, padding_mask)

        diag: Dict[str, torch.Tensor] = {}
        if weights is not None:
            diag["broadcast_attn_weights"] = weights.reshape(batch, n_modules, *weights.shape[1:])
        return out, diag
