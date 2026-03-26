from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from utils.masks import masked_softmax


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _reshape(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = tensor.shape
        return tensor.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def _broadcast_mask(
        self,
        mask: Optional[torch.Tensor],
        batch_size: int,
        q_len: int,
        k_len: int,
    ) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        mask = mask.to(torch.bool)
        if mask.dim() == 2:
            return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, q_len, k_len)
        if mask.dim() == 3:
            return mask.unsqueeze(1).expand(batch_size, 1, q_len, k_len)
        if mask.dim() == 4:
            return mask.expand(batch_size, mask.size(1), q_len, k_len)
        raise ValueError("Unsupported mask rank")

    def _broadcast_bias(
        self,
        bias: Optional[torch.Tensor],
        batch_size: int,
        q_len: int,
        k_len: int,
    ) -> Optional[torch.Tensor]:
        if bias is None:
            return None
        if bias.dim() == 2:
            return bias.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, q_len, k_len)
        if bias.dim() == 3:
            return bias.unsqueeze(1).expand(batch_size, 1, q_len, k_len)
        if bias.dim() == 4:
            return bias.expand(batch_size, bias.size(1), q_len, k_len)
        raise ValueError("Unsupported bias rank")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, q_len, _ = query.shape
        k_len = key.size(1)

        q = self._reshape(self.q_proj(query))
        k = self._reshape(self.k_proj(key))
        v = self._reshape(self.v_proj(value))

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        combined_mask = self._broadcast_mask(mask, batch_size, q_len, k_len)
        if key_padding_mask is not None:
            key_mask = key_padding_mask[:, None, None, :].to(torch.bool)
            combined_mask = key_mask if combined_mask is None else combined_mask & key_mask
        if query_padding_mask is not None:
            query_mask = query_padding_mask[:, None, :, None].to(torch.bool)
            combined_mask = query_mask if combined_mask is None else combined_mask & query_mask

        bias = self._broadcast_bias(attn_bias, batch_size, q_len, k_len)
        if bias is not None:
            scores = scores + bias

        probs = masked_softmax(scores, combined_mask, dim=-1)
        probs = self.dropout(probs)
        attended = torch.matmul(probs, v)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        output = self.out_proj(attended)
        if query_padding_mask is not None:
            output = output * query_padding_mask.unsqueeze(-1).to(output.dtype)
            probs = probs * query_padding_mask[:, None, :, None].to(probs.dtype)
        mean_weights = probs.mean(dim=1) if need_weights else None
        return output, mean_weights


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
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
