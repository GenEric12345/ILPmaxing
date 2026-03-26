from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def round_up_to_multiple(value: int, multiple: int) -> int:
    if value % multiple == 0:
        return value
    return value + multiple - (value % multiple)


def pad_sequence_to_multiple(x: torch.Tensor, multiple: int, value: float = 0.0) -> torch.Tensor:
    seq_len = x.shape[1]
    padded = round_up_to_multiple(seq_len, multiple)
    if padded == seq_len:
        return x
    pad = padded - seq_len
    if x.dim() == 2:
        return F.pad(x, (0, pad), value=value)
    return F.pad(x, (0, 0, 0, pad), value=value)


def reshape_to_modules(x: torch.Tensor, module_size: int) -> torch.Tensor:
    batch, seq_len = x.shape[:2]
    if seq_len % module_size != 0:
        raise ValueError(f"Sequence length {seq_len} is not divisible by module size {module_size}")
    n_modules = seq_len // module_size
    trailing = x.shape[2:]
    return x.reshape(batch, n_modules, module_size, *trailing)


def merge_modules(x_mod: torch.Tensor) -> torch.Tensor:
    batch, n_modules, module_size = x_mod.shape[:3]
    trailing = x_mod.shape[3:]
    return x_mod.reshape(batch, n_modules * module_size, *trailing)


def reshape_padding_mask(padding_mask: torch.Tensor | None, module_size: int) -> torch.Tensor | None:
    if padding_mask is None:
        return None
    return reshape_to_modules(padding_mask, module_size)


def make_safe_key_padding_mask(key_padding_mask: torch.Tensor | None) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
    if key_padding_mask is None:
        return None, None
    safe_mask = key_padding_mask.clone()
    empty_rows = safe_mask.all(dim=-1)
    if empty_rows.any():
        safe_mask[empty_rows, 0] = False
    return safe_mask, empty_rows


def zero_padded_positions(x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
    if padding_mask is None:
        return x
    return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)


def module_valid_mask(padding_mask: torch.Tensor | None, module_size: int) -> torch.Tensor | None:
    if padding_mask is None:
        return None
    mask = reshape_padding_mask(padding_mask, module_size)
    return (~mask).any(dim=-1)

