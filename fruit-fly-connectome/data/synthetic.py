from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from utils.config import ExperimentConfig, SyntheticDataConfig
from utils.masks import round_up_to_multiple


QUERY_BASE = 2
MODULE_BASE = 66
LABEL_EVIDENCE_BASE = 130


@dataclass
class Example:
    input_ids: torch.Tensor
    label: int
    target_module: int
    seq_len: int


class LongRangeRetrievalDataset(Dataset):
    """
    Synthetic task with strong local structure and rare long-range coordination:

    - token 0 is a CLS token
    - token 1 encodes which distant module should be queried
    - each module begins with a module-id marker
    - the class of that module is expressed by multiple local evidence tokens
    - the label is the class stored in the queried module
    """

    def __init__(
        self,
        num_examples: int,
        min_seq_len: int,
        max_seq_len: int,
        module_size: int,
        n_classes: int,
        noise_vocab_size: int,
        local_signal_tokens_per_class: int,
        seed: int,
        pad_token_id: int = 0,
        cls_token_id: int = 1,
    ) -> None:
        self.num_examples = num_examples
        self.min_seq_len = min_seq_len
        self.max_seq_len = max_seq_len
        self.module_size = module_size
        self.n_classes = n_classes
        self.noise_vocab_size = noise_vocab_size
        self.local_signal_tokens_per_class = local_signal_tokens_per_class
        self.seed = seed
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id

    def __len__(self) -> int:
        return self.num_examples

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.seed + index)
        min_len = round_up_to_multiple(self.min_seq_len, self.module_size)
        max_len = round_up_to_multiple(self.max_seq_len, self.module_size)
        n_modules = int(
            torch.randint(
                min_len // self.module_size,
                max_len // self.module_size + 1,
                (1,),
                generator=generator,
            ).item()
        )
        seq_len = n_modules * self.module_size
        target_module = int(torch.randint(1, n_modules, (1,), generator=generator).item()) if n_modules > 1 else 0
        target_label = int(torch.randint(0, self.n_classes, (1,), generator=generator).item())

        noise = torch.randint(
            LABEL_EVIDENCE_BASE + self.n_classes * self.local_signal_tokens_per_class,
            LABEL_EVIDENCE_BASE + self.n_classes * self.local_signal_tokens_per_class + self.noise_vocab_size,
            (seq_len,),
            generator=generator,
        )
        tokens = noise.clone()
        tokens[0] = self.cls_token_id
        if seq_len > 1:
            tokens[1] = QUERY_BASE + target_module

        for module_idx in range(n_modules):
            start = module_idx * self.module_size
            marker_pos = start if module_idx > 0 else min(start + 2, seq_len - 2)
            label_start = min(marker_pos + 1, seq_len - 1)
            tokens[marker_pos] = MODULE_BASE + module_idx

            label = target_label if module_idx == target_module else int(
                torch.randint(0, self.n_classes, (1,), generator=generator).item()
            )
            signal_base = LABEL_EVIDENCE_BASE + label * self.local_signal_tokens_per_class
            usable = max(self.module_size - (label_start - start) - 1, 1)
            signal_count = min(self.local_signal_tokens_per_class, usable)
            for offset in range(signal_count):
                pos = min(label_start + offset, start + self.module_size - 1, seq_len - 1)
                tokens[pos] = signal_base + offset

        return {
            "input_ids": tokens,
            "labels": torch.tensor(target_label, dtype=torch.long),
            "target_module": torch.tensor(target_module, dtype=torch.long),
            "seq_len": torch.tensor(seq_len, dtype=torch.long),
        }


class LongRangeCollator:
    def __init__(self, pad_token_id: int, module_size: int) -> None:
        self.pad_token_id = pad_token_id
        self.module_size = module_size

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(int(item["seq_len"].item()) for item in batch)
        padded_len = round_up_to_multiple(max_len, self.module_size)
        input_ids = []
        padding_mask = []
        labels = []
        target_modules = []

        for item in batch:
            tokens = item["input_ids"]
            padded = torch.full((padded_len,), self.pad_token_id, dtype=torch.long)
            padded[: tokens.shape[0]] = tokens
            mask = torch.ones(padded_len, dtype=torch.bool)
            mask[: tokens.shape[0]] = False

            input_ids.append(padded)
            padding_mask.append(mask)
            labels.append(item["labels"])
            target_modules.append(item["target_module"])

        return {
            "input_ids": torch.stack(input_ids, dim=0),
            "padding_mask": torch.stack(padding_mask, dim=0),
            "labels": torch.stack(labels, dim=0),
            "target_module": torch.stack(target_modules, dim=0),
        }


def _make_dataset(cfg: SyntheticDataConfig, num_examples: int, seed_offset: int) -> LongRangeRetrievalDataset:
    return LongRangeRetrievalDataset(
        num_examples=num_examples,
        min_seq_len=cfg.min_seq_len,
        max_seq_len=cfg.max_seq_len,
        module_size=cfg.module_size,
        n_classes=cfg.n_classes,
        noise_vocab_size=cfg.noise_vocab_size,
        local_signal_tokens_per_class=cfg.local_signal_tokens_per_class,
        seed=cfg.seed + seed_offset,
        pad_token_id=cfg.pad_token_id,
        cls_token_id=cfg.cls_token_id,
    )


def build_dataloaders(cfg: ExperimentConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    collator = LongRangeCollator(
        pad_token_id=cfg.data.pad_token_id,
        module_size=cfg.data.module_size,
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        _make_dataset(cfg.data, cfg.data.train_examples, seed_offset=0),
        batch_size=cfg.train.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        _make_dataset(cfg.data, cfg.data.val_examples, seed_offset=10_000),
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        _make_dataset(cfg.data, cfg.data.test_examples, seed_offset=20_000),
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    return train_loader, val_loader, test_loader
