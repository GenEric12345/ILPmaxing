"""
PyTorch Dataset wrapper for ILP instances with precomputed LP statistics.
"""

from __future__ import annotations
import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .ilp_instance import ILPInstance
from .graph import ilp_to_graph
from ..rewards.lp_gap import compute_lp_relaxation


class ILPDataset(Dataset):
    """
    Dataset of ILPInstances with precomputed LP bounds.

    Each item is a dict:
      graph:        output of ilp_to_graph(instance)
      lp_obj:       LP relaxation objective value
      instance:     the ILPInstance object
      label:        best heuristic operator index (for supervised pretraining)
                    -1 if not available
    """

    def __init__(
        self,
        instances: List[ILPInstance],
        labels: Optional[List[int]] = None,
        precompute_lp: bool = True,
    ):
        self.instances = instances
        self.labels = labels if labels is not None else [-1] * len(instances)
        self.lp_objs: List[Optional[float]] = []

        if precompute_lp:
            print(f"Precomputing LP relaxations for {len(instances)} instances...")
            for inst in instances:
                result = compute_lp_relaxation(inst)
                self.lp_objs.append(result.obj if result.feasible else None)
        else:
            self.lp_objs = [None] * len(instances)

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> dict:
        inst = self.instances[idx]
        graph = ilp_to_graph(inst)
        return {
            "graph": graph,
            "lp_obj": self.lp_objs[idx],
            "instance": inst,
            "label": self.labels[idx],
        }

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "ILPDataset":
        with open(path, "rb") as f:
            return pickle.load(f)


def collate_fn(batch: list) -> list:
    """
    Custom collate: returns list of items (no padding needed —
    the GNN handles variable-size graphs individually or with batching logic).
    """
    return batch
