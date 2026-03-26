"""
Operator registry: maps operator index -> operator instance.

The agent's policy outputs a discrete operator type index.
This registry translates that to the correct operator.
"""

from __future__ import annotations
from typing import Dict, List

from .base import BaseOperator
from .bound_tighten import BoundTighteningOperator
from .cover_cut import CoverCutOperator
from .coeff_strengthen import CoeffStrengthOperator
from .constraint_agg import ConstraintAggOperator


class OperatorRegistry:
    def __init__(self, operators: List[BaseOperator]):
        self.operators = operators
        self._name_map: Dict[str, BaseOperator] = {op.name: op for op in operators}

    def __len__(self) -> int:
        return len(self.operators)

    def __getitem__(self, idx: int) -> BaseOperator:
        return self.operators[idx]

    def get_by_name(self, name: str) -> BaseOperator:
        return self._name_map[name]

    @property
    def names(self) -> List[str]:
        return [op.name for op in self.operators]


def build_default_registry() -> OperatorRegistry:
    """Build the standard 4-operator registry used in experiments."""
    return OperatorRegistry([
        BoundTighteningOperator(),   # idx 0
        CoverCutOperator(),          # idx 1
        CoeffStrengthOperator(),     # idx 2
        ConstraintAggOperator(),     # idx 3
    ])
