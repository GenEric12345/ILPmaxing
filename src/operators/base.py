"""
Base class for reformulation operators.

Each operator takes an ILPInstance and a parameterized action
(variable indices, constraint indices) and returns a modified ILPInstance.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..data.ilp_instance import ILPInstance


@dataclass
class OperatorAction:
    """
    Parameterized action for a reformulation operator.

    var_indices:    selected variable indices (meaning depends on operator)
    con_indices:    selected constraint indices (meaning depends on operator)
    """
    var_indices: List[int]
    con_indices: List[int]


@dataclass
class OperatorResult:
    """
    Result of applying an operator.

    success:        whether the operator changed something
    ilp:            the (possibly modified) ILP instance
    description:    human-readable description of what was done
    """
    success: bool
    ilp: ILPInstance
    description: str = ""


class BaseOperator(ABC):
    """Abstract base for all reformulation operators."""

    name: str = "base"

    @abstractmethod
    def apply(self, ilp: ILPInstance, action: OperatorAction) -> OperatorResult:
        """
        Apply the operator to ilp using the given action.
        Must NOT modify ilp in place — return a new ILPInstance via ilp.copy().
        """
        ...

    def is_applicable(self, ilp: ILPInstance, action: OperatorAction) -> bool:
        """Quick check if the action is valid for this operator."""
        return True

    @property
    def requires_vars(self) -> int:
        """Minimum number of variable indices required by this operator."""
        return 0

    @property
    def requires_cons(self) -> int:
        """Minimum number of constraint indices required by this operator."""
        return 0

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
