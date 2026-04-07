from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from ..torcha.base_model import baseModel


class baseMetric:
    def __init__(self, epochTrigger=1):
        self.epochTrigger = epochTrigger

    def eval(self, currentEpoch: int, model: "baseModel", listMolecules: Optional[List] = None,
             isFinalEpoch: bool = False):
        if listMolecules is None:
            listMolecules = []
        if (currentEpoch % self.epochTrigger) != 0:
            return None
        else:
            return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model: "baseModel", listMolecules: Optional[List] = None):
        raise NotImplementedError

    def name(self):
        raise NotImplementedError
