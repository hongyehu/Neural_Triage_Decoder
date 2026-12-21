"""Reduce host synchronization while collecting syndrome-flip results."""
from __future__ import annotations

import numpy as np
import torch

from ..diversification import SyndromeFlipSearch


class LeanSearch(SyndromeFlipSearch):
    """Use the same host copy of valid candidates for scoring and results."""

    def _candidate_rows(self, corrections: torch.Tensor, rows: np.ndarray) -> np.ndarray:
        return super()._candidate_rows(corrections, rows).cpu().numpy()
