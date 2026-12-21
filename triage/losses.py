"""Training objective of NeuralMP (paper, Methods B).

Three terms, all computed from the per-fault logits ``z`` (``p_f = sigmoid(z_f)``):

``fault``
    Binary cross-entropy between ``p_f`` and the sampled faults, with the rare
    positive class up-weighted by ``pos_weight``. Degenerate errors make this
    target ambiguous, which is why the two parity terms below are needed.

``logical``
    For every logical observable ``k`` the soft parity of its support,
    ``P_k = (1 - prod_{f in L_k} (1 - 2 p_f)) / 2``, is matched to the true
    logical flip by cross-entropy. This is insensitive to which representative of
    an error class the network picks.

``syndrome``
    Soft syndrome consistency, ``mean_d [1 - (-1)^{s_d} prod_{f in d} (1 - 2 p_f)]``.
    It vanishes exactly when the predicted faults reproduce every detector.

Products are evaluated as sign-parity times ``exp(sum of log-magnitudes)`` using
``1 - 2 sigmoid(z) = -tanh(z / 2)``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .dem import DetectorErrorModel


def soft_parity(z: torch.Tensor, row_idx: torch.Tensor, col_idx: torch.Tensor,
                num_rows: int, eps: float = 1e-6) -> torch.Tensor:
    """``prod_{f in row} (1 - 2 sigmoid(z_f))`` for every row of a sparse matrix; ``(B, rows)``."""
    t = -torch.tanh(z / 2.0)
    log_mag = torch.log(t.abs().clamp_min(eps))
    negative = (t < 0).to(z.dtype)
    B = z.shape[0]
    log_prod = torch.zeros(B, num_rows, device=z.device, dtype=z.dtype)
    parity = torch.zeros(B, num_rows, device=z.device, dtype=z.dtype)
    log_prod.index_add_(1, row_idx, log_mag[:, col_idx])
    parity.index_add_(1, row_idx, negative[:, col_idx])
    return (1.0 - 2.0 * torch.remainder(parity, 2.0)) * torch.exp(log_prod)


class TriageLoss(nn.Module):
    """``fault_weight * fault + logical_weight * logical + syndrome_weight * syndrome``."""

    def __init__(self, dem: DetectorErrorModel, *, pos_weight: float = 8.0, fault_weight: float = 1.0,
                 logical_weight: float = 1.0, syndrome_weight: float = 1.0, eps: float = 1e-6):
        super().__init__()
        H, L = dem.H.tocoo(), dem.L.tocoo()
        for name, arr in (("h_row", H.row), ("h_col", H.col), ("l_row", L.row), ("l_col", L.col)):
            self.register_buffer(name, torch.from_numpy(arr.astype(np.int64)), persistent=False)
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        self.pos_weight = float(pos_weight)
        self.weights = {"fault": float(fault_weight), "logical": float(logical_weight),
                        "syndrome": float(syndrome_weight)}
        self.eps = eps

    def forward(self, logits: torch.Tensor, errors: torch.Tensor, syndromes: torch.Tensor,
                observables: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """All label tensors are float 0/1 on the logits' device. Returns ``(total, terms)``."""
        z = logits.float()
        terms = {}
        if self.weights["fault"]:
            terms["fault"] = F.binary_cross_entropy_with_logits(
                z, errors, pos_weight=torch.tensor(self.pos_weight, device=z.device))
        if self.weights["logical"]:
            prod = soft_parity(z, self.l_row, self.l_col, self.num_observables, self.eps)
            p_flip = (0.5 * (1.0 - prod)).clamp(self.eps, 1.0 - self.eps)
            terms["logical"] = F.binary_cross_entropy(p_flip, observables)
        if self.weights["syndrome"]:
            prod = soft_parity(z, self.h_row, self.h_col, self.num_detectors, self.eps)
            terms["syndrome"] = (1.0 - (1.0 - 2.0 * syndromes) * prod).mean()
        total = sum(self.weights[name] * value for name, value in terms.items())
        return total, {name: float(value.detach()) for name, value in terms.items()}
