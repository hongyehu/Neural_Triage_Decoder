"""Iterative decoding with a one-shot NeuralMP network (paper, Methods C).

One network evaluation proposes a correction; applying it leaves a (hopefully
sparser) residual syndrome, which is fed back to the *same* network. For outer
iteration ``t = 1 .. K``:

    z^(t)  = NeuralMP(s^(t-1))
    e^(t)  ~ Bernoulli(sigmoid(z^(t) / T))       (threshold z > 0 when T = 0)
    s^(t)  = s^(t-1) XOR H e^(t)

The output is the accumulated correction ``e = XOR_t e^(t)``. A shot leaves the
loop as soon as its residual syndrome vanishes, so most shots cost a single
network evaluation. No separate training stage is needed for the iterative mode.

With ``record=True`` the decoder also returns the quantities the diversification
stage uses to decide where to search: the first-iteration logits and how often
each fault was toggled in the later iterations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

from .neuralmp import NeuralMP


class GF2Operator:
    """A fixed sparse binary matrix applied to batches of bit vectors on a torch device."""

    def __init__(self, matrix: sp.spmatrix, device):
        coo = sp.coo_matrix(matrix)
        self.shape = coo.shape
        self.device = torch.device(device)
        rows = torch.from_numpy(coo.row.astype(np.int64))
        cols = torch.from_numpy(coo.col.astype(np.int64))
        if self.device.type == "mps":      # no sparse kernels on MPS
            self._rows, self._cols, self._csr = rows.to(self.device), cols.to(self.device), None
        else:
            values = torch.ones(coo.nnz, dtype=torch.float32)
            csr = torch.sparse_coo_tensor(torch.stack([rows, cols]), values, self.shape)
            self._csr = csr.coalesce().to_sparse_csr().to(self.device)

    def __call__(self, bits: torch.Tensor) -> torch.Tensor:
        """``(M @ bits.T).T mod 2`` for ``bits`` of shape ``(B, cols)``; returns uint8 ``(B, rows)``."""
        if self._csr is None:
            out = torch.zeros(bits.shape[0], self.shape[0], dtype=torch.int32, device=bits.device)
            out.index_add_(1, self._rows, bits[:, self._cols].to(torch.int32))
            return (out & 1).to(torch.uint8)
        # entries are small non-negative integers, exact in float32
        counts = torch.sparse.mm(self._csr, bits.to(torch.float32).T).T
        return (counts.round().to(torch.int64) & 1).to(torch.uint8)


@dataclass
class IterativeResult:
    """Output of :meth:`IterativeDecoder.decode` (tensors on the model's device)."""

    corrections: torch.Tensor                 # (B, F) uint8  accumulated correction
    converged: torch.Tensor                   # (B,) bool     residual syndrome is zero
    iterations: torch.Tensor                  # (B,) int64    network evaluations used
    first_logits: torch.Tensor | None = None  # (B, F) float32, -inf for shots that never ran
    late_flips: torch.Tensor | None = None    # (B, F) uint8  number of iterations t >= 2 that toggled f


class IterativeDecoder:
    """Iterative decoding loop around a :class:`~triage.neuralmp.NeuralMP` network.

    max_iterations : ``K``, maximum number of network evaluations per shot (paper: 4).
    temperature : sampling temperature ``T`` (paper: 1); ``0`` means hard thresholding.
    seed : seed of the sampling generator.
    batch_size : shots per network evaluation (default: chosen from the model size).
    """

    def __init__(self, model: NeuralMP, *, max_iterations: int = 4, temperature: float = 1.0,
                 seed: int | None = None, batch_size: int | None = None):
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.model = model
        self.forward = model
        self.max_iterations = int(max_iterations)
        self.temperature = float(temperature)
        self.batch_size = batch_size
        self.seed = seed
        self.forward_count = 0      # total number of single-shot network evaluations
        self._generator = None
        self._check = None

    # -- helpers ----------------------------------------------------------------
    def check_operator(self) -> GF2Operator:
        dev = self.model.device
        if self._check is None or self._check.device != dev:
            self._check = GF2Operator(self.model.dem.H, dev)
        return self._check

    def _uniform(self, shape, device) -> torch.Tensor:
        if self._generator is None or self._generator.device != device:
            try:
                self._generator = torch.Generator(device=device)
            except RuntimeError:        # backend without device generators
                self._generator = torch.Generator()
            seed = self.seed if self.seed is not None else int(np.random.SeedSequence().entropy % (2 ** 62))
            self._generator.manual_seed(int(seed))
        gen = self._generator
        if gen.device == device:
            return torch.rand(shape, generator=gen, device=device)
        return torch.rand(shape, generator=gen).to(device)

    def _propose(self, syndromes: torch.Tensor, keep_logits: bool):
        n, dev = syndromes.shape[0], syndromes.device
        batch = self.batch_size or self.model.max_batch()
        proposal = torch.empty(n, self.model.dem.num_faults, dtype=torch.uint8, device=dev)
        logits = torch.empty(n, self.model.dem.num_faults, dtype=torch.float32, device=dev) if keep_logits else None
        for lo in range(0, n, batch):
            z = self.forward(syndromes[lo:lo + batch]).float()
            if self.temperature > 0:
                prob = torch.sigmoid(z / self.temperature)
                proposal[lo:lo + batch] = self._uniform(prob.shape, dev) < prob
            else:
                proposal[lo:lo + batch] = z > 0
            if keep_logits:
                logits[lo:lo + batch] = z
        self.forward_count += n
        return proposal, logits

    # -- main loop --------------------------------------------------------------
    @torch.no_grad()
    def decode(self, syndromes, *, record: bool = False) -> IterativeResult:
        model = self.model
        was_training = model.training
        model.eval()
        try:
            return self._decode(syndromes, record)
        finally:
            model.train(was_training)

    def _decode(self, syndromes, record: bool) -> IterativeResult:
        dev = self.model.device
        if not torch.is_tensor(syndromes):
            syndromes = torch.from_numpy(np.ascontiguousarray(syndromes, dtype=np.uint8))
        syn = syndromes.to(device=dev, dtype=torch.uint8).clone()
        B, F = syn.shape[0], self.model.dem.num_faults
        check = self.check_operator()
        cum = torch.zeros(B, F, dtype=torch.uint8, device=dev)
        iterations = torch.zeros(B, dtype=torch.int64, device=dev)
        first_logits = torch.full((B, F), float("-inf"), device=dev) if record else None
        late_flips = torch.zeros(B, F, dtype=torch.uint8, device=dev) if record else None
        for t in range(self.max_iterations):
            idx = syn.bool().any(dim=1).nonzero(as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                break
            proposal, logits = self._propose(syn[idx], keep_logits=record and t == 0)
            cum[idx] ^= proposal
            syn[idx] ^= check(proposal)
            iterations[idx] += 1
            if record:
                if t == 0:
                    first_logits[idx] = logits
                else:
                    late_flips[idx] += proposal
        # note: .any() on a uint8 tensor returns uint8, so convert to bool before negating
        return IterativeResult(cum, ~syn.bool().any(dim=1), iterations, first_logits, late_flips)
