"""Low-overhead residual inference for both direct shots and SF candidates."""
from __future__ import annotations

import numpy as np
import torch

from ..iterative import IterativeDecoder, IterativeResult


class LeanIterativeDecoder(IterativeDecoder):
    """Keep active-set updates on device and use whole batches when possible."""

    def _propose(self, syndromes: torch.Tensor, keep_logits: bool):
        batch = self.batch_size or self.model.max_batch()
        n = syndromes.shape[0]
        if not 0 < n <= batch:
            return super()._propose(syndromes, keep_logits)

        logits = self.forward(syndromes).float()
        if self.temperature > 0:
            probability = torch.sigmoid(logits / self.temperature)
            proposal = self._uniform(probability.shape, syndromes.device) < probability
        else:
            proposal = logits > 0
        self.forward_count += n
        return proposal.to(torch.uint8), logits if keep_logits else None

    def _decode(self, syndromes, record: bool) -> IterativeResult:
        device = self.model.device
        if not torch.is_tensor(syndromes):
            syndromes = torch.from_numpy(np.ascontiguousarray(syndromes, dtype=np.uint8))
        residual = syndromes.to(device=device, dtype=torch.uint8).clone()
        shots = residual.shape[0]
        shape = (shots, self.model.dem.num_faults)
        check = self.check_operator()
        corrections = torch.zeros(shape, dtype=torch.uint8, device=device)
        iterations = torch.zeros(shots, dtype=torch.int64, device=device)
        first_logits = torch.full(shape, float("-inf"), device=device) if record else None
        late_flips = torch.zeros_like(corrections) if record else None

        # uint8 any() returns a uint8 mask. nonzero() gives the active row
        # indices and its length gives the active count in the same host read.
        active = residual.any(dim=1)
        for turn in range(self.max_iterations):
            indices = active.nonzero(as_tuple=False).squeeze(1)
            if indices.numel() == 0:
                break
            whole_batch = indices.numel() == shots
            batch_residual = residual if whole_batch else residual[indices]
            proposal, logits = self._propose(batch_residual, keep_logits=record and turn == 0)
            batch_residual.bitwise_xor_(check(proposal))
            if whole_batch:
                corrections.bitwise_xor_(proposal)
                iterations.fill_(turn + 1)
                if record and turn == 0:
                    first_logits.copy_(logits)
                elif record:
                    late_flips.add_(proposal)
            else:
                residual[indices] = batch_residual
                corrections[indices] ^= proposal
                iterations[indices] = turn + 1
                if record and turn == 0:
                    first_logits[indices] = logits
                elif record:
                    late_flips[indices] += proposal
            active = residual.any(dim=1)
        return IterativeResult(corrections, ~active.bool(), iterations, first_logits, late_flips)
