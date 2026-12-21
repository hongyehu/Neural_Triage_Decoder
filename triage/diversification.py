"""Diversification: a syndrome-flip search around the iterative decoder (paper, Methods C).

When iterative decoding does not return a trustworthy correction, the decoder is
re-run on perturbed copies of the syndrome. A *hypothesis* is a small set ``t`` of
faults assumed to have occurred; it is tested by decoding the shifted syndrome

    s' = s XOR H t        ->  e'  (iterative decoding)        candidate  e = t XOR e'

A candidate is *valid* iff it reproduces the syndrome, ``H e = s``. Among the valid
candidates the most likely one, i.e. the one of minimum weight
``sum_f e_f log((1 - p_f) / p_f)``, is selected.

Hypotheses are drawn from a small *pool* of suspicious faults per shot. Two
rankings ("signals"), both read off the first decoding attempt, define a pool each:

``low_confidence``
    faults with the smallest first-iteration ``|logit|``: the network is least sure
    about them;
``late_flips``
    faults toggled most often in iterations ``t >= 2``: the decoder keeps changing
    its mind about them.

Ties are broken by smaller ``|logit|`` and then by fault index. For each signal the
hypotheses are every single pool member plus ``num_per_weight`` random subsets of
each size ``2 .. max_weight``.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp
import torch

from .iterative import IterativeDecoder

SIGNALS = ("low_confidence", "late_flips")


@dataclass
class SearchConfig:
    """Parameters of the diversification stage.

    Main search (every shot the stage is triggered on):

    pool : pool size ``P`` per signal.
    max_weight : largest hypothesis size ``W``.
    num_per_weight : ``n``, random subsets per size ``2 .. W`` (size 1: all ``P`` members).
    signals : rankings used to build pools.

    The defaults give ``2 * (48 + 32 + 32) = 224`` hypotheses per shot.

    Fallback search (only for shots that still have no valid candidate):

    fallback_weight, fallback_pool, fallback_num : ``fallback_num`` random subsets of
        size ``fallback_weight`` from the top ``fallback_pool`` of each signal
        (default: ``2 * 192 = 384`` hypotheses). ``fallback_num = 0`` disables it.

    Silent-failure trigger:

    silent_threshold : a shot whose iterative decoding *converged* is searched
        anyway when ``|e| - #{f : z_f > 0} >= silent_threshold``, where ``e`` is the
        returned correction and ``z`` the first-iteration logits. A correction much
        heavier than the network's own first guess indicates a wrong logical class.
        The original correction competes with the candidates and is kept unless a
        candidate has strictly smaller weight. ``None`` disables the trigger.
    """

    pool: int = 48
    max_weight: int = 3
    num_per_weight: int = 32
    signals: tuple[str, ...] = SIGNALS
    fallback_weight: int = 4
    fallback_pool: int = 32
    fallback_num: int = 192
    silent_threshold: int | None = 4
    row_budget: int = 2048      # hypotheses decoded per batch of shots (memory knob only)

    def __post_init__(self):
        self.signals = tuple(self.signals)
        unknown = set(self.signals) - set(SIGNALS)
        if unknown or not self.signals:
            raise ValueError(f"signals must be a non-empty subset of {SIGNALS}")
        if self.pool < 1 or self.max_weight < 1 or self.num_per_weight < 0:
            raise ValueError("pool and max_weight must be >= 1, num_per_weight >= 0")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["signals"] = list(self.signals)
        return d


def rank_faults(first_logits: np.ndarray, late_flips: np.ndarray, signal: str, top: int) -> np.ndarray:
    """Top-``top`` fault indices of each shot for one signal; ``(G, top)`` int64.

    Order: score descending, then ``|logit|`` ascending, then fault index ascending.
    """
    absz = np.abs(np.asarray(first_logits, dtype=np.float64))
    G, F = absz.shape
    top = min(top, F)
    idx = np.arange(F)
    out = np.empty((G, top), dtype=np.int64)
    for g in range(G):
        if signal == "low_confidence":
            order = np.lexsort((idx, absz[g]))
        elif signal == "late_flips":
            order = np.lexsort((idx, absz[g], -late_flips[g].astype(np.int64)))
        else:
            raise ValueError(f"unknown signal {signal!r}")
        out[g] = order[:top]
    return out


def random_subsets(rng: np.random.Generator, pool_size: int, weight: int, count: int) -> list[tuple[int, ...]]:
    """Up to ``count`` distinct ``weight``-subsets of ``range(pool_size)`` (all of them if fewer exist)."""
    if pool_size < weight or count <= 0:
        return []
    if math.comb(pool_size, weight) <= count:
        return list(itertools.combinations(range(pool_size), weight))
    seen: set[tuple[int, ...]] = set()
    out = []
    while len(out) < count:
        c = tuple(sorted(rng.choice(pool_size, weight, replace=False).tolist()))
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def main_hypotheses(rng, pool_faults: np.ndarray, cfg: SearchConfig) -> list[np.ndarray]:
    """Hypotheses of the main search for one shot and one signal, in canonical order."""
    P = len(pool_faults)
    hyps = [pool_faults[[j]] for j in range(P)]
    for w in range(2, cfg.max_weight + 1):
        hyps += [pool_faults[list(c)] for c in random_subsets(rng, P, w, cfg.num_per_weight)]
    return hyps


def fallback_hypotheses(rng, pool_faults: np.ndarray, cfg: SearchConfig) -> list[np.ndarray]:
    """Hypotheses of the fallback search for one shot and one signal."""
    pool_faults = pool_faults[:cfg.fallback_pool]
    return [pool_faults[list(c)]
            for c in random_subsets(rng, len(pool_faults), cfg.fallback_weight, cfg.fallback_num)]


MAX_WEIGHT_GROUPS = 256   # above this many distinct priors, weights are summed fault by fault


@dataclass
class SearchOutcome:
    found: np.ndarray        # (G,) bool   a valid candidate exists
    weight: np.ndarray       # (G,) float  weight of the best valid candidate (inf if none)
    corrections: np.ndarray  # (G, F) uint8 best valid candidate (zeros if none)
    num_hypotheses: int      # hypotheses decoded


class SyndromeFlipSearch:
    """Runs hypotheses through an :class:`IterativeDecoder` and keeps the best valid candidate."""

    def __init__(self, iterative: IterativeDecoder, config: SearchConfig, seed: int | None = None):
        self.iterative = iterative
        self.config = config
        self.dem = iterative.model.dem
        self.rng = np.random.default_rng(seed)
        self._Ht = sp.csr_matrix(self.dem.H.T, dtype=np.int32)
        # Faults are grouped by their weight value so that candidate weights are sums of
        # (integer count) x (value) taken in a fixed order: two candidates with the same
        # number of faults of each kind get bit-identical weights. A plain floating-point
        # dot product would break such ties by rounding noise instead of canonical order.
        weights = self.dem.log_likelihood_weights()
        self._values, group = np.unique(weights, return_inverse=True)
        self._weights = weights
        self._groups = None
        if len(self._values) <= MAX_WEIGHT_GROUPS:
            F = self.dem.num_faults
            self._groups = sp.csr_matrix((np.ones(F, dtype=np.int64), (np.arange(F), group)),
                                         shape=(F, len(self._values)))

    def weights_of(self, corrections) -> np.ndarray:
        """Log-likelihood weight ``sum_f e_f log((1 - p_f) / p_f)`` of each row of ``corrections`` (float64).

        Rows with the same number of faults of every prior value get exactly equal weights.
        """
        e = corrections.cpu().numpy() if torch.is_tensor(corrections) else np.asarray(corrections)
        e = np.atleast_2d(e)
        if self._groups is None:        # many distinct priors: exact ties do not occur
            rows, cols = np.nonzero(e)
            return np.bincount(rows, weights=self._weights[cols], minlength=e.shape[0])
        counts = (sp.csr_matrix(e, dtype=np.int64) @ self._groups).toarray()
        total = np.zeros(e.shape[0], dtype=np.float64)
        for u, value in enumerate(self._values):
            total += counts[:, u] * value
        return total

    def _candidate_rows(self, corrections: torch.Tensor, rows: np.ndarray):
        """Select the valid correction rows in their original search order."""
        return corrections[torch.from_numpy(rows).to(corrections.device)]

    def run(self, syndromes: np.ndarray, first_logits: np.ndarray, late_flips: np.ndarray,
            stage: str = "main") -> SearchOutcome:
        """Search ``G`` shots. ``stage`` is ``"main"`` or ``"fallback"``."""
        cfg = self.config
        G, F = first_logits.shape
        make = main_hypotheses if stage == "main" else fallback_hypotheses
        top = cfg.pool if stage == "main" else cfg.fallback_pool
        pools = [rank_faults(first_logits, late_flips, sig, top) for sig in cfg.signals]

        found = np.zeros(G, dtype=bool)
        best_w = np.full(G, np.inf)
        best_e = np.zeros((G, F), dtype=np.uint8)
        total = 0
        rows_per_shot = max(1, len(cfg.signals) * (
            cfg.pool + cfg.num_per_weight * (cfg.max_weight - 1) if stage == "main" else cfg.fallback_num))
        group = max(1, cfg.row_budget // rows_per_shot)
        for g0 in range(0, G, group):
            shots = range(g0, min(g0 + group, G))
            hyps, owner = [], []
            for g in shots:
                for pool in pools:                       # canonical order: signal, then slot
                    h = make(self.rng, pool[g], cfg)
                    hyps += h
                    owner += [g] * len(h)
            if not hyps:
                continue
            total += len(hyps)
            owner = np.asarray(owner)
            r = np.repeat(np.arange(len(hyps)), [len(h) for h in hyps])
            c = np.concatenate(hyps)
            T = sp.csr_matrix((np.ones(len(r), dtype=np.int32), (r, c)), shape=(len(hyps), F))
            shifted = syndromes[owner] ^ ((T @ self._Ht).toarray() & 1).astype(np.uint8)
            res = self.iterative.decode(shifted)
            cand = res.corrections
            cand[torch.from_numpy(r).to(cand.device), torch.from_numpy(c).to(cand.device)] ^= 1
            valid = res.converged.cpu().numpy()
            if not valid.any():
                continue
            rows = np.flatnonzero(valid)
            valid_candidates = self._candidate_rows(cand, rows)
            w = self.weights_of(valid_candidates)
            for g in shots:
                mine = np.flatnonzero(owner[rows] == g)
                if mine.size == 0:
                    continue
                j = mine[np.argmin(w[mine])]             # first minimum = canonical order on ties
                found[g], best_w[g] = True, w[j]
                winner = valid_candidates[j]
                best_e[g] = winner.cpu().numpy() if torch.is_tensor(winner) else winner
        return SearchOutcome(found, best_w, best_e, total)
