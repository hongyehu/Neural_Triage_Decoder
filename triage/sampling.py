"""Sampling fault configurations from a detector error model.

* :func:`sample` -- natural i.i.d. Bernoulli shots, used for evaluation.
* :class:`HardBandSampler` -- the training distribution of the paper (Methods B):
  a mixture of natural shots and shots conditioned on a fixed, larger-than-typical
  number of faults. The high-weight tail is where the decoder fails, and natural
  sampling almost never visits it.

Conditioning on the weight is exact: a fixed-weight shot is a draw from the
natural Bernoulli law conditioned on ``|e| = w``. This is implemented by
exponential tilting (choose ``lambda`` such that the tilted priors
``p' = lambda o / (1 + lambda o)``, ``o = p / (1 - p)``, sum to ``w``) followed by
rejection on ``|e| = w``; conditioned on the weight, tilted and natural laws agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dem import DetectorErrorModel


@dataclass
class Shots:
    """A batch of sampled shots. Only ``syndromes`` is ever shown to a decoder."""

    errors: np.ndarray       # (B, F) uint8  sampled faults
    syndromes: np.ndarray    # (B, D) uint8  H @ e
    observables: np.ndarray  # (B, K) uint8  L @ e

    def __len__(self) -> int:
        return self.errors.shape[0]


def shots_from_errors(dem: DetectorErrorModel, errors: np.ndarray) -> Shots:
    errors = np.ascontiguousarray(errors, dtype=np.uint8)
    return Shots(errors, dem.syndromes(errors), dem.observables(errors))


def sample(dem: DetectorErrorModel, num_shots: int, seed=None) -> Shots:
    """``num_shots`` natural shots ``e ~ Bernoulli(dem.priors)``."""
    rng = np.random.default_rng(seed)
    errors = (rng.random((num_shots, dem.num_faults)) < dem.priors).astype(np.uint8)
    return shots_from_errors(dem, errors)


def weight_statistics(dem: DetectorErrorModel) -> tuple[float, float]:
    """Mean and standard deviation of the number of faults per natural shot."""
    p = dem.priors
    return float(p.sum()), float(np.sqrt((p * (1.0 - p)).sum()))


def default_hard_band(dem: DetectorErrorModel, lo_sigma: float = 1.24,
                      hi_sigma: float = 5.2) -> tuple[int, int]:
    """Fault-count band ``[E + lo_sigma * sigma, E + hi_sigma * sigma]`` (rounded).

    This is the rule used to set the training band of the Kasai and mitten
    networks (see ``docs/hyperparameters.md``).
    """
    mean, std = weight_statistics(dem)
    lo = max(1, int(round(mean + lo_sigma * std)))
    hi = max(lo, int(round(mean + hi_sigma * std)))
    return lo, min(hi, int(np.count_nonzero(dem.priors)))


class HardBandSampler:
    """Mixture of natural shots and exact fixed-weight ("hard band") shots.

    Each batch holds ``round(hard_frac * B)`` shots whose number of faults is drawn
    uniformly from ``{w_lo, ..., w_hi}``; the rest are natural shots.
    """

    def __init__(self, dem: DetectorErrorModel, *, hard_frac: float, w_lo: int, w_hi: int):
        if not 0.0 <= hard_frac <= 1.0:
            raise ValueError("hard_frac must be in [0, 1]")
        n_pos = int(np.count_nonzero(dem.priors))
        if not 1 <= w_lo <= w_hi <= n_pos:
            raise ValueError(f"need 1 <= w_lo <= w_hi <= {n_pos} (faults with non-zero prior)")
        self.dem = dem
        self.hard_frac = float(hard_frac)
        self.w_lo, self.w_hi = int(w_lo), int(w_hi)
        self._groups = _prior_groups(dem.priors)
        self._tilted: dict[int, np.ndarray] = {}

    def _tilted_priors(self, w: int) -> np.ndarray:
        if w not in self._tilted:
            self._tilted[w] = tilted_priors(self.dem.priors, w)
        return self._tilted[w]

    def sample_errors(self, num_shots: int, rng: np.random.Generator) -> np.ndarray:
        F = self.dem.num_faults
        n_hard = int(round(num_shots * self.hard_frac))
        n_nat = num_shots - n_hard
        errors = np.zeros((num_shots, F), dtype=np.uint8)
        if n_nat:
            errors[:n_nat] = rng.random((n_nat, F)) < self.dem.priors
        if n_hard:
            ws = rng.integers(self.w_lo, self.w_hi + 1, size=n_hard)
            for w in np.unique(ws):
                rows = np.flatnonzero(ws == w)
                errors[n_nat + rows] = sample_fixed_weight(
                    self._tilted_priors(int(w)), int(w), rows.size, rng, groups=self._groups)
        return errors

    def sample(self, num_shots: int, seed=None) -> Shots:
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        return shots_from_errors(self.dem, self.sample_errors(num_shots, rng))


def tilted_priors(priors: np.ndarray, w: int, tol: float = 1e-12) -> np.ndarray:
    """Tilted priors ``p'_i = lambda o_i / (1 + lambda o_i)`` with ``sum(p') = w``.

    Solved for ``t = log(lambda)`` by safeguarded Newton iteration inside a bisection
    bracket (``sum(p')`` is strictly increasing in ``t``).
    """
    pr = np.asarray(priors, dtype=np.float64)
    pos = pr > 0
    n_pos = int(pos.sum())
    w = int(w)
    if not 1 <= w <= n_pos:
        raise ValueError(f"need 1 <= w <= {n_pos}, got {w}")
    out = np.zeros_like(pr)
    if w == n_pos:
        out[pos] = 1.0
        return out
    log_odds = np.log(pr[pos]) - np.log1p(-pr[pos])

    def total(t):
        q = 1.0 / (1.0 + np.exp(-(t + log_odds)))
        return q.sum() - w, (q * (1.0 - q)).sum(), q

    t = np.log(w / (n_pos - w)) - np.median(log_odds)
    lo, hi = t - 1.0, t + 1.0
    while total(lo)[0] >= 0:
        lo -= 2.0 * (t - lo)
    while total(hi)[0] <= 0:
        hi += 2.0 * (hi - t)
    for _ in range(500):
        f, df, q = total(t)
        if abs(f) <= tol * max(1.0, w):
            break
        if f > 0:
            hi = t
        else:
            lo = t
        t_newton = t - f / df if df > 0 else 0.5 * (lo + hi)
        t = t_newton if lo < t_newton < hi else 0.5 * (lo + hi)
    else:
        raise RuntimeError(f"tilted_priors did not converge for w = {w}")
    out[pos] = q
    return out


def _prior_groups(priors: np.ndarray) -> list[np.ndarray]:
    """Index sets of faults with equal prior (equal prior <=> equal tilted prior)."""
    _, inv = np.unique(np.asarray(priors), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, cuts)


def sample_fixed_weight(tilted: np.ndarray, w: int, n: int, rng: np.random.Generator,
                        groups: list[np.ndarray] | None = None,
                        max_attempts: int = 1 << 20) -> np.ndarray:
    """``n`` exact draws of ``Bernoulli(tilted)`` conditioned on ``|e| = w``.

    Within a group of ``n_g`` equal-prior faults a Bernoulli vector is a
    ``Binomial(n_g, p'_g)`` count followed by a uniform subset of that size, so the
    rejection runs on the few group counts instead of on all ``F`` bits.
    """
    tilted = np.asarray(tilted, dtype=np.float64)
    if groups is None:
        groups = _prior_groups(tilted)
    sizes = np.array([g.size for g in groups], dtype=np.int64)
    pg = np.array([tilted[g[0]] for g in groups])
    counts = np.empty((n, len(groups)), dtype=np.int64)
    got = tried = accepted = 0
    while got < n:
        rate = (accepted + 1) / (tried + 2) if tried else 0.02
        m = int(min(max_attempts, max(64, np.ceil(1.25 * (n - got) / rate))))
        k = rng.binomial(sizes, pg, size=(m, sizes.size))
        keep = np.flatnonzero(k.sum(axis=1) == w)
        tried += m
        accepted += keep.size
        take = min(keep.size, n - got)
        counts[got:got + take] = k[keep[:take]]
        got += take
    out = np.zeros((n, tilted.shape[0]), dtype=np.uint8)
    for j, g in enumerate(groups):
        cj = counts[:, j]
        for c in np.unique(cj):
            if c == 0:
                continue
            rows = np.flatnonzero(cj == c)
            if c == g.size:
                out[np.ix_(rows, g)] = 1
                continue
            # uniform c-subsets: the c smallest of n_g i.i.d. uniforms
            u = rng.random((rows.size, g.size))
            sel = np.argpartition(u, c - 1, axis=1)[:, :c]
            out[rows[:, None], g[sel]] = 1
    return out
