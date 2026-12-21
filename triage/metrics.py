"""Logical error rates and their confidence intervals.

The figure of merit of the paper is the logical error rate *per logical qubit per
round*. For a memory experiment of ``T`` rounds on a code with ``k`` logical
qubits, decoded over ``N`` shots:

    P_bar   = (f_Z + f_X) / (2 N)
    epsilon = [1 - (1 - P_bar)^(1/T)] / k

``f_Z`` (``f_X``) is the number of shots in which at least one logical-Z
(logical-X) observable is predicted wrongly; the two bases are pooled as ``2 N``
trials. The DEM builders of this package order the observables as
``[logical-Z (k) | logical-X (k)]``.

Error bars are exact (Clopper-Pearson) binomial intervals on ``P_bar``, mapped
through the monotone function ``P_bar -> epsilon``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import beta as _beta


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided ``1 - alpha`` Clopper-Pearson interval for a binomial proportion."""
    lo = 0.0 if successes <= 0 else float(_beta.ppf(alpha / 2, successes, trials - successes + 1))
    hi = 1.0 if successes >= trials else float(_beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return lo, hi


def per_qubit_per_round(block_error: float, rounds: int, k: int) -> float:
    """``[1 - (1 - P)^(1/T)] / k``."""
    if block_error <= 0.0:
        return 0.0
    if block_error >= 1.0:
        return 1.0 / k
    return (1.0 - (1.0 - block_error) ** (1.0 / rounds)) / k


@dataclass
class LogicalErrorRate:
    shots: int
    failures_z: int          # shots with a wrong logical-Z observable
    failures_x: int          # shots with a wrong logical-X observable
    failures: int            # shots with any wrong observable
    block_error: float       # P_bar = (f_Z + f_X) / (2 N)
    epsilon: float           # per logical qubit per round
    ci_low: float            # 95% Clopper-Pearson bounds on epsilon
    ci_high: float           # (one-sided 95% upper bound when no failure was seen)
    rounds: int
    k: int

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (f"epsilon = {self.epsilon:.3e}  (95% CI [{self.ci_low:.3e}, {self.ci_high:.3e}])  "
                f"failures Z/X = {self.failures_z}/{self.failures_x} in {self.shots} shots")


def logical_error_rate(predicted: np.ndarray, actual: np.ndarray, *, rounds: int, k: int,
                       alpha: float = 0.05) -> LogicalErrorRate:
    """Paper metric from predicted and true observables, both ``(N, 2k)`` ordered ``[Z (k) | X (k)]``."""
    predicted, actual = np.asarray(predicted), np.asarray(actual)
    if predicted.shape != actual.shape or predicted.shape[1] != 2 * k:
        raise ValueError(f"expected observables of shape (N, {2 * k}), got {predicted.shape} and {actual.shape}")
    wrong = predicted != actual
    n = int(wrong.shape[0])
    wz, wx = wrong[:, :k].any(axis=1), wrong[:, k:].any(axis=1)
    return error_rate_from_counts(n, int(wz.sum()), int(wx.sum()), rounds=rounds, k=k, alpha=alpha,
                                  failures=int((wz | wx).sum()))


def error_rate_from_counts(shots: int, failures_z: int, failures_x: int, *, rounds: int, k: int,
                           alpha: float = 0.05, failures: int | None = None) -> LogicalErrorRate:
    """Paper metric from failure counts (e.g. accumulated over several runs)."""
    m, trials = failures_z + failures_x, 2 * shots
    block = m / trials
    if m == 0:      # no failure seen: one-sided upper bound
        lo, hi = 0.0, 1.0 - alpha ** (1.0 / trials)
    else:
        lo, hi = clopper_pearson(m, trials, alpha)
    return LogicalErrorRate(
        shots=shots, failures_z=failures_z, failures_x=failures_x,
        failures=max(failures_z, failures_x) if failures is None else failures,
        block_error=block, epsilon=per_qubit_per_round(block, rounds, k),
        ci_low=per_qubit_per_round(lo, rounds, k), ci_high=per_qubit_per_round(hi, rounds, k),
        rounds=rounds, k=k)


def word_error_rate(predicted: np.ndarray, actual: np.ndarray, alpha: float = 0.05) -> dict:
    """Fraction of shots with any wrong observable, with a Clopper-Pearson interval.

    Use this for detector error models without the ``[Z | X]`` observable layout.
    """
    wrong = (np.asarray(predicted) != np.asarray(actual)).any(axis=1)
    n, m = int(wrong.shape[0]), int(wrong.sum())
    lo, hi = clopper_pearson(m, n, alpha)
    return {"shots": n, "failures": m, "rate": m / n, "ci_low": lo, "ci_high": hi}
