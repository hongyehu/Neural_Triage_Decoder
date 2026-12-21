"""Dense linear algebra over GF(2) on ``uint8`` matrices.

Used by the code constructors to compute ranks, kernels and CSS logical
operators. Plain row-XOR elimination in NumPy; comfortable up to a few thousand
columns, which covers every code in this repository.
"""
from __future__ import annotations

import numpy as np


def row_reduce(mat: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row-echelon form over GF(2). Returns ``(R, pivot_columns)``."""
    R = np.array(mat, dtype=np.uint8, copy=True) % 2
    rows, cols = R.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(R[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            R[[r, p]] = R[[p, r]]
        others = np.nonzero(R[:, c])[0]
        others = others[others != r]
        if others.size:
            R[others] ^= R[r]
        pivots.append(c)
        r += 1
    return R, pivots


def rank(mat: np.ndarray) -> int:
    return len(row_reduce(mat)[1])


def kernel_basis(mat: np.ndarray) -> np.ndarray:
    """Basis of the right null space ``{v : mat @ v = 0 (mod 2)}``, shape ``(dim, n)``."""
    R, pivots = row_reduce(mat)
    n = mat.shape[1]
    pivot_set = set(pivots)
    free = [c for c in range(n) if c not in pivot_set]
    basis = np.zeros((len(free), n), dtype=np.uint8)
    if free:
        basis[np.arange(len(free)), free] = 1
        if pivots:
            # for a free column f: v[pivots[j]] = R[j, f]
            basis[:, np.asarray(pivots)] = R[: len(pivots), :][:, free].T
    return basis


def _reduce_against(piv: dict[int, np.ndarray], v: np.ndarray):
    """Reduce ``v`` against the pivot rows; ``(lead_col, reduced)`` or ``None`` if it vanishes."""
    v = v.copy()
    while True:
        nz = np.nonzero(v)[0]
        if nz.size == 0:
            return None
        c = int(nz[0])
        if c in piv:
            v ^= piv[c]
        else:
            return c, v


def quotient_basis(base: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Rows of ``candidates`` forming a basis of ``span(candidates)`` modulo ``span(base)``.

    Greedy selection in the given order; the *original* (unreduced) rows are returned.
    """
    piv: dict[int, np.ndarray] = {}
    for row in np.asarray(base, dtype=np.uint8) % 2:
        res = _reduce_against(piv, row)
        if res is not None:
            piv[res[0]] = res[1]
    chosen = []
    for cand in np.asarray(candidates, dtype=np.uint8) % 2:
        res = _reduce_against(piv, cand)
        if res is not None:
            piv[res[0]] = res[1]
            chosen.append(cand)
    if not chosen:
        return np.zeros((0, base.shape[1]), dtype=np.uint8)
    return np.array(chosen, dtype=np.uint8)


def css_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logical operator bases ``(logical_x, logical_z)`` of a CSS code, each ``(k, n)``.

    ``logical_z`` spans ``ker(Hx)`` modulo ``rowspace(Hz)`` (Z-type logicals, flipped by
    X errors); ``logical_x`` spans ``ker(Hz)`` modulo ``rowspace(Hx)``.
    """
    lz = quotient_basis(hz, kernel_basis(hx))
    lx = quotient_basis(hx, kernel_basis(hz))
    if lz.shape[0] != lx.shape[0]:
        raise ValueError(f"logical count mismatch: |Lz|={lz.shape[0]} |Lx|={lx.shape[0]}")
    return lx, lz
