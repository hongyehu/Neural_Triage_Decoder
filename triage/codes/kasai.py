"""Kasai codes: CSS codes built from affine permutation matrices (APM).

Construction of K. Kasai, "Breaking the orthogonality barrier in quantum LDPC
codes" (arXiv:2601.08824); instance constants from C. Zhao et al., "Towards
ultra-high-rate quantum error correction with reconfigurable atom arrays"
(arXiv:2604.16209), Table A1.

Blocks are ``P x P`` permutation matrices of affine maps ``f(x) = a x + b (mod P)``
with ``gcd(a, P) = 1``, in the convention ``F[f(x), x] = 1`` so that a product of
blocks composes as functions. With ``J = 3`` block rows, ``L = 12`` block columns
and block indices taken mod ``L / 2 = 6``:

    (Hx)_{i, j} = F_{j-i}          (Hx)_{i, 6+j} = G_{j-i}
    (Hz)_{i, j} = (G_{i-j})^T      (Hz)_{i, 6+j} = (F_{i-j})^T

``Hx Hz^T = 0`` holds because the required pairs ``(F_u, G_v)`` commute.
"""
from __future__ import annotations

import math

import numpy as np

from .css import DATA_A, DATA_B, CSSCode

J_ACTIVE = 3    # block rows of each check matrix
L_BLOCKS = 12   # block columns (data-qubit blocks)
HALF = L_BLOCKS // 2


def perm_matrix(a: int, b: int, P: int) -> np.ndarray:
    """Permutation matrix of ``f(x) = (a x + b) mod P`` with ``F[f(x), x] = 1``."""
    if math.gcd(a, P) != 1:
        raise ValueError(f"gcd({a}, {P}) != 1: f(x) = {a}x + {b} is not a permutation mod {P}")
    x = np.arange(P)
    F = np.zeros((P, P), dtype=np.uint8)
    F[(a * x + b) % P, x] = 1
    return F


class KasaiCode(CSSCode):
    """Kasai APM code: ``3 x 12`` blocks of ``P x P`` affine permutation matrices."""

    def __init__(self, f_params, g_params, P: int, *, distance: int = 0, name: str = "kasai"):
        f_params = [tuple(int(v) for v in p) for p in f_params]
        g_params = [tuple(int(v) for v in p) for p in g_params]
        if len(f_params) != HALF or len(g_params) != HALF:
            raise ValueError(f"need {HALF} f and {HALF} g affine pairs (a, b)")
        self.P = int(P)
        self.f_params = f_params
        self.g_params = g_params
        F = [perm_matrix(a, b, self.P) for a, b in f_params]
        G = [perm_matrix(a, b, self.P) for a, b in g_params]

        P = self.P
        hx = np.zeros((J_ACTIVE * P, L_BLOCKS * P), dtype=np.uint8)
        hz = np.zeros((J_ACTIVE * P, L_BLOCKS * P), dtype=np.uint8)
        for i in range(J_ACTIVE):
            rows = slice(i * P, (i + 1) * P)
            for j in range(HALF):
                left = slice(j * P, (j + 1) * P)
                right = slice((HALF + j) * P, (HALF + j + 1) * P)
                hx[rows, left] = F[(j - i) % HALF]
                hx[rows, right] = G[(j - i) % HALF]
                hz[rows, left] = G[(i - j) % HALF].T
                hz[rows, right] = F[(i - j) % HALF].T
        super().__init__(hx, hz, distance=distance, name=name)

    # -- named instances (arXiv:2604.16209, Table A1) -------------------------
    @classmethod
    def kasai_1152_580(cls) -> "KasaiCode":
        """The [[1152, 580, d <= 12]] code of the paper (P = 96, rate 0.503)."""
        return cls(
            f_params=[(5, 41), (85, 77), (73, 66), (1, 0), (1, 72), (37, 9)],
            g_params=[(61, 15), (1, 24), (89, 62), (25, 22), (85, 93), (25, 78)],
            P=96, distance=12, name="kasai_1152_580",
        )

    @classmethod
    def kasai_2304_1156(cls) -> "KasaiCode":
        """[[2304, 1156, d <= 14]] (P = 192, rate 0.502). No trained network is provided."""
        return cls(
            f_params=[(71, 127), (97, 80), (67, 117), (163, 165), (25, 60), (187, 33)],
            g_params=[(163, 165), (55, 183), (167, 79), (139, 41), (109, 78), (31, 27)],
            P=192, distance=14, name="kasai_2304_1156",
        )

    # -- decoder-facing structure ---------------------------------------------
    # Data qubit (block j, x) is column j * P + x; check (block row i, x) is row
    # i * P + x. Coordinates are (block, x, 0).
    def qubit_types(self) -> np.ndarray:
        return np.concatenate([
            np.full(HALF * self.P, DATA_A, dtype=np.int64),
            np.full(HALF * self.P, DATA_B, dtype=np.int64),
        ])

    def qubit_coords(self) -> np.ndarray:
        return _block_coords(L_BLOCKS, self.P)

    def x_check_coords(self) -> np.ndarray:
        return _block_coords(J_ACTIVE, self.P)

    def z_check_coords(self) -> np.ndarray:
        return _block_coords(J_ACTIVE, self.P)

    def coord_axis_sizes(self) -> tuple[int, int, int]:
        return (L_BLOCKS, self.P, 1)


def _block_coords(num_blocks: int, size: int) -> np.ndarray:
    """``(num_blocks * size, 3)`` coordinates ``(block, x, 0)`` in block-major order."""
    j, x = np.meshgrid(np.arange(num_blocks), np.arange(size), indexing="ij")
    return np.stack([j.ravel(), x.ravel(), np.zeros(num_blocks * size, dtype=np.int64)],
                    axis=1).astype(np.int64)
