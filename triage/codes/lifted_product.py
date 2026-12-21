"""Lifted-product (LP) codes over the cyclic group ring R = F2[x] / (x^l - 1).

Symmetric construction LP(A, A) (Panteleev and Kalachev):

    Hx = [ A (x) I_s  |  I_r (x) A^dag ]
    Hz = [ I_s (x) A  |  A^dag (x) I_r ]

with ``A`` an ``r x s`` matrix of monomials ``x^a`` and ``A^dag`` its conjugate
transpose (``x^a -> x^(l-a)``). Lifting ``x^a`` to the ``l x l`` cyclic-shift
matrix turns these into binary check matrices of size
``(r s l) x ((r^2 + s^2) l)``.

:meth:`LiftedProductCode.lp_1122_148` is the [[1122, 148, d <= 20]] instance used in
the paper.
"""
from __future__ import annotations

import numpy as np

from .css import DATA_A, DATA_B, CSSCode


class RingMatrix:
    """Matrix over F2[x]/(x^l - 1); entries are coefficient vectors, shape ``(rows, cols, l)``."""

    def __init__(self, data: np.ndarray, l: int):
        data = np.asarray(data, dtype=np.uint8) % 2
        if data.ndim != 3 or data.shape[2] != l:
            raise ValueError("data must have shape (rows, cols, l)")
        self.data = data
        self.l = l

    @classmethod
    def from_exponents(cls, exponents, l: int) -> "RingMatrix":
        """Monomial matrix: entry ``(i, j) = x^exponents[i][j]``."""
        exp = np.asarray(exponents, dtype=int)
        data = np.zeros((*exp.shape, l), dtype=np.uint8)
        for i in range(exp.shape[0]):
            for j in range(exp.shape[1]):
                data[i, j, exp[i, j] % l] = 1
        return cls(data, l)

    @classmethod
    def identity(cls, n: int, l: int) -> "RingMatrix":
        data = np.zeros((n, n, l), dtype=np.uint8)
        data[np.arange(n), np.arange(n), 0] = 1
        return cls(data, l)

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape[:2]

    def conj_transpose(self) -> "RingMatrix":
        """Transpose combined with the ring antipode ``x^a -> x^(-a)``."""
        out = np.transpose(self.data, (1, 0, 2))
        out = np.concatenate([out[..., :1], out[..., :0:-1]], axis=-1)
        return RingMatrix(out.copy(), self.l)

    def kron(self, other: "RingMatrix") -> "RingMatrix":
        """Kronecker product with ring multiplication of the entries."""
        if self.l != other.l:
            raise ValueError("ring size mismatch")
        r1, c1 = self.shape
        r2, c2 = other.shape
        out = np.zeros((r1 * r2, c1 * c2, self.l), dtype=np.uint8)
        for i in range(r1):
            for j in range(c1):
                a = self.data[i, j]
                if not a.any():
                    continue
                prod = _cyclic_conv(a[None, None, :], other.data)
                out[i * r2:(i + 1) * r2, j * c2:(j + 1) * c2] ^= prod
        return RingMatrix(out, self.l)

    def hstack(self, other: "RingMatrix") -> "RingMatrix":
        return RingMatrix(np.concatenate([self.data, other.data], axis=1), self.l)

    def lift(self) -> np.ndarray:
        """Binary lift: ``x^a`` becomes the cyclic shift ``P^a`` with ``P^a[u, (u + a) % l] = 1``."""
        r, c = self.shape
        l = self.l
        out = np.zeros((r * l, c * l), dtype=np.uint8)
        u = np.arange(l)
        for i in range(r):
            for j in range(c):
                for a in np.nonzero(self.data[i, j])[0]:
                    out[i * l + u, j * l + ((u + a) % l)] ^= 1
        return out


def _cyclic_conv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cyclic convolution mod 2 along the last axis (broadcasting)."""
    out = np.zeros(np.broadcast_shapes(a.shape, b.shape), dtype=np.uint8)
    for s in range(b.shape[-1]):
        if not a[..., s].any():
            continue
        out ^= (a[..., s:s + 1] & np.roll(b, s, axis=-1)).astype(np.uint8)
    return out


class LiftedProductCode(CSSCode):
    """Symmetric lifted-product code LP(A, A) from an ``r x s`` matrix of monomial exponents."""

    def __init__(self, exponents, l: int, *, distance: int = 0, name: str = "lp"):
        exp = np.asarray(exponents, dtype=int)
        self.seed_exponents = exp
        self.l = int(l)
        self.r, self.s = exp.shape
        A = RingMatrix.from_exponents(exp, self.l)
        Ah = A.conj_transpose()
        Is = RingMatrix.identity(self.s, self.l)
        Ir = RingMatrix.identity(self.r, self.l)
        hx = A.kron(Is).hstack(Ir.kron(Ah)).lift()
        hz = Is.kron(A).hstack(Ah.kron(Ir)).lift()
        super().__init__(hx, hz, distance=distance, name=name)

    # -- named instances ------------------------------------------------------
    @classmethod
    def lp_1122_148(cls) -> "LiftedProductCode":
        """The [[1122, 148, d <= 20]] code of the paper (3 x 5 seed, lift size 33)."""
        return cls(
            [[0, 0, 0, 0, 0], [0, 14, 19, 11, 26], [0, 13, 2, 15, 21]],
            33, distance=20, name="lp_1122_148",
        )

    @classmethod
    def small(cls) -> "LiftedProductCode":
        """A tiny [[24, 2]] instance (2 x 2 seed, lift size 3) for tests and quick experiments."""
        return cls([[0, 0], [0, 1]], 3, name="lp_small")

    # -- decoder-facing structure ---------------------------------------------
    # Block lattice of size (r + s) x (r + s) x l. Left qubits (a, b) in [s] x [s]
    # sit at (a, b); right qubits (c, d) in [r] x [r] at (s + c, s + d); X checks
    # (i, k) at (s + i, k); Z checks (a, b) at (a, s + b). The third axis is the
    # cyclic lift coordinate.
    def qubit_types(self) -> np.ndarray:
        return np.concatenate([
            np.full(self.s * self.s * self.l, DATA_A, dtype=np.int64),
            np.full(self.r * self.r * self.l, DATA_B, dtype=np.int64),
        ])

    def qubit_coords(self) -> np.ndarray:
        s, r, l = self.s, self.r, self.l
        return np.concatenate([_grid_coords(s, s, l, 0, 0), _grid_coords(r, r, l, s, s)], axis=0)

    def x_check_coords(self) -> np.ndarray:
        return _grid_coords(self.r, self.s, self.l, self.s, 0)

    def z_check_coords(self) -> np.ndarray:
        return _grid_coords(self.s, self.r, self.l, 0, self.s)

    def coord_axis_sizes(self) -> tuple[int, int, int]:
        d = self.r + self.s
        return (d, d, self.l)


def _grid_coords(n1: int, n2: int, l: int, off1: int, off2: int) -> np.ndarray:
    """Coordinates of indices ``(i, j, u)`` ordered as ``((i * n2) + j) * l + u``."""
    i, j, u = np.meshgrid(np.arange(n1), np.arange(n2), np.arange(l), indexing="ij")
    return np.stack([(i + off1).ravel(), (j + off2).ravel(), u.ravel()], axis=1).astype(np.int64)
