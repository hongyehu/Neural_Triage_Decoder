"""Mitten codes: lifted products over non-abelian groups with rate exactly 1/5.

Codes of Bhardwaj et al., "High-rate qLDPC processors" (arXiv:2607.28795):
``n = 5 |G|`` data qubits and ``k = |G|`` logical qubits. The check matrices are
not rebuilt here; they are loaded from ``data/mitten/<n>_<k>_<d>/{Hx,Hz}.npy``,
copied verbatim from https://github.com/a7b/yarn (see
``data/mitten/README.md`` for the commit, licence and checksums).

Column layout: five data blocks ``D1 .. D5`` of ``|G|`` qubits each. ``D1-D4``
have column weight 3 in Hx and Hz, ``D5`` has column weight 6; every check has
weight 9.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .. import gf2
from .css import DATA_A, DATA_B, CSSCode

DATA_DIR = Path(__file__).resolve().parent / "data" / "mitten"
NUM_BLOCKS = 5

# (n, k, d) -> md5 of the vendored check matrices
MD5 = {
    (150, 30, 10): {"Hx": "be5ddff614767cf1755edfbc2e23fa9b", "Hz": "ecf04b9bd8e17c1f0de836cc5d520fa2"},
    (300, 60, 14): {"Hx": "c01e962284130b570f09b694e63d1063", "Hz": "3498b0c0d4c2cd8bea38f76b0c8f10f1"},
    (540, 108, 18): {"Hx": "68fdc66518b5da0adb54158f9ceaf45a", "Hz": "94bb8db1ffbfd6a368c60699ca37ca8f"},
}


def _load(nkd: tuple[int, int, int], which: str) -> np.ndarray:
    path = DATA_DIR / "{}_{}_{}".format(*nkd) / f"{which}.npy"
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != MD5[nkd][which]:
        raise ValueError(f"{path}: md5 {md5} does not match the registered {MD5[nkd][which]}")
    return np.load(path, allow_pickle=False)


class MittenCode(CSSCode):
    """Mitten code ``[[5|G|, |G|, d]]`` loaded from the vendored check matrices."""

    def __init__(self, n: int, k: int, distance: int, *, name: str | None = None):
        nkd = (int(n), int(k), int(distance))
        if nkd not in MD5:
            raise ValueError(f"unknown mitten code {nkd}; available: {sorted(MD5)}")
        super().__init__(_load(nkd, "Hx"), _load(nkd, "Hz"), distance=distance,
                         name=name or f"mitten_{n}_{k}")
        self.G = G = int(k)
        if self.n != NUM_BLOCKS * G or self.mx != 2 * G or self.mz != 2 * G:
            raise ValueError(f"unexpected shapes Hx {self.hx.shape}, Hz {self.hz.shape} for |G| = {G}")
        if self.n - gf2.rank(self.hx) - gf2.rank(self.hz) != G:
            raise ValueError("number of logical qubits does not equal |G|")

    # -- named instances ------------------------------------------------------
    @classmethod
    def mitten_150_30(cls) -> "MittenCode":
        """[[150, 30, 10]] (G = C5 x S3). No trained network is provided."""
        return cls(150, 30, 10)

    @classmethod
    def mitten_300_60(cls) -> "MittenCode":
        """[[300, 60, 14]] (G = C10 x S3); a trained network is provided."""
        return cls(300, 60, 14)

    @classmethod
    def mitten_540_108(cls) -> "MittenCode":
        """[[540, 108, 18]] (G = C9 : C12). No trained network is provided."""
        return cls(540, 108, 18)

    # -- decoder-facing structure ---------------------------------------------
    # Data qubit (block b, g) is column b * |G| + g; check (block row i, g) is row
    # i * |G| + g. Coordinates are (block, group-element index, 0). The group is
    # non-abelian, so the second axis is a label rather than a lattice position.
    def qubit_types(self) -> np.ndarray:
        return np.concatenate([
            np.full(4 * self.G, DATA_A, dtype=np.int64),
            np.full(self.G, DATA_B, dtype=np.int64),
        ])

    def qubit_coords(self) -> np.ndarray:
        return _block_coords(NUM_BLOCKS, self.G)

    def x_check_coords(self) -> np.ndarray:
        return _block_coords(2, self.G)

    def z_check_coords(self) -> np.ndarray:
        return _block_coords(2, self.G)

    def coord_axis_sizes(self) -> tuple[int, int, int]:
        return (NUM_BLOCKS, self.G, 1)


def _block_coords(num_blocks: int, size: int) -> np.ndarray:
    b, g = np.meshgrid(np.arange(num_blocks), np.arange(size), indexing="ij")
    return np.stack([b.ravel(), g.ravel(), np.zeros(num_blocks * size, dtype=np.int64)],
                    axis=1).astype(np.int64)
