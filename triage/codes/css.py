"""CSS code base class.

A :class:`CSSCode` is defined by its X- and Z-type parity-check matrices. Logical
operators are computed lazily over GF(2).

Besides the check matrices, a code exposes two pieces of *decoder-facing structure*
that NeuralMP turns into learned input features (paper, Methods A):

* **node types** -- a small integer label per data qubit (checks and measurement
  faults get their labels from the detector-error-model builder);
* **coordinates** -- an integer tuple per data qubit and per check. Each coordinate
  axis gets its own embedding table, so nodes sharing a coordinate value share
  parameters along that axis.

The defaults below work for *any* CSS code: every qubit has the same type and the
single coordinate is the qubit / check index (one learned embedding per node).
Structured code families override them with block coordinates, e.g.
``(block, position-in-block, lift)``.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

from .. import gf2

# Node-type ids shared by detectors and fault mechanisms (one embedding table).
X_CHECK = 0   # detector of an X-type check
Z_CHECK = 1   # detector of a Z-type check
DATA_A = 2    # data-qubit fault, first qubit family (the default for every qubit)
DATA_B = 3    # data-qubit fault, second qubit family (e.g. the "right" block of an LP code)
Z_MEAS = 4    # measurement fault on a Z-type check
X_MEAS = 5    # measurement fault on an X-type check
NUM_NODE_TYPES = 6


class CSSCode:
    """CSS stabilizer code from X/Z check matrices (rows are stabilizer generators)."""

    def __init__(self, hx, hz, *, distance: int = 0, name: str = "css"):
        hx = np.asarray(hx, dtype=np.uint8) % 2
        hz = np.asarray(hz, dtype=np.uint8) % 2
        if hx.ndim != 2 or hz.ndim != 2 or hx.shape[1] != hz.shape[1]:
            raise ValueError("Hx and Hz must be 2-D and act on the same number of qubits")
        if np.any((hx.astype(np.int64) @ hz.T.astype(np.int64)) % 2):
            raise ValueError("CSS condition Hx @ Hz^T = 0 (mod 2) is violated")
        self.hx = hx
        self.hz = hz
        self.distance = distance  # best known (upper bound on the) distance; informational
        self.name = name

    # -- parameters ---------------------------------------------------------
    @property
    def n(self) -> int:
        """Number of data qubits."""
        return self.hx.shape[1]

    @property
    def mx(self) -> int:
        """Number of X-type checks."""
        return self.hx.shape[0]

    @property
    def mz(self) -> int:
        """Number of Z-type checks."""
        return self.hz.shape[0]

    @cached_property
    def _logicals(self) -> tuple[np.ndarray, np.ndarray]:
        return gf2.css_logicals(self.hx, self.hz)

    @property
    def logical_x(self) -> np.ndarray:
        return self._logicals[0]

    @property
    def logical_z(self) -> np.ndarray:
        return self._logicals[1]

    @property
    def k(self) -> int:
        """Number of logical qubits."""
        return self.logical_z.shape[0]

    # -- decoder-facing structure (override in structured code families) -----
    def qubit_types(self) -> np.ndarray:
        """``(n,)`` node-type id per data qubit (``DATA_A`` or ``DATA_B``)."""
        return np.full(self.n, DATA_A, dtype=np.int64)

    def qubit_coords(self) -> np.ndarray:
        """``(n, A)`` integer coordinates per data qubit."""
        return np.arange(self.n, dtype=np.int64)[:, None]

    def x_check_coords(self) -> np.ndarray:
        """``(mx, A)`` integer coordinates per X-type check."""
        return np.arange(self.mx, dtype=np.int64)[:, None]

    def z_check_coords(self) -> np.ndarray:
        """``(mz, A)`` integer coordinates per Z-type check."""
        return np.arange(self.mz, dtype=np.int64)[:, None]

    def coord_axis_sizes(self) -> tuple[int, ...]:
        """Size of each of the ``A`` coordinate axes (embedding-table sizes)."""
        return (max(self.n, self.mx, self.mz),)

    def __repr__(self) -> str:
        d = f", d<={self.distance}" if self.distance else ""
        return f"{type(self).__name__}({self.name}: [[{self.n}, {self.k}{d}]])"
