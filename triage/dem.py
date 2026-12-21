"""Detector error models (DEMs): the only object the decoder ever sees.

A DEM is a set of ``F`` independent fault mechanisms acting on ``D`` detectors and
``K`` logical observables, all over GF(2):

    e ~ Bernoulli(priors)            e in {0,1}^F
    syndrome    = H @ e  (mod 2)     H: (D, F)
    observables = L @ e  (mod 2)     L: (K, F)

Decoding means finding a correction ``e_hat`` with ``H @ e_hat = syndrome``; it is
a logical success iff ``L @ e_hat = L @ e``.

NeuralMP additionally reads a small amount of *structure* attached to the DEM: an
integer type and integer coordinates per detector and per fault (see
:mod:`triage.codes.css`). When they are not given, generic defaults are used so
that an arbitrary ``(H, L, priors)`` triple is decodable out of the box.

Builders provided here:

* :func:`independent_phenomenological` -- independent X/Z data errors plus
  measurement flips over ``T`` rounds (used for the LP code in the paper);
* :func:`depolarizing_phenomenological` -- single-qubit depolarizing data noise
  plus measurement flips over ``T`` rounds (used for the Kasai and mitten codes);
* :func:`from_stim` -- import a ``stim.DetectorErrorModel`` (circuit-level noise).
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from .codes.css import DATA_A, NUM_NODE_TYPES, X_CHECK, X_MEAS, Z_CHECK, Z_MEAS, CSSCode


class DetectorErrorModel:
    """Sparse GF(2) detector error model with optional decoder-facing structure.

    Parameters
    ----------
    check_matrix : (D, F) array or scipy sparse matrix
        ``H[d, f] = 1`` iff fault ``f`` flips detector ``d``.
    observable_matrix : (K, F) array or scipy sparse matrix
        ``L[k, f] = 1`` iff fault ``f`` flips logical observable ``k``.
    priors : (F,) array or float
        Probability of each fault.
    detector_types, fault_types : (D,), (F,) int arrays, optional
        Node-type ids in ``[0, num_node_types)``; detectors and faults share one id
        space. Default: all detectors type 0, all faults type 2.
    detector_coords, fault_coords : (D, A), (F, A) int arrays, optional
        Integer coordinates on ``A`` axes. Default: one axis holding the node index.
    coord_axis_sizes : length-``A`` tuple, optional
        Number of distinct values per axis (inferred from the coordinates if omitted).
    info : dict, optional
        Free-form metadata (noise model, physical error rate, rounds, ...).
    """

    def __init__(self, check_matrix, observable_matrix, priors, *,
                 detector_types=None, fault_types=None,
                 detector_coords=None, fault_coords=None, coord_axis_sizes=None,
                 num_node_types: int = NUM_NODE_TYPES, name: str = "dem", info: dict | None = None):
        self.H = sp.csr_matrix(check_matrix, dtype=np.uint8)
        self.L = sp.csr_matrix(observable_matrix, dtype=np.uint8)
        D, F = self.H.shape
        if self.L.shape[1] != F:
            raise ValueError("H and L must have the same number of columns (faults)")
        priors = np.asarray(priors, dtype=np.float64)
        if priors.ndim == 0:
            priors = np.full(F, float(priors))
        if priors.shape != (F,):
            raise ValueError(f"priors must have shape ({F},), got {priors.shape}")
        if not (np.all(priors >= 0) and np.all(priors < 1)):
            raise ValueError("priors must lie in [0, 1)")
        self.priors = priors

        self.detector_types = _as_int(detector_types, np.full(D, X_CHECK), (D,), "detector_types")
        self.fault_types = _as_int(fault_types, np.full(F, DATA_A), (F,), "fault_types")
        self.num_node_types = int(num_node_types)
        if max(self.detector_types.max(initial=0), self.fault_types.max(initial=0)) >= self.num_node_types:
            raise ValueError("node type id out of range; increase num_node_types")

        if (detector_coords is None) != (fault_coords is None):
            raise ValueError("give both detector_coords and fault_coords, or neither")
        if detector_coords is None:
            detector_coords = np.arange(D)[:, None]
            fault_coords = np.arange(F)[:, None]
        self.detector_coords = np.asarray(detector_coords, dtype=np.int64).reshape(D, -1)
        self.fault_coords = np.asarray(fault_coords, dtype=np.int64).reshape(F, -1)
        if self.detector_coords.shape[1] != self.fault_coords.shape[1]:
            raise ValueError("detector_coords and fault_coords must have the same number of axes")
        upper = np.maximum(self.detector_coords.max(axis=0, initial=0),
                           self.fault_coords.max(axis=0, initial=0)) + 1
        if coord_axis_sizes is None:
            coord_axis_sizes = upper
        self.coord_axis_sizes = tuple(int(s) for s in coord_axis_sizes)
        if len(self.coord_axis_sizes) != self.detector_coords.shape[1] or np.any(
                upper > np.asarray(self.coord_axis_sizes)):
            raise ValueError("coord_axis_sizes is inconsistent with the coordinates")
        if min(self.detector_coords.min(initial=0), self.fault_coords.min(initial=0)) < 0:
            raise ValueError("coordinates must be non-negative")

        self.name = name
        self.info = dict(info or {})

    # -- sizes ----------------------------------------------------------------
    @property
    def num_detectors(self) -> int:
        return self.H.shape[0]

    @property
    def num_faults(self) -> int:
        return self.H.shape[1]

    @property
    def num_observables(self) -> int:
        return self.L.shape[0]

    # -- GF(2) maps on batches (B, F) -----------------------------------------
    def syndromes(self, errors: np.ndarray) -> np.ndarray:
        """``H @ e (mod 2)`` for a batch of fault vectors ``(B, F)`` -> ``(B, D)``."""
        return gf2_apply(self.H, errors)

    def observables(self, errors: np.ndarray) -> np.ndarray:
        """``L @ e (mod 2)`` for a batch of fault vectors ``(B, F)`` -> ``(B, K)``."""
        return gf2_apply(self.L, errors)

    def log_likelihood_weights(self) -> np.ndarray:
        """Per-fault weight ``log((1 - p) / p)``; minimum-weight = most likely correction."""
        p = np.clip(self.priors, 1e-300, 1.0 - 1e-16)
        return np.log((1.0 - p) / p)

    def __repr__(self) -> str:
        return (f"DetectorErrorModel({self.name}: {self.num_detectors} detectors, "
                f"{self.num_faults} faults, {self.num_observables} observables)")


def gf2_apply(mat: sp.csr_matrix, vecs: np.ndarray) -> np.ndarray:
    """``(mat @ vecs.T).T mod 2`` for uint8 ``vecs`` of shape ``(B, F)`` or ``(F,)``."""
    vecs = np.asarray(vecs)
    single = vecs.ndim == 1
    if single:
        vecs = vecs[None]
    out = ((mat.astype(np.int32) @ vecs.astype(np.int32).T).T % 2).astype(np.uint8)
    return out[0] if single else out


def _as_int(value, default, shape, label):
    arr = np.asarray(default if value is None else value, dtype=np.int64)
    if arr.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# Phenomenological noise on CSS codes
# ---------------------------------------------------------------------------
# Shared layout. Round t = 0 .. T-1 holds one block of faults
#     [ data faults ... | z-check measurement flips (mz) | x-check measurement flips (mx) ]
# and detector round t = 0 .. T holds [ z-check detectors (mz) | x-check detectors (mx) ],
# where detector(t) = measured syndrome(t) XOR measured syndrome(t-1) and round T is a
# final noiseless syndrome extraction (the usual memory-experiment readout). A
# measurement flip in round t therefore touches detector rounds t and t + 1.
# Observables are [logical-Z operators (k) | logical-X operators (k)], flipped by the
# accumulated X-type / Z-type data errors respectively.

def independent_phenomenological(code: CSSCode, p: float, rounds: int, *,
                                 p_meas: float | None = None) -> DetectorErrorModel:
    """Independent X/Z phenomenological noise.

    Every round each data qubit suffers an X error with probability ``p`` and,
    independently, a Z error with probability ``p``; every syndrome bit is flipped
    with probability ``p_meas`` (default ``p``). Faults per round:
    ``[X_data (n), Z_data (n), z_meas (mz), x_meas (mx)]``.

    The X-error sector (Z checks) and the Z-error sector (X checks) are decoupled.
    """
    p = float(p)
    p_meas = p if p_meas is None else float(p_meas)
    return _phenomenological(
        code, int(rounds), data_blocks=("X", "Z"), p_data=p, p_meas=p_meas,
        name=f"{code.name}/independent_T{int(rounds)}",
        info={"noise": "independent", "p": p, "p_meas": p_meas},
    )


def depolarizing_prior(p: float) -> float:
    """Prior ``q`` of each of the three independent X / Z / Y mechanisms, ``q (1 - q) = p / 3``."""
    p = float(p)
    if not 0.0 <= p < 0.75:
        raise ValueError(f"depolarizing p must be in [0, 3/4), got {p}")
    return (2.0 * p / 3.0) / (1.0 + math.sqrt(1.0 - 4.0 * p / 3.0))


def depolarizing_phenomenological(code: CSSCode, p: float, rounds: int, *,
                                  meas_ratio: float = 4.0 / 3.0) -> DetectorErrorModel:
    """Single-qubit depolarizing phenomenological noise.

    Every round each data qubit suffers X, Y or Z with probability ``p / 3`` each;
    every syndrome bit is flipped with probability ``meas_ratio * p``. Faults per
    round: ``[X_data (n), Z_data (n), Y_data (n), z_meas (mz), x_meas (mx)]``.

    The channel is represented *exactly* by three independent mechanisms per qubit
    with prior ``q = (1 - sqrt(1 - 4p/3)) / 2``: the composite Pauli (X part
    ``x ^ y``, Z part ``z ^ y``) is then I/X/Y/Z with probabilities
    ``(1 - p, p/3, p/3, p/3)``. The Y column of ``H`` and ``L`` is the XOR of the X
    and Z columns, which couples the two check types.
    """
    p = float(p)
    if not meas_ratio > 0:
        raise ValueError("meas_ratio must be positive")
    return _phenomenological(
        code, int(rounds), data_blocks=("X", "Z", "Y"), p_data=depolarizing_prior(p),
        p_meas=meas_ratio * p, name=f"{code.name}/depolarizing_T{int(rounds)}",
        info={"noise": "depolarizing", "p": p, "meas_ratio": float(meas_ratio)},
    )


def _phenomenological(code: CSSCode, T: int, *, data_blocks: tuple[str, ...], p_data: float,
                      p_meas: float, name: str, info: dict) -> DetectorErrorModel:
    if T < 1:
        raise ValueError("rounds must be >= 1")
    n, mz, mx, k = code.n, code.mz, code.mx, code.k
    nb = len(data_blocks)
    blk = nb * n + mz + mx       # faults per round
    det_blk = mz + mx            # detectors per round
    Hz, Hx = sp.coo_matrix(code.hz), sp.coo_matrix(code.hx)
    Lz, Lx = sp.coo_matrix(code.logical_z), sp.coo_matrix(code.logical_x)

    rows, cols, lrows, lcols = [], [], [], []
    for t in range(T):
        det0, f0 = t * det_blk, t * blk
        for b, pauli in enumerate(data_blocks):
            c0 = f0 + b * n
            if pauli in ("X", "Y"):   # X component: seen by Z checks, flips logical Z
                rows.append(det0 + Hz.row); cols.append(c0 + Hz.col)
                lrows.append(Lz.row); lcols.append(c0 + Lz.col)
            if pauli in ("Z", "Y"):   # Z component: seen by X checks, flips logical X
                rows.append(det0 + mz + Hx.row); cols.append(c0 + Hx.col)
                lrows.append(k + Lx.row); lcols.append(c0 + Lx.col)
        zm = f0 + nb * n + np.arange(mz)
        xm = f0 + nb * n + mz + np.arange(mx)
        for d in (det0, det0 + det_blk):   # this round and the next
            rows.append(d + np.arange(mz)); cols.append(zm)
            rows.append(d + mz + np.arange(mx)); cols.append(xm)
    H = _coo(rows, cols, ((T + 1) * det_blk, T * blk))
    L = _coo(lrows, lcols, (2 * k, T * blk))

    priors = np.tile(np.concatenate([np.full(nb * n, p_data), np.full(mz + mx, p_meas)]), T)

    qt, qc = code.qubit_types(), code.qubit_coords()
    zc, xc = code.z_check_coords(), code.x_check_coords()
    det_types_1 = np.concatenate([np.full(mz, Z_CHECK), np.full(mx, X_CHECK)])
    fault_types_1 = np.concatenate([qt] * nb + [np.full(mz, Z_MEAS), np.full(mx, X_MEAS)])
    det_coords_1 = np.concatenate([zc, xc], axis=0)
    fault_coords_1 = np.concatenate([qc] * nb + [zc, xc], axis=0)
    info = dict(info, rounds=T, n=n, k=k, code=code.name, faults_per_round=blk,
                data_blocks="".join(data_blocks))
    return DetectorErrorModel(
        H, L, priors,
        detector_types=np.tile(det_types_1, T + 1),
        fault_types=np.tile(fault_types_1, T),
        detector_coords=np.concatenate([_with_time(det_coords_1, t) for t in range(T + 1)]),
        fault_coords=np.concatenate([_with_time(fault_coords_1, t) for t in range(T)]),
        coord_axis_sizes=(*code.coord_axis_sizes(), T + 1),
        name=name, info=info,
    )


def _coo(rows, cols, shape) -> sp.csr_matrix:
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sp.coo_matrix((np.ones(r.size, dtype=np.uint8), (r, c)), shape=shape).tocsr()


def _with_time(coords: np.ndarray, t: int) -> np.ndarray:
    return np.concatenate([coords, np.full((coords.shape[0], 1), t, dtype=np.int64)], axis=1)


NOISE_MODELS = {
    "independent": independent_phenomenological,
    "depolarizing": depolarizing_phenomenological,
}


def build_dem(code: CSSCode, noise: str, p: float, rounds: int, **kwargs) -> DetectorErrorModel:
    """Dispatch on the noise-model name (``"independent"`` or ``"depolarizing"``)."""
    if noise not in NOISE_MODELS:
        raise ValueError(f"unknown noise model {noise!r}; choose from {sorted(NOISE_MODELS)}")
    return NOISE_MODELS[noise](code, p, rounds, **kwargs)


# ---------------------------------------------------------------------------
# Stim import (optional dependency)
# ---------------------------------------------------------------------------
def from_stim(stim_dem, **structure) -> DetectorErrorModel:
    """Convert a ``stim.DetectorErrorModel`` into a :class:`DetectorErrorModel`.

    Each ``error(p) D.. L..`` instruction becomes one fault. Decomposition
    separators (``^``) are ignored: the fault's symptom is the XOR of all its
    targets. Errors with identical symptoms are merged with the usual rule
    ``p = p1 (1 - p2) + p2 (1 - p1)``.

    Keyword arguments (``detector_types``, ``fault_coords``, ...) are forwarded to
    the constructor; without them the generic defaults are used. Note that faults
    are sorted by symptom, so fault-level structure must follow that order.
    """
    merged: dict[tuple, float] = {}
    for inst in stim_dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), set()
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                dets ^= {target.val}
            elif target.is_logical_observable_id():
                obs ^= {target.val}
        key = (tuple(sorted(dets)), tuple(sorted(obs)))
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)
    keys = sorted(merged)
    hr, hc, lr, lc = [], [], [], []
    for j, (dets, obs) in enumerate(keys):
        hr += dets; hc += [j] * len(dets)
        lr += obs; lc += [j] * len(obs)
    shape_h = (stim_dem.num_detectors, len(keys))
    shape_l = (stim_dem.num_observables, len(keys))
    H = sp.coo_matrix((np.ones(len(hr), dtype=np.uint8), (hr, hc)), shape=shape_h).tocsr()
    L = sp.coo_matrix((np.ones(len(lr), dtype=np.uint8), (lr, lc)), shape=shape_l).tocsr()
    structure.setdefault("name", "stim")
    return DetectorErrorModel(H, L, np.array([merged[key] for key in keys]), **structure)
