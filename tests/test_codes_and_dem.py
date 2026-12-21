"""Code constructions, detector error models and samplers."""
import numpy as np
import pytest
import torch

import triage
from triage import gf2
from triage.codes import LiftedProductCode
from triage.dem import depolarizing_prior
from triage.sampling import sample_fixed_weight, tilted_priors


@pytest.mark.parametrize("name, n, k", [("lp_1122_148", 1122, 148), ("kasai_1152_580", 1152, 580),
                                        ("mitten_300_60", 300, 60), ("mitten_150_30", 150, 30)])
def test_named_codes(name, n, k):
    code = triage.get_code(name)
    assert (code.n, code.k) == (n, k)
    assert not (code.hx.astype(int) @ code.hz.T % 2).any()                       # CSS condition
    assert not (code.hx.astype(int) @ code.logical_z.T % 2).any()                # logicals commute with checks
    assert not (code.hz.astype(int) @ code.logical_x.T % 2).any()
    assert gf2.rank(code.logical_x.astype(int) @ code.logical_z.T % 2) == k      # and pair up
    assert code.qubit_coords().shape == (n, len(code.coord_axis_sizes()))


def test_generic_css_code_defaults():
    small = LiftedProductCode.small()
    code = triage.CSSCode(small.hx, small.hz)            # no structure given
    dem = triage.independent_phenomenological(code, 0.01, rounds=2)
    assert dem.coord_axis_sizes == (max(code.n, code.mx, code.mz), 3)
    with pytest.raises(ValueError):
        triage.CSSCode(np.eye(3, dtype=int), np.eye(3, dtype=int))


def test_phenomenological_layout():
    code = LiftedProductCode.small()
    n, mz, mx, k, T = code.n, code.mz, code.mx, code.k, 3
    ind = triage.independent_phenomenological(code, 0.01, T, p_meas=0.02)
    dep = triage.depolarizing_phenomenological(code, 0.03, T)
    assert ind.H.shape == ((T + 1) * (mz + mx), T * (2 * n + mz + mx))
    assert dep.H.shape == ((T + 1) * (mz + mx), T * (3 * n + mz + mx))
    assert ind.L.shape == dep.L.shape == (2 * k, ind.num_faults) or dep.L.shape == (2 * k, dep.num_faults)
    assert np.allclose(ind.priors[:2 * n], 0.01) and np.allclose(ind.priors[2 * n:2 * n + mz + mx], 0.02)
    q = depolarizing_prior(0.03)
    assert abs(q * (1 - q) - 0.01) < 1e-15 and np.allclose(dep.priors[:3 * n], q)
    assert np.allclose(dep.priors[3 * n:3 * n + mz + mx], 0.04)
    Hd, Ld = dep.H.toarray(), dep.L.toarray()
    assert np.array_equal(Hd[:, 2 * n:3 * n], Hd[:, :n] ^ Hd[:, n:2 * n])        # Y column = X xor Z
    assert np.array_equal(Ld[:, 2 * n:3 * n], Ld[:, :n] ^ Ld[:, n:2 * n])
    # a measurement flip in the last round is caught by the final noiseless round
    last_meas = (T - 1) * (3 * n + mz + mx) + 3 * n
    assert Hd[:, last_meas].sum() == 2
    # a stabiliser applied as a data error is invisible and trivial
    e = np.zeros(dep.num_faults, dtype=np.uint8)
    e[n:2 * n] = code.hz[0]                                                       # Z-type stabiliser as Z errors
    assert not dep.syndromes(e).any() and not dep.observables(e).any()


def test_sampling_and_hard_band():
    dem = triage.depolarizing_phenomenological(LiftedProductCode.small(), 0.02, 3)
    shots = triage.sample(dem, 500, seed=0)
    assert np.array_equal(shots.syndromes, dem.syndromes(shots.errors))
    assert np.array_equal(shots.observables, dem.observables(shots.errors))
    assert abs(shots.errors.sum(axis=1).mean() - dem.priors.sum()) < 0.5

    tilted = tilted_priors(dem.priors, 12)
    assert abs(tilted.sum() - 12) < 1e-9
    rows = sample_fixed_weight(tilted, 12, 200, np.random.default_rng(0))
    assert (rows.sum(axis=1) == 12).all()

    lo, hi = triage.default_hard_band(dem)
    sampler = triage.HardBandSampler(dem, hard_frac=0.5, w_lo=lo, w_hi=hi)
    weights = sampler.sample(100, seed=1).errors.sum(axis=1)
    assert ((weights[50:] >= lo) & (weights[50:] <= hi)).all()


def test_hard_band_rule_matches_paper_values():
    kasai = triage.depolarizing_phenomenological(triage.get_code("kasai_1152_580"), 0.02, 8)
    mitten = triage.depolarizing_phenomenological(triage.get_code("mitten_300_60"), 0.03, 8)
    assert triage.default_hard_band(kasai) == (330, 399)
    assert triage.default_hard_band(mitten) == (165, 212)


def test_metric():
    k, T = 10, 4
    wrong = np.zeros((1000, 2 * k), dtype=np.uint8)
    wrong[:30, 0] = 1            # 30 shots with a logical-Z failure
    wrong[20:40, k] = 1          # 20 shots with a logical-X failure
    ler = triage.logical_error_rate(wrong, np.zeros_like(wrong), rounds=T, k=k)
    assert (ler.failures_z, ler.failures_x, ler.failures) == (30, 20, 40)
    block = 50 / 2000
    assert ler.epsilon == pytest.approx((1 - (1 - block) ** (1 / T)) / k)
    assert ler.ci_low < ler.epsilon < ler.ci_high
    none = triage.logical_error_rate(np.zeros_like(wrong), np.zeros_like(wrong), rounds=T, k=k)
    assert none.epsilon == 0 and none.ci_high > 0


def test_from_stim():
    stim = pytest.importorskip("stim")
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                     after_clifford_depolarization=0.01, before_measure_flip_probability=0.01)
    stim_dem = circuit.detector_error_model()
    dem = triage.from_stim(stim_dem)
    assert (dem.num_detectors, dem.num_observables) == (stim_dem.num_detectors, stim_dem.num_observables)
    assert dem.num_faults <= stim_dem.num_errors and (dem.priors > 0).all()
    # detection-event and observable rates of the converted model match the circuit
    detections, observables = circuit.compile_detector_sampler(seed=0).sample(100_000, separate_observables=True)
    shots = triage.sample(dem, 100_000, seed=0)
    assert np.abs(detections.mean(axis=0) - shots.syndromes.mean(axis=0)).max() < 0.005
    assert abs(observables.mean() - shots.observables.mean()) < 0.005
    # and a network can be built on it
    model = triage.NeuralMP(dem, triage.NeuralMPConfig(hidden=8, rounds=2))
    assert model(torch.from_numpy(shots.syndromes[:3])).shape == (3, dem.num_faults)
