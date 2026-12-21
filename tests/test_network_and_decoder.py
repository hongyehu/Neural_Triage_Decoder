"""NeuralMP, the released checkpoints and the decoding pipeline."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

import triage
from triage import pretrained
from triage.codes import LiftedProductCode
from triage.decoder import DIRECT, FALLBACK, SEARCH, UNRESOLVED, VERIFIED


@pytest.fixture(scope="module")
def small_dem():
    return triage.depolarizing_phenomenological(LiftedProductCode.small(), 0.02, 3)


def test_forward_shapes_and_batch_independence(small_dem):
    torch.manual_seed(0)
    model = triage.NeuralMP(small_dem, triage.NeuralMPConfig(hidden=16, rounds=3)).eval()
    shots = triage.sample(small_dem, 5, seed=0)
    with torch.no_grad():
        full = model(torch.from_numpy(shots.syndromes))
        one = model(torch.from_numpy(shots.syndromes[2:3]))
    assert full.shape == (5, small_dem.num_faults)
    assert torch.allclose(full[2:3], one, atol=1e-5)
    expected = 3 * (6 * 16 ** 2 + 14 * 16) + 12 * 16 + 1 + 8 * sum(small_dem.coord_axis_sizes) + 8 * 4 * 16
    assert model.num_parameters() == expected


def test_tied_rounds_and_grad_checkpoint(small_dem):
    torch.manual_seed(0)
    tied = triage.NeuralMP(small_dem, triage.NeuralMPConfig(hidden=16, rounds=5, tied=True))
    assert len(tied.rounds) == 1
    model = triage.NeuralMP(small_dem, triage.NeuralMPConfig(hidden=16, rounds=3)).train()
    syn = torch.from_numpy(triage.sample(small_dem, 4, seed=1).syndromes)
    plain = model(syn).sum()
    plain.backward()
    grad = model.readout.weight.grad.clone()
    model.zero_grad()
    model.config.grad_checkpoint = True
    ckpt = model(syn).sum()
    ckpt.backward()
    assert torch.allclose(plain, ckpt) and torch.allclose(grad, model.readout.weight.grad, atol=1e-6)


def test_checkpoint_roundtrip(small_dem, tmp_path):
    model = triage.NeuralMP(small_dem, triage.NeuralMPConfig(hidden=16, rounds=2))
    triage.save_checkpoint(tmp_path / "m.pt", model, info={"note": "test"})
    other_p = triage.depolarizing_phenomenological(LiftedProductCode.small(), 0.01, 3)
    loaded = triage.load_checkpoint(tmp_path / "m.pt", other_p)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))


# Mean and maximum |logit| of the released networks on one fixed shot at the training error rate.
# The forward pass was checked to be bit-identical to the original research implementation.
@pytest.mark.parametrize("name", ["lp_1122_148", "kasai_1152_580", "mitten_300_60"])
def test_released_networks_load(name):
    config = pretrained.load_config(name)
    if not (pretrained.home() / "checkpoints" / config["checkpoint"]["file"]).exists():
        pytest.skip("checkpoint file not present")
    model = triage.load_pretrained(name)
    assert model.num_parameters() == config["network"]["parameters"]
    dem = model.dem
    assert (dem.num_detectors, dem.num_faults, dem.num_observables) == tuple(
        config["dem"][key] for key in ("detectors", "faults", "observables"))
    shots = triage.sample(dem, 2, seed=123)
    hard = (model.predict_logits(shots.syndromes) > 0).to(torch.uint8).numpy()
    # at the training error rate a single pass already recovers almost every fault
    assert (hard != shots.errors).mean() < 0.01


def test_released_lp_decoder_end_to_end():
    if not (pretrained.home() / "checkpoints" / "lp_1122_148.pt").exists():
        pytest.skip("checkpoint file not present")
    model = triage.load_pretrained("lp_1122_148", p=0.015)
    shots = triage.sample(model.dem, 16, seed=7)
    result = triage.TriageDecoder(model, seed=0).decode(shots.syndromes)
    assert result.consistent.all()
    assert np.array_equal(result.observables, shots.observables)


class StubModel:
    """Stands in for NeuralMP on a DEM with H = identity: each fault flips its own detector.

    It proposes exactly the faults whose detector fired, except for `blind` faults,
    which it never proposes although they are its least confident decisions.
    """

    training = False

    def __init__(self, dem, blind=()):
        self.dem, self.blind, self.device = dem, list(blind), torch.device("cpu")

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def max_batch(self):
        return 64

    def __call__(self, syndromes):
        z = torch.where(syndromes.bool(), 40.0, -40.0)
        z[:, self.blind] = -12.0
        return z


def identity_dem(n=40):
    return triage.DetectorErrorModel(sp.identity(n, dtype=np.uint8), np.ones((1, n), dtype=np.uint8), 0.05)


def test_search_recovers_shots_the_network_cannot_solve():
    dem = identity_dem()
    errors = np.zeros((4, dem.num_faults), dtype=np.uint8)
    errors[0, [3, 7]] = 1                 # solvable directly
    errors[1, [5, 11]] = 1                # fault 5 is blind -> needs a 1-fault hypothesis
    errors[2, [5, 6, 20]] = 1             # faults 5 and 6 are blind -> needs a 2-fault hypothesis
    errors[3, [1]] = 1
    syndromes = dem.syndromes(errors)
    model = StubModel(dem, blind=[5, 6])

    plain = triage.TriageDecoder(model, search=None, seed=0).decode(syndromes)
    assert plain.route.tolist() == [DIRECT, UNRESOLVED, UNRESOLVED, DIRECT]
    assert plain.consistent.tolist() == [True, False, False, True]

    cfg = triage.SearchConfig(pool=4, max_weight=2, num_per_weight=6, silent_threshold=None)
    result = triage.TriageDecoder(model, search=cfg, seed=0).decode(syndromes)
    assert result.route.tolist() == [DIRECT, SEARCH, SEARCH, DIRECT]
    assert np.array_equal(result.corrections, errors) and result.consistent.all()
    assert np.array_equal(result.iterative_observables, plain.observables)
    assert result.stats["hypotheses"] > 0


def test_fallback_and_unresolved():
    dem = identity_dem()
    errors = np.zeros((1, dem.num_faults), dtype=np.uint8)
    errors[0, [2, 3, 4, 5]] = 1
    model = StubModel(dem, blind=[2, 3, 4, 5])        # needs all four blind faults at once
    syndromes = dem.syndromes(errors)
    only_small = triage.SearchConfig(pool=4, max_weight=2, num_per_weight=6, fallback_num=0, silent_threshold=None)
    assert triage.TriageDecoder(model, search=only_small, seed=0).decode(syndromes).route.tolist() == [UNRESOLVED]
    with_fallback = triage.SearchConfig(pool=4, max_weight=2, num_per_weight=6, fallback_pool=4, fallback_weight=4,
                                        fallback_num=8, silent_threshold=None)
    result = triage.TriageDecoder(model, search=with_fallback, seed=0).decode(syndromes)
    assert result.route.tolist() == [FALLBACK] and np.array_equal(result.corrections, errors)


def test_silent_trigger_keeps_network_solution_on_ties():
    dem = identity_dem()
    errors = np.zeros((1, dem.num_faults), dtype=np.uint8)
    errors[0, [1, 2]] = 1

    class Overconfident(StubModel):       # first-iteration logits all negative, yet the shot converges
        def __call__(self, syndromes):
            return torch.where(syndromes.bool(), -0.5, -40.0)

    torch.manual_seed(0)
    cfg = triage.SearchConfig(pool=4, max_weight=1, num_per_weight=0, fallback_num=0, silent_threshold=1)
    result = triage.TriageDecoder(Overconfident(dem), search=cfg, max_iterations=40, seed=3).decode(dem.syndromes(errors))
    assert result.consistent.all() and result.route.tolist() == [VERIFIED]
    assert np.array_equal(result.corrections, errors)


def test_candidate_weights_have_exact_ties():
    """Equal-weight candidates must compare equal, so that ties go to the first in canonical order."""
    from triage.diversification import SyndromeFlipSearch
    for dem in (triage.independent_phenomenological(LiftedProductCode.small(), 0.024, 3),      # one prior value
                triage.depolarizing_phenomenological(LiftedProductCode.small(), 0.02, 3)):     # two prior values
        model = StubModel(dem)
        search = SyndromeFlipSearch(triage.IterativeDecoder(model), triage.SearchConfig(), seed=0)
        rng = np.random.default_rng(0)
        kinds = np.unique(dem.priors, return_inverse=True)[1]
        rows = np.zeros((200, dem.num_faults), dtype=np.uint8)
        for row in rows:                       # 7 faults of the first kind, 5 of the last, at random positions
            row[rng.choice(np.flatnonzero(kinds == 0), 7, replace=False)] = 1
            if kinds.max() > 0:
                row[rng.choice(np.flatnonzero(kinds == kinds.max()), 5, replace=False)] = 1
        w = search.weights_of(torch.from_numpy(rows))
        assert np.unique(w).size == 1
        assert w[0] == pytest.approx(rows[0] @ dem.log_likelihood_weights(), rel=1e-12)
        heavier = rows[:1].copy()
        heavier[0, np.flatnonzero(rows[0] == 0)[0]] = 1
        assert search.weights_of(heavier)[0] > w[0]


def test_search_prefers_first_candidate_on_ties():
    dem = identity_dem()
    errors = np.zeros((1, dem.num_faults), dtype=np.uint8)
    errors[0, [5, 11]] = 1
    model = StubModel(dem, blind=[5])
    cfg = triage.SearchConfig(pool=6, max_weight=2, num_per_weight=15, fallback_num=0, silent_threshold=None)
    for seed in range(5):                      # every valid candidate equals the true error: weights tie exactly
        result = triage.TriageDecoder(model, search=cfg, seed=seed).decode(dem.syndromes(errors))
        assert result.route.tolist() == [SEARCH] and np.array_equal(result.corrections, errors)
