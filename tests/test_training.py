"""Losses, symmetries and the training loop."""
import numpy as np
import torch

import triage
from triage.codes import LiftedProductCode
from triage.training import MistakeBank


def small_dem(p=0.02):
    return triage.independent_phenomenological(LiftedProductCode.small(), p, 2)


def test_loss_terms_vanish_for_a_confident_correct_prediction():
    dem = small_dem()
    shots = triage.sample(dem, 8, seed=0)
    errors = torch.from_numpy(shots.errors).float()
    logits = (2 * errors - 1) * 30.0
    loss = triage.TriageLoss(dem)
    total, terms = loss(logits, errors, torch.from_numpy(shots.syndromes).float(),
                        torch.from_numpy(shots.observables).float())
    assert set(terms) == {"fault", "logical", "syndrome"}
    assert total.item() < 1e-3
    wrong, _ = loss(-logits, errors, torch.from_numpy(shots.syndromes).float(),
                    torch.from_numpy(shots.observables).float())
    assert wrong.item() > 1.0


def test_translation_symmetries_map_shots_to_valid_shots():
    dem = small_dem()
    group = triage.translation_symmetries(dem)
    assert group.order == 3                                   # the cyclic lift of the small LP code
    shots = triage.sample(dem, 20, seed=1)
    rng = np.random.default_rng(0)
    for _ in range(5):
        syn, err = group.apply(rng, shots.syndromes, shots.errors)
        assert np.array_equal(dem.syndromes(err), syn)
        assert np.array_equal(err.sum(axis=1), shots.errors.sum(axis=1))


def test_kasai_symmetry_group():
    code = triage.get_code("kasai_1152_580")
    dem = triage.depolarizing_phenomenological(code, 0.02, 2)
    assert triage.kasai_symmetries(code, dem).order == 64
    assert triage.kasai_symmetries(code, dem, reflection=False).order == 32


def test_mistake_bank_graduation_and_capacity():
    bank = MistakeBank(capacity=5, evict_after=2)
    rows = np.arange(8, dtype=np.uint8)[:, None]
    bank.add(rows, rows)
    assert len(bank) == 5 and bank.syndromes[0, 0] == 3       # oldest rows dropped
    idx = np.array([0, 1])
    bank.report(idx, np.array([True, False]))
    bank.report(idx, np.array([True, True]))                  # row 0 graduates, row 1 restarted its streak
    assert len(bank) == 4 and bank.num_graduated == 1 and bank.syndromes[0, 0] == 4


def test_training_reduces_loss_and_restores_best_weights():
    torch.manual_seed(0)
    dem = small_dem()
    model = triage.NeuralMP(dem, triage.NeuralMPConfig(hidden=24, rounds=3))
    config = triage.TrainConfig(steps=200, batch_size=32, lr=2e-3, warmup_steps=10, eval_every=100,
                                eval_shots=256, log_every=0, seed=0)
    trainer = triage.Trainer(model, config, symmetries=triage.translation_symmetries(dem), log=None)
    history = trainer.fit()
    first = np.mean([loss for _, loss, _ in history.losses[:10]])
    last = np.mean([loss for _, loss, _ in history.losses[-10:]])
    assert last < 0.8 * first
    assert len(history.evals) == 2 and history.best_step in (100, 200)
    assert not model.training

    adamw = triage.Trainer(triage.NeuralMP(dem, triage.NeuralMPConfig(hidden=8, rounds=2)),
                           triage.TrainConfig(steps=3, batch_size=8, optimizer="adamw", eval_every=0, log_every=0),
                           log=None)
    assert len(adamw.fit().losses) == 3
