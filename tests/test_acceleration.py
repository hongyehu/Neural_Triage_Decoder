"""Backend selection, invalidation and seeded end-to-end equivalence."""
import numpy as np
import pytest
import torch
import triage


def small():
    torch.manual_seed(3)
    dem = triage.depolarizing_phenomenological(triage.LiftedProductCode.small(), 0.02, 3)
    return triage.NeuralMP(dem, triage.NeuralMPConfig(hidden=16, rounds=2)).eval()


def test_explicit_backend():
    model = small()
    assert triage.TriageDecoder(model).accelerator is None
    with pytest.raises(ValueError, match="CUDA"):
        triage.TriageDecoder(model, acceleration="ultra-fast")
    with pytest.raises(ValueError, match="precision"):
        triage.AccelerationConfig(precision="fp16")


@pytest.mark.parametrize("batch", [3, 128])
def test_lean_seeded(batch):
    model = small()
    syn = triage.sample(model.dem, 5, seed=2).syndromes
    syn[0] = 0
    opts = dict(seed=8, batch_size=batch, max_iterations=2,
                search=triage.SearchConfig(pool=4, num_per_weight=1, fallback_pool=5, fallback_num=2))
    cfg = triage.AccelerationConfig(fused=False, precision="fp32", cuda_graphs=False, cache=False)
    ref = triage.TriageDecoder(model, **opts).decode(syn)
    out = triage.TriageDecoder(model, acceleration=cfg, **opts).decode(syn)
    assert ref.stats == out.stats and ref.stats["hypotheses"] > 0
    for key in ("corrections", "iterations", "observables", "consistent", "route", "iterative_observables"):
        np.testing.assert_array_equal(getattr(out, key), getattr(ref, key))


def test_change_weights():
    model = small()
    cfg = triage.AccelerationConfig(fused=False, precision="fp32", cuda_graphs=False)
    dec = triage.TriageDecoder(model, acceleration=cfg, search=None)
    syn = torch.from_numpy(triage.sample(model.dem, 2, seed=4).syndromes)
    dec.decode(syn)
    with torch.no_grad():
        model.type_emb.weight.add_(1)
    dec.decode(syn)
    assert dec.accelerator.stats()["invalidations"] == 1
    torch.testing.assert_close(dec.accelerator(syn), model(syn), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@torch.no_grad()
def test_cuda_replay(precision):
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    model = small().cuda()
    syn = torch.from_numpy(triage.sample(model.dem, 4, seed=6).syndromes).cuda()
    cfg = triage.AccelerationConfig(precision=precision, graph_max_batch=2)
    acc = triage.TriageDecoder(model, acceleration=cfg).accelerator
    eager = acc(syn)
    torch.testing.assert_close(eager, model(syn), atol=0.04 if precision == "bf16" else 1e-5, rtol=1e-5)
    a = acc(syn[:2])
    b = acc(syn[2:])
    torch.testing.assert_close(torch.cat([a, b]), eager, atol=1e-5, rtol=1e-5)
    assert acc.stats()["captured"] == 1 and acc.stats()["replays"] == 2
    assert acc.stats()["kernel_launches"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fused,cache", [(False, True), (True, False)])
@torch.no_grad()
def test_graph_options(fused, cache):
    model = small().cuda()
    cfg = triage.AccelerationConfig(fused=fused, precision="fp32", cache=cache)
    dec = triage.TriageDecoder(model, acceleration=cfg, search=None)
    x = torch.from_numpy(triage.sample(model.dem, 2, seed=0).syndromes).cuda()
    dec.decode(x.cpu().numpy())
    torch.testing.assert_close(dec.accelerator(x), model(x), atol=1e-5, rtol=1e-5)
    model.readout.bias.add_(1)
    dec.decode(x.cpu().numpy())
    torch.testing.assert_close(dec.accelerator(x), model(x), atol=1e-5, rtol=1e-5)
    assert dec.accelerator.stats()["invalidations"] == 1
