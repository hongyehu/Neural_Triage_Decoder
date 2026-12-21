"""Small paired diagnostics on released models. Run with pytest -s to see counts."""
import json

import numpy as np
import pytest
import torch

import triage

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                                reason="BF16 CUDA required")


@pytest.mark.parametrize("name,p", [("lp_1122_148", .024), ("kasai_1152_580", .02),
                                    ("mitten_300_60", .03)])
@torch.no_grad()
def test_paired(name, p):
    model = triage.load_pretrained(name, p=p, device="cuda")
    shots = triage.sample(model.dem, 64, seed=37)
    syn = torch.as_tensor(shots.syndromes[:4], device="cuda")
    z = model(syn)
    ref = triage.TriageDecoder(model, seed=38).decode(shots.syndromes)
    for precision in ("fp32", "bf16"):
        config = triage.AccelerationConfig(precision=precision)
        dec = triage.TriageDecoder(model, acceleration=config, seed=38)
        pred = dec.accelerator(syn)
        assert torch.equal(pred, dec.accelerator(syn))
        err = (z - pred).abs()
        assert torch.isfinite(err).all()
        out = dec.decode(shots.syndromes)
        metrics = triage.logical_error_rate(out.observables, shots.observables,
                                            rounds=model.dem.info["rounds"], k=model.dem.info["k"])
        print(json.dumps(dict(name=name, precision=precision, mean_err=err.mean().item(),
                              max_err=err.max().item(), ref=ref.stats, accelerated=out.stats,
                              route_changes=int(np.sum(ref.route != out.route)),
                              correction_changes=int((ref.corrections != out.corrections).any(1).sum()),
                              ref_failures=int((ref.observables != shots.observables).any(1).sum()),
                              error=metrics.to_dict(), runtime=dec.accelerator.stats())))
        assert dec.accelerator.stats()["kernel_launches"] > 0
        assert dec.accelerator.stats()["replays"] >= 2
        np.testing.assert_array_equal(model.dem.syndromes(out.corrections)[out.consistent],
                                      shots.syndromes[out.consistent])
        if precision == "fp32":
            torch.testing.assert_close(z, pred, rtol=1e-3, atol=1e-3)
