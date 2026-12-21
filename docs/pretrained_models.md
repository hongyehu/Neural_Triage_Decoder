# Using the released decoders

Three trained NeuralMP networks are included. Their architecture, decoder
settings and training hyperparameters are listed in
[hyperparameters.md](hyperparameters.md).

| Name | Code | Noise model | Rounds | Parameters | File |
|---|---|---|---|---|---|
| `lp_1122_148` | lifted product [[1122, 148, d ≤ 20]] | independent X/Z phenomenological | 5 | 1.2 M | `checkpoints/lp_1122_148.pt` (4.9 MB) |
| `kasai_1152_580` | Kasai [[1152, 580, d ≤ 12]] | depolarizing phenomenological | 8 | 2.0 M | `checkpoints/kasai_1152_580.pt` (8.5 MB) |
| `mitten_300_60` | mitten [[300, 60, 14]] | depolarizing phenomenological | 8 | 9.6 M | `checkpoints/mitten_300_60.pt` (39 MB) |

## Quick start

```python
import triage

model = triage.load_pretrained("lp_1122_148", p=0.02)       # NeuralMP bound to its DEM
decoder = triage.TriageDecoder(model, seed=0)               # released decoder settings by default

shots = triage.sample(model.dem, 1000, seed=1)              # errors, syndromes, observables
result = decoder.decode(shots.syndromes)                    # the decoder sees syndromes only

print(result.summary())
print(triage.logical_error_rate(result.observables, shots.observables,
                                rounds=model.dem.info["rounds"], k=model.dem.info["k"]))
```

A complete, commented walk-through is
[`examples/01_decode_with_pretrained.py`](../examples/01_decode_with_pretrained.py):

```bash
python examples/01_decode_with_pretrained.py
```

```bash
python examples/01_decode_with_pretrained.py --model kasai_1152_580 --device cuda --shots 2000
```

## What you get back

`triage.load_pretrained(name, p=None, device="cpu")` returns a `triage.NeuralMP`
in eval mode.

* `p` is the physical error rate of the detector error model the network is
  attached to. It defaults to the training value. Any other value works without
  retraining, because the fault priors are an input of the network.
* `model.dem` is the `DetectorErrorModel`: `model.dem.H` (detectors × faults),
  `model.dem.L` (observables × faults), `model.dem.priors`, and
  `model.dem.info` (`rounds`, `k`, `p`, ...).
* `model(syndromes)` returns one logit per fault; `sigmoid(logit)` is the
  predicted probability that the fault occurred.

`triage.TriageDecoder(model).decode(syndromes)` returns a `TriageResult`:

| Field | Shape | Meaning |
|---|---|---|
| `corrections` | (shots, faults) | predicted fault configuration |
| `observables` | (shots, 2k) | predicted logical flips, ordered [logical Z (k), logical X (k)] |
| `consistent` | (shots,) | whether the correction reproduces the syndrome |
| `route` | (shots,) | how the shot was resolved (see below) |
| `iterations` | (shots,) | network evaluations used by the first decoding attempt |
| `iterative_observables` | (shots, 2k) | prediction of iterative decoding alone, before diversification |
| `stats` | dict | route counts, number of network evaluations, number of hypotheses |

Routes (`triage.decoder`):

| Value | Name | Meaning |
|---|---|---|
| 0 | `DIRECT` | iterative decoding converged and its correction was accepted |
| 1 | `VERIFIED` | converged, the silent-failure trigger fired, the search found nothing better |
| 2 | `SEARCH` | correction found by the main syndrome-flip search |
| 3 | `FALLBACK` | correction found by the fallback (4-fault) search |
| 4 | `UNRESOLVED` | no syndrome-consistent correction found |

## Running the stages separately

```python
logits = model.predict_logits(shots.syndromes)                       # one NeuralMP pass
iterative = triage.IterativeDecoder(model, max_iterations=4).decode(shots.syndromes)
no_search = triage.TriageDecoder(model, search=None)                 # iterative decoding only
custom = triage.TriageDecoder(model, search=triage.SearchConfig(pool=32, fallback_num=0))
```

## Logical error rates

[`scripts/evaluate.py`](../scripts/evaluate.py) runs a Monte-Carlo estimate and
reports the logical error rate per logical qubit per round with 95%
Clopper–Pearson intervals, after iterative decoding alone and after the full
pipeline:

```bash
python scripts/evaluate.py --model kasai_1152_580 --p 0.02 --shots 50000 --device cuda --out kasai_p020.json
```

The metric is defined in [`triage/metrics.py`](../triage/metrics.py): with `f_Z`
and `f_X` the number of shots with a wrong logical-Z or logical-X observable,
`P = (f_Z + f_X) / (2N)` and `ε = [1 − (1 − P)^(1/T)] / k`.

Reference runs of this repository (seeds as given; a different seed, device or
PyTorch version changes the sampled shots and the random hypotheses, so expect
agreement within the intervals, not identical counts):

| Model | *p* | Seed | Shots | Failed shots, iterative only | Failed shots, Triage | ε iterative only [95% CI] | ε Triage [95% CI] |
|---|---|---|---|---|---|---|---|
| `lp_1122_148` | 0.024 | 14 | 100,000 | 599 | 8 | 4.06e-06 [3.74e-06, 4.40e-06] | 5.41e-08 [2.33e-08, 1.07e-07] |
| `lp_1122_148` | 0.024 | 15 | 100,000 | 614 | 5 | 4.15e-06 [3.83e-06, 4.50e-06] | 3.38e-08 [1.10e-08, 7.88e-08] |
| `kasai_1152_580` | 0.02 | 11 | 30,000 | 178 | 4 | 6.47e-07 [5.56e-07, 7.49e-07] | 1.44e-08 [3.91e-09, 3.68e-08] |
| `mitten_300_60` | 0.03 | 12 | 10,000 | 82 | 2 | 8.87e-06 [7.09e-06, 1.10e-05] | 2.08e-07 [2.52e-08, 7.53e-07] |

A failed shot has at least one wrong logical observable. These runs are short
checks at the highest error rates, where failures are frequent enough to count:
the full pipeline fails on only a handful of shots, so its intervals are wide,
and the two lifted-product rows show the size of the seed-to-seed scatter. They
were produced on a GPU with

```bash
python scripts/evaluate.py --model lp_1122_148 --p 0.024 --shots 100000 --chunk 2000 --seed 14 --device cuda
```

```bash
python scripts/evaluate.py --model kasai_1152_580 --p 0.02 --shots 30000 --chunk 2000 --seed 11 --device cuda
```

```bash
python scripts/evaluate.py --model mitten_300_60 --p 0.03 --shots 10000 --chunk 1000 --seed 12 --device cuda
```

The report also lists how the failing shots were routed (`failures_by_route`),
which separates shots where no syndrome-consistent correction was found from
shots where a consistent correction had the wrong logical class.

Error rates far below 10⁻⁸ need 10⁷–10⁸ shots per point; the command is the same,
only longer.

## Cost

Most shots need one or two network evaluations. A shot that enters the
diversification stage costs 224 hypotheses, each decoded with up to four
evaluations, so the average cost per shot grows with the physical error rate.
`result.stats["forward_count"]` reports the total.

The default implementation uses PyTorch with FP32 arithmetic and sparse
matrix products. An optional `ultra-fast` backend provides fused GPU kernels
and mixed-precision inference.

On a CPU the LP network decodes a few shots per second;
the Kasai and mitten networks are deep (80 and 96 rounds) and want a GPU.

## File format

`checkpoints/<name>.pt` is a `torch.save` dictionary of tensors and Python
primitives, loadable with `weights_only=True`:

```python
{"format": "triage-neuralmp-v1",
 "model": {"hidden": 64, "rounds": 80, "coord_dim": 8, "tied": False, ...},
 "state_dict": {...},            # parameters of triage.NeuralMP
 "info": {...}}
```

`triage.save_checkpoint(path, model, info)` and
`triage.load_checkpoint(path, dem, device)` write and read this format; the
checksum of each released file is recorded in its config and verified on load.
