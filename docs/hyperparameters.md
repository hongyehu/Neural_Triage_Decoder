# Hyperparameters of the released decoders

One decoder is released per code. Everything on this page is also available in
machine-readable form in [`configs/`](../configs) (one JSON file per code); those
files are what `triage.load_pretrained` reads.

| | `lp_1122_148` | `kasai_1152_580` | `mitten_300_60` |
|---|---|---|---|
| Code | lifted product [[1122, 148, d ≤ 20]] | Kasai [[1152, 580, d ≤ 12]] | mitten [[300, 60, 14]] |
| Encoding rate k/n | 0.132 | 0.503 | 0.200 |
| Config | [`lp_1122_148.json`](../configs/lp_1122_148.json) | [`kasai_1152_580.json`](../configs/kasai_1152_580.json) | [`mitten_300_60.json`](../configs/mitten_300_60.json) |
| Weights | `checkpoints/lp_1122_148.pt` | `checkpoints/kasai_1152_580.pt` | `checkpoints/mitten_300_60.pt` |

## 1. Noise model and decoding problem

| | `lp_1122_148` | `kasai_1152_580` | `mitten_300_60` |
|---|---|---|---|
| Noise model | independent X/Z, phenomenological | depolarizing, phenomenological | depolarizing, phenomenological |
| Data error per qubit per round | X with prob. *p*, Z with prob. *p* | X, Y, Z with prob. *p*/3 each | X, Y, Z with prob. *p*/3 each |
| Measurement error per syndrome bit | *p* | 4*p*/3 | 4*p*/3 |
| Syndrome-extraction rounds *T* | 5 | 8 | 8 |
| Final noiseless readout round | yes | yes | yes |
| Detectors | 5 940 | 5 184 | 2 160 |
| Fault mechanisms | 16 170 | 32 256 | 9 120 |
| Logical observables (2*k*) | 296 | 1 160 | 120 |
| Builder | `independent_phenomenological` | `depolarizing_phenomenological` | `depolarizing_phenomenological` |

Depolarizing noise is represented exactly by three independent mechanisms (X, Z,
Y) per qubit and round, each with prior *q* = (1 − √(1 − 4*p*/3))/2; see
[`triage/dem.py`](../triage/dem.py).

## 2. NeuralMP architecture

| | `lp_1122_148` | `kasai_1152_580` | `mitten_300_60` |
|---|---|---|---|
| Hidden width χ (`hidden`) | 128 | 64 | 128 |
| Message-passing rounds (`rounds`) | 12 | 80 | 96 |
| Parameters shared across rounds (`tied`) | no | no | no |
| Coordinate embedding width per axis (`coord_dim`) | 8 | 8 | 8 |
| Coordinate axes (sizes) | block row (8), block column (8), lift (33), time (6) | block (12), position (96), unused (1), time (9) | block (5), group element (60), unused (1), time (9) |
| Node types | 6 | 6 | 6 |
| Trainable parameters | 1 207 225 | 2 041 521 | 9 615 449 |

Common to all three: node update `h ← LayerNorm(h + W₂ ReLU(W₁[h; m] + b₁) + b₂)`,
sum aggregation with a learned per-round embedding of the sender's type, the
syndrome injected once at the input, one linear readout per fault. Node types are
X check, Z check, two data-qubit families, Z-measurement fault, X-measurement
fault. The parameter count is
`rounds · (6χ² + 14χ) + 12χ + 1 + 8 · Σ(axis sizes) + 8 · #axes · χ`.

## 3. Decoder (inference) settings

The same settings are used for all three codes.

| Stage | Parameter | Value |
|---|---|---|
| Iterative decoding | maximum outer iterations (`max_iterations`) | 4 |
| | sampling temperature (`temperature`) | 1 |
| | early exit | a shot stops as soon as its residual syndrome is zero |
| Diversification, main search | triggered when | residual syndrome ≠ 0 after iterative decoding |
| | signals | smallest first-iteration \|logit\| (`low_confidence`); most toggles in iterations ≥ 2 (`late_flips`) |
| | pool size per signal (`pool`) | 48 |
| | hypotheses per signal | all 48 single faults + 32 random pairs + 32 random triples (`max_weight` 3, `num_per_weight` 32) |
| | hypotheses per shot | 2 × 112 = 224, each decoded with the iterative decoder |
| | selection | minimum weight Σ e_f log((1 − p_f)/p_f) among candidates that reproduce the syndrome |
| Diversification, fallback search | triggered when | the main search finds no valid candidate |
| | hypotheses per signal | 192 random 4-fault subsets of the top 32 (`fallback_weight` 4, `fallback_pool` 32, `fallback_num` 192) |
| Silent-failure trigger | triggered when | iterative decoding converged and \|e\| − #{f : z_f > 0} ≥ 4 (`silent_threshold`) |
| | action | main search; the network's correction is kept unless a candidate has strictly smaller weight |

Every setting is a field of `triage.SearchConfig` or an argument of
`triage.TriageDecoder`. For example, a lighter search with 192 hypotheses per
shot and no fallback or silent trigger is

```python
triage.SearchConfig(pool=32, num_per_weight=32, fallback_num=0, silent_threshold=None)
```

## 4. Training

| | `lp_1122_148` | `kasai_1152_580` | `mitten_300_60` |
|---|---|---|---|
| Training error rate *p* | 0.02 | 0.02 | 0.03 |
| Loss | fault BCE (positive weight 8) + logical soft-parity BCE + syndrome soft-parity, unit weights | same | same |
| Optimizer | n.r. | Muon (hidden matrices) + AdamW at lr/15 (rest) | Muon + AdamW at lr/15 |
| Learning rate | n.r. | 6 × 10⁻⁵ (final stage, see note) | 1 × 10⁻³ |
| Schedule | n.r. | 200 warm-up steps, cosine decay | 200 warm-up steps, cosine decay |
| Batch size | n.r. | 64 | 64 (2 GPUs × 32) |
| Steps | 40 000 | 12 000 (final stage) | 36 000 |
| Weight decay / gradient clip | n.r. | 0.01 / 1.0 | 0.01 / 1.0 |
| EMA decay | n.r. | 0.998 | 0.999 |
| Hard-band fraction of each batch | 0.5 | 0.3 | 0.3 |
| Hard band (number of faults) | 290 – 370 | 330 – 399 | 165 – 212 |
| Mistake-bank replay fraction | 0.25 | 0.35 | 0.35 |
| Bank capacity | 100 000 | 100 000 | 100 000 |
| Graduation after consecutive correct replays | n.r. | 5 | 5 |
| Maximum fraction of the bank replayed per batch | n.r. | 0.1 | 0.1 |
| Symmetry augmentation of replayed shots | lift translations (order 33) | affine maps + X↔Z reflection (order 64) | none |
| Probe | every 1 000 steps | every 1 000 steps, 16 384 shots | every 500 steps, 16 384 shots |
| Released snapshot | best probe (step 33 000) | EMA at step 12 000 | EMA at step 36 000 |
| Precision | float32 | float32 | bfloat16 autocast |
| Random seed | 20260628 | 20261019 | 20261030 |

n.r. = not recorded with the checkpoint.

Notes

* **Hard band.** For the Kasai and mitten networks the band is
  [E + 1.24σ, E + 5.2σ], with E and σ the mean and standard deviation of the
  number of faults per shot at the training error rate
  (`triage.default_hard_band`). The LP band was chosen by hand (E = 323, σ = 17.8).
* **Kasai.** The released weights are the last stage of a multi-stage run: a
  fine-tune at learning rate 6 × 10⁻⁵ for 12 000 steps, warm-started from an earlier
  checkpoint of the same architecture. The earlier stage was launched with learning
  rate 3 × 10⁻⁴ (10⁻³ for rounds newly added to a shallower network); its length is
  not recorded with the checkpoint.
* **Mitten.** The checkpoint records the training error rate, seed, snapshot step,
  bfloat16 autocast and the 2-GPU split; the other values are those of the launch
  recipe of this model family. The run was extended in stages (to 24 000 and then
  36 000 steps).
* **LP.** Warm-started from an earlier 12-round network of the same architecture.
  The probe value of the released snapshot is a single-pass word error rate of
  0.0091875 at *p* = 0.02.
* The trainer in this repository ([`triage/training.py`](../triage/training.py))
  implements this recipe in float32 on a single device;
  `triage.TrainConfig()` defaults to the from-scratch values (Muon, learning rate
  3 × 10⁻⁴, batch 64, hard-band fraction 0.3, replay fraction 0.35).

## 5. Evaluating at other error rates

Each network was trained at a single physical error rate and is evaluated at
other rates without retraining: the priors of the detector error model are an
input of the network. `triage.load_pretrained(name, p=...)` rebuilds the model
for the requested *p*. The number of rounds *T* is fixed per checkpoint.
