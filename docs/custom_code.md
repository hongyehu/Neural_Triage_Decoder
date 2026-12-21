# Training a Triage decoder for your own code

This page shows how to set up and train the decoder for a code that is not one
of the released ones. The complete, runnable version is
[`examples/02_train_custom_code.py`](../examples/02_train_custom_code.py), which
does it for the [[72, 12, 6]] bivariate-bicycle code:

```bash
python examples/02_train_custom_code.py
```

With the default settings (3000 training steps, about 15 minutes on a laptop CPU
or a few minutes on a GPU) the probe printed during training falls from about
0.5 after 500 steps to about 0.02 at the end. In a reference CPU run with seed 0,
iterative decoding alone then failed on 35 of 5000 shots at the training error
rate *p* = 0.02 and the full pipeline on 7; at *p* = 0.01 the counts were 22 and
1. Expect small differences between devices and PyTorch versions.

The decoder never sees the code directly. It sees a **detector error model**
(DEM): a list of independent fault mechanisms, which detectors each one flips,
which logical observables each one flips, and how likely each one is. So the
work splits into five steps:

| Step | You provide | You get |
|---|---|---|
| 1. Code | check matrices `hx`, `hz` | `triage.CSSCode` |
| 2. Noise model | error rate, number of rounds | `triage.DetectorErrorModel` |
| 3. Network | width and depth | `triage.NeuralMP` |
| 4. Training | a `triage.TrainConfig` | trained weights |
| 5. Decoding | syndromes | corrections, logical error rate |

If you already have a DEM (for example from a circuit-level simulation), skip
step 1 and build it directly as shown in [step 2](#2-the-detector-error-model).

## 1. The code

Any CSS code is defined by two binary matrices with `hx @ hz.T = 0 (mod 2)`:

```python
import numpy as np
import triage

hx = np.load("my_hx.npy")          # (number of X checks, n)
hz = np.load("my_hz.npy")          # (number of Z checks, n)
code = triage.CSSCode(hx, hz, name="my_code")
print(code)                        # n, k; logical operators are computed for you
```

That is enough for a working decoder.

### Optional: tell the network about the code's structure

NeuralMP gives every node of the Tanner graph an input embedding built from an
integer **type** and integer **coordinates**. Nodes with the same type and
coordinates start out identical; the more structure you expose, the more the
network can share between equivalent positions. Without it, every node simply
gets its own index as coordinate, which works but learns each position
separately.

Subclass `CSSCode` and override any of:

| Method | Returns | Default |
|---|---|---|
| `qubit_types()` | `(n,)` array of `DATA_A` or `DATA_B` | all `DATA_A` |
| `qubit_coords()` | `(n, A)` integer coordinates | qubit index |
| `x_check_coords()` | `(mx, A)` | check index |
| `z_check_coords()` | `(mz, A)` | check index |
| `coord_axis_sizes()` | length-`A` tuple, number of values per axis | inferred |

The example does this for the bivariate-bicycle code: qubits and checks live on
an `l × m` torus, so the coordinates are `(i, j)` and the two qubit blocks get
the two data types. The released codes do the same with their own layouts (see
[`triage/codes/`](../triage/codes)). The DEM builders append a time axis
automatically.

## 2. The detector error model

### Built-in phenomenological noise models

```python
dem = triage.depolarizing_phenomenological(code, p=0.02, rounds=3)
# or: triage.independent_phenomenological(code, p=0.02, rounds=3, p_meas=0.02)
```

Both describe a memory experiment with `rounds` noisy syndrome-extraction
rounds followed by one noiseless readout round.

| Builder | Data noise per qubit per round | Measurement flip | Faults per round |
|---|---|---|---|
| `independent_phenomenological` | X with probability `p`, Z with probability `p` | `p_meas` (default `p`) | `2n + mz + mx` |
| `depolarizing_phenomenological` | X, Y, Z with probability `p/3` each | `meas_ratio · p` (default `4p/3`) | `3n + mz + mx` |

A DEM object holds `dem.H` (detectors × faults), `dem.L` (observables × faults,
ordered as `k` logical-Z then `k` logical-X observables), `dem.priors`, and the
metadata `dem.info`.

### Your own matrices

Anything that can be written as independent binary faults works:

```python
dem = triage.DetectorErrorModel(H, L, priors)          # dense or scipy-sparse H, L
```

Optional keyword arguments attach structure, with the same meaning as in step 1:
`detector_types`, `fault_types` (integers below `num_node_types`),
`detector_coords`, `fault_coords` (integer arrays with one column per axis) and
`coord_axis_sizes`.

### From a Stim circuit

```python
import stim
circuit = stim.Circuit.from_file("memory.stim")
dem = triage.from_stim(circuit.detector_error_model())
```

Each `error(p)` instruction becomes one fault; instructions with identical
detector and observable sets are merged. This needs `pip install stim`.

### Check the DEM before training

```python
shots = triage.sample(dem, 1000, seed=0)
print(dem, "| mean faults per shot:", shots.errors.sum(axis=1).mean())
print("hard band:", triage.default_hard_band(dem))
```

## 3. The network

```python
model = triage.NeuralMP(dem, triage.NeuralMPConfig(hidden=64, rounds=10)).to("cuda")
print(model.num_parameters())
```

| Field | Meaning | Guidance |
|---|---|---|
| `hidden` | width χ of every node state | 64–128 was enough for all codes in the paper |
| `rounds` | number of message-passing rounds | the main accuracy knob; information travels one Tanner-graph edge per round |
| `tied` | share parameters across rounds | off in all released networks |
| `grad_checkpoint` | recompute activations in the backward pass | turn on for deep networks to save memory during training |

The network is bound to the graph of its DEM but not to the error rate: the
fault priors are an input, so one set of weights can be evaluated at any `p`.
The released networks range from 12 rounds (lifted-product code, 5 syndrome
rounds) to 96 rounds (mitten code, 8 syndrome rounds); see
[hyperparameters.md](hyperparameters.md). Cost grows linearly with `rounds`, so
start small and increase it while the probe keeps improving.

## 4. Training

```python
config = triage.TrainConfig(steps=3000, batch_size=64, lr=1e-3, eval_every=500)
trainer = triage.Trainer(model, config, symmetries=triage.translation_symmetries(dem))
history = trainer.fit()
triage.save_checkpoint("runs/my_code.pt", model, info={"p_train": 0.02})
```

Training data is sampled from the DEM on the fly; there is no dataset to
prepare. After `fit()` the model holds the best weights seen (the exponential
moving average of the weights at the best probe).

### What the trainer does

Every batch mixes three sources:

1. **Natural shots** sampled from the DEM at the training error rate.
2. **Hard-band shots** (`hard_frac` of the batch): shots whose number of faults
   is drawn uniformly from a band `[w_lo, w_hi]` in the upper tail of the
   fault-count distribution, sampled exactly at fixed weight. This is where the
   network makes most of its mistakes, and natural sampling rarely visits it.
   With `hard_band=None` the band is `[E + 1.24σ, E + 5.2σ]` of the fault count
   (`triage.default_hard_band`), which reproduces the bands used for the Kasai
   and mitten networks.
3. **Replayed mistakes** (up to `replay_frac` of the batch): shots the network
   decoded to the wrong logical class are stored in a mistake bank and replayed
   until the network has decoded them correctly `bank_evict_after` times in a
   row. If you pass `symmetries`, replayed shots are mapped through a random
   symmetry first.

The loss is the sum of three terms: a per-fault binary cross-entropy (positive
class weighted by `pos_weight`), a soft-parity cross-entropy on the logical
observables, and a soft-parity cross-entropy on the syndrome. The optimiser is
Muon for the hidden weight matrices and AdamW for everything else, with linear
warm-up, cosine decay and gradient clipping.

Every `eval_every` steps the trainer prints a **probe**: the fraction of fixed,
naturally sampled shots for which a single thresholded network pass does *not*
give the right logical class. This is a pessimistic number, since iterative
decoding and diversification come on top, but it is cheap and tracks progress.

### Hyperparameters worth changing

| Field | Default | When to change |
|---|---|---|
| `steps` | 20 000 | small codes converge in a few thousand steps; the paper's networks used 10⁴–10⁵ |
| `lr` | 3e-4 | 1e-3 works for small or shallow networks; lower it for fine-tuning |
| `batch_size` | 64 | limited by memory for deep networks |
| `hard_frac`, `hard_band` | 0.3, automatic | raise `hard_frac` (the LP network used 0.5) if the probe stalls |
| `replay_frac` | 0.35 | |
| `ema_decay` | 0.999 | lower for short runs |
| `eval_every`, `eval_shots` | 1000, 4096 | more shots give a less noisy model selection |

The values used for the released networks are in
[hyperparameters.md](hyperparameters.md).

### Choosing the training error rate

Train at an error rate where the network still makes mistakes: near the upper
end of the range you care about. The released networks were trained at a single
`p` (0.02 or 0.03) and evaluated from there down to the lowest rates in the
paper. A network trained at a very low `p` sees almost no informative shots.

### Symmetries

`triage.translation_symmetries(dem)` finds the coordinate translations that
leave the DEM invariant (check matrix and priors); it returns a group of order 1
when there are none, which is harmless. For anything else, build the
permutations yourself:

```python
group = triage.SymmetryGroup(dem, [(detector_perm, fault_perm, order), ...])
```

Each generator is a pair of index arrays with
`dem.H[detector_perm][:, fault_perm] == dem.H` and
`dem.priors[fault_perm] == dem.priors`, plus its order. This is checked on
construction, so an invalid symmetry raises an error instead of corrupting the
training data.

### From the command line

The example file exposes `build_dem(p)`, which is all `scripts/train.py` needs:

```bash
python scripts/train.py --dem examples/02_train_custom_code.py --p 0.02 --hidden 64 --rounds 8 --steps 3000 --lr 1e-3 --eval-every 500 --out runs/bb_72_12.pt
```

`--init runs/bb_72_12.pt` continues from an existing checkpoint, for example
with a lower learning rate or with more rounds of training data at a different
error rate.

## 5. Decoding and evaluation

```python
model = triage.load_checkpoint("runs/my_code.pt", build_dem(p=0.01))   # any error rate
decoder = triage.TriageDecoder(model, seed=0)

shots = triage.sample(model.dem, 10_000, seed=1)
result = decoder.decode(shots.syndromes)
print(result.summary())
print(triage.logical_error_rate(result.observables, shots.observables, rounds=3, k=code.k))
```

For real data, pass your measured detector outcomes as a `(shots, detectors)`
array of 0/1; `result.observables` is the predicted flip of each logical
observable and `result.corrections` the full fault configuration.

Monte-Carlo estimate with confidence intervals:

```bash
python scripts/evaluate.py --dem examples/02_train_custom_code.py --checkpoint runs/bb_72_12.pt --p 0.01 --shots 100000
```

### Decoder settings

`TriageDecoder(model, max_iterations=4, search=triage.SearchConfig())` uses the
settings of the released decoders ([hyperparameters.md](hyperparameters.md)). `SearchConfig` controls the diversification stage:

| Field | Default | Meaning |
|---|---|---|
| `pool` | 48 | faults ranked per confidence signal |
| `max_weight` | 3 | hypotheses flip 1 to `max_weight` faults of the pool |
| `num_per_weight` | 32 | random hypotheses per weight above 1 |
| `fallback_num` | 192 | 4-fault hypotheses tried when the main search finds nothing (0 disables) |
| `silent_threshold` | 4 | re-examine converged shots whose correction is much heavier than the first pass suggested (`None` disables) |

`search=None` gives iterative decoding alone. For a small code, a smaller pool
is usually enough; `result.stats` reports how often each stage ran, which tells
you where the remaining failures come from.

## Checklist

* `hx @ hz.T % 2` is zero and `code.k` is what you expect.
* `triage.sample(dem, ...)` gives a mean fault count of a few to a few hundred
  per shot. Far below one, there is nothing to learn at that `p`.
* The probe falls during training. If it does not move, lower `lr`; if it
  plateaus high, add `rounds`.
* After training, `result.consistent.mean()` should be close to 1 at the
  training error rate. Many `UNRESOLVED` shots mean the network needs more
  training or more rounds, not a larger search.
