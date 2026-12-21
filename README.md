# Neural Triage Decoder

Reference implementation and trained networks for

> **Fast and accurate neural triage decoding of ultra-high-rate quantum LDPC codes**<br>
> Hong-Ye Hu, Zhenlai Wang, Binzhao Luo, Tao Xiang and Chen Zhao<br>
> [arXiv:2610.40490](https://arxiv.org/abs/2610.40490)

Triage is a neural decoder for high-rate quantum LDPC codes. It uses syndrome
consistency to decide how much computation each shot gets:

| Stage | What it does | When it runs |
|---|---|---|
| 1. **NeuralMP** | one pass of a message-passing network on the Tanner graph of the detector error model proposes a correction | every shot |
| 2. **Iterative decoding** | the same network decodes the residual syndrome again, up to 4 passes in total | while the correction does not reproduce the syndrome |
| 3. **Diversification** | a syndrome-flip search over the network's least confident faults; the most likely correction that reproduces the syndrome wins | the small fraction of shots that stage 2 leaves inconsistent |

This repository contains

* [`triage/`](triage): the decoder as a small Python package (PyTorch);
* [`checkpoints/`](checkpoints): three trained networks, for the
  [[1122, 148]] lifted-product code, the [[1152, 580]] Kasai code and the
  [[300, 60]] mitten code;
* [`configs/`](configs) and [`docs/hyperparameters.md`](docs/hyperparameters.md):
  the architecture, decoder settings and training hyperparameters of each
  network;
* examples and guides for [using the trained networks](docs/pretrained_models.md)
  and for [training a decoder for your own code](docs/custom_code.md).

## Installation

```bash
git clone https://github.com/hongyehu/Neural_Triage_Decoder.git
```

```bash
cd Neural_Triage_Decoder
```

```bash
pip install -e .
```

Requirements: Python ≥ 3.10, PyTorch ≥ 2.2, NumPy, SciPy. A GPU is optional for
the lifted-product network and recommended for the other two. The trained
weights are part of the repository (50 MB in total); no download step is needed.

## Quick start

```python
import triage

model = triage.load_pretrained("lp_1122_148", p=0.02)     # NeuralMP bound to its detector error model
decoder = triage.TriageDecoder(model, seed=0)             # iterative decoding + diversification

shots = triage.sample(model.dem, 1000, seed=1)            # errors, syndromes, logical observables
result = decoder.decode(shots.syndromes)                  # the decoder only sees the syndromes

print(result.summary())
print(triage.logical_error_rate(result.observables, shots.observables,
                                rounds=model.dem.info["rounds"], k=model.dem.info["k"]))
```

Or run the commented walk-through:

```bash
python examples/01_decode_with_pretrained.py
```

## Released networks

| Name | Code | Noise model | Syndrome rounds | Width × depth | Parameters |
|---|---|---|---|---|---|
| `lp_1122_148` | lifted product [[1122, 148, d ≤ 20]] | independent X/Z, phenomenological | 5 | 128 × 12 | 1.2 M |
| `kasai_1152_580` | Kasai [[1152, 580, d ≤ 12]] | depolarizing, phenomenological | 8 | 64 × 80 | 2.0 M |
| `mitten_300_60` | mitten [[300, 60, 14]] | depolarizing, phenomenological | 8 | 128 × 96 | 9.6 M |

Each network was trained at one physical error rate and can be evaluated at any
other, because the fault priors are an input of the network.
[`docs/hyperparameters.md`](docs/hyperparameters.md) lists every setting;
[`docs/pretrained_models.md`](docs/pretrained_models.md) describes the API, the
output fields and reference error rates.

```bash
python scripts/evaluate.py --model kasai_1152_580 --p 0.02 --shots 50000 --device cuda
```

## Your own code

A decoder needs a detector error model; for a CSS code and phenomenological
noise that is two lines:

```python
code = triage.CSSCode(hx, hz)                                        # your check matrices
dem = triage.depolarizing_phenomenological(code, p=0.02, rounds=3)

model = triage.NeuralMP(dem, triage.NeuralMPConfig(hidden=64, rounds=8))
triage.Trainer(model, triage.TrainConfig(steps=3000, lr=1e-3, eval_every=500)).fit()
result = triage.TriageDecoder(model).decode(syndromes)
```

[`docs/custom_code.md`](docs/custom_code.md) explains each step (including DEMs
from raw matrices or from Stim), and
[`examples/02_train_custom_code.py`](examples/02_train_custom_code.py) trains and
evaluates a decoder for the [[72, 12, 6]] bivariate-bicycle code from scratch:

```bash
python examples/02_train_custom_code.py
```

## Repository layout

```
triage/
  codes/               CSS codes: generic CSSCode, lifted product, Kasai, mitten
  dem.py               detector error models and noise-model builders
  sampling.py          shot sampling and the hard-band sampler
  neuralmp.py          the NeuralMP network
  iterative.py         iterative decoding
  diversification.py   syndrome-flip search
  decoder.py           TriageDecoder, the full pipeline
  losses.py            training loss
  symmetry.py          symmetry groups for data augmentation
  training.py          trainer: hard-band sampling, mistake bank, Muon + AdamW, EMA
  metrics.py           logical error rates and confidence intervals
  pretrained.py        loading and saving networks
configs/               hyperparameters of the released networks (one JSON per code)
checkpoints/           trained weights
docs/                  hyperparameters.md, pretrained_models.md, custom_code.md
examples/              01_decode_with_pretrained.py, 02_train_custom_code.py
scripts/               evaluate.py, train.py, convert_legacy_checkpoint.py
tests/                 pytest suite
```

## Scope

The default path uses PyTorch FP32 sparse matrix products. An optional
[ultra-fast inference backend](docs/acceleration.md) accelerates the same model and
search pipeline.

```python
import triage

model = triage.load_pretrained("lp_1122_148", p=0.02, device="cuda")
shots = triage.sample(model.dem, 64, seed=0)
decoder = triage.TriageDecoder(model, seed=1, acceleration="ultra-fast")
result = decoder.decode(shots.syndromes, shots_per_step=64)
print(result.summary(), decoder.accelerator.stats())
```

## Tests

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

## Citation

```bibtex
@article{hu2026triage,
  title   = {Fast and accurate neural triage decoding of ultra-high-rate quantum LDPC codes},
  author  = {Hu, Hong-Ye and Wang, Zhenlai and Luo, Binzhao and Xiang, Tao and Zhao, Chen},
  journal = {arXiv preprint arXiv:2610.40490},
  year    = {2026}
}
```

## Licence

MIT, see [LICENSE](LICENSE). The parity-check matrices of the mitten codes in
[`triage/codes/data/mitten/`](triage/codes/data/mitten) are third-party data
distributed under their own MIT licence; see the notice in that directory.
