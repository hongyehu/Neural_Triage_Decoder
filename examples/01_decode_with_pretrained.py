#!/usr/bin/env python
"""Load a released Triage decoder and decode freshly sampled shots.

    python examples/01_decode_with_pretrained.py                       # LP code, CPU, ~1-3 min
    python examples/01_decode_with_pretrained.py --model kasai_1152_580 --device cuda --shots 2000

The script walks through the three stages of the decoder on the same shots:
a single NeuralMP pass, iterative decoding, and the full pipeline with
diversification. See docs/pretrained_models.md.
"""
import argparse

import numpy as np
import torch

import triage

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", default="lp_1122_148", choices=triage.list_pretrained())
parser.add_argument("--p", type=float, default=None, help="physical error rate (default: the training value)")
parser.add_argument("--shots", type=int, default=200)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

# 1. The network comes bound to its detector error model (DEM): the code, the noise
#    model and the number of rounds are fixed by the checkpoint, the error rate p is free.
model = triage.load_pretrained(args.model, p=args.p, device=args.device)
dem = model.dem
rounds, k = dem.info["rounds"], dem.info["k"]
print(f"model   : {args.model}  ({model.num_parameters():,} parameters, chi = {model.config.hidden}, "
      f"{model.config.rounds} message-passing rounds)")
print(f"problem : {dem}, p = {dem.info['p']}, {rounds} rounds, k = {k}")

# 2. Sample shots from the noise model. A decoder only ever sees `shots.syndromes`;
#    `shots.observables` (the true logical flips) is used for scoring.
shots = triage.sample(dem, args.shots, seed=args.seed)
print(f"shots   : {len(shots)}, on average {shots.errors.sum(axis=1).mean():.0f} faults and "
      f"{shots.syndromes.sum(axis=1).mean():.0f} triggered detectors per shot\n")


def report(label, predicted_observables):
    ler = triage.logical_error_rate(predicted_observables, shots.observables, rounds=rounds, k=k)
    print(f"{label:<22}: {ler.failures:>4d} / {ler.shots} shots fail   "
          f"(per qubit per round: {ler.epsilon:.2e}, 95% CI up to {ler.ci_high:.2e})")


# 3a. One NeuralMP pass: logits -> thresholded fault estimate.
logits = model.predict_logits(shots.syndromes)                     # (shots, faults)
single = (logits > 0).to(torch.uint8).cpu().numpy()
solved = ~(dem.syndromes(single) ^ shots.syndromes).any(axis=1)     # reproduces the syndrome?
print(f"single pass explains the syndrome of {solved.mean():.1%} of the shots")
report("single pass", dem.observables(single))

# 3b. Iterative decoding only: feed the residual syndrome back, up to 4 times.
iterative = triage.TriageDecoder(model, search=None, seed=args.seed).decode(shots.syndromes)
print(f"iterative decoding explains {iterative.consistent.mean():.1%} "
      f"(histogram of iterations used: {np.bincount(iterative.iterations, minlength=5)[1:].tolist()})")
report("iterative decoding", iterative.observables)

# 3c. Full Triage decoder: iterative decoding + diversification on the hard shots.
decoder = triage.TriageDecoder(model, seed=args.seed)
result = decoder.decode(shots.syndromes)
report("Triage (full pipeline)", result.observables)
print("\n" + result.summary())
