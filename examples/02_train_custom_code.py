#!/usr/bin/env python
"""Set up a Triage decoder for your own code and train it from scratch.

    python examples/02_train_custom_code.py                  # a few minutes on a GPU, ~15 min on a laptop CPU
    python examples/02_train_custom_code.py --steps 500      # quick look: the network is still poor

The "custom" code here is the [[72, 12, 6]] bivariate-bicycle code, written down
directly from its defining polynomials -- replace `build_code` by your own check
matrices. The steps are the same for any code (docs/custom_code.md):

    1. code                 -> triage.CSSCode(hx, hz)          (optionally with structure)
    2. noise model          -> a DetectorErrorModel
    3. network + training   -> triage.NeuralMP, triage.Trainer
    4. decoding             -> triage.TriageDecoder

This file can also be passed to the command-line tools, which call `build_dem(p)`:

    python scripts/train.py --dem examples/02_train_custom_code.py --p 0.02 --rounds 8 --steps 3000 --lr 1e-3 --out runs/bb_72_12.pt
    python scripts/evaluate.py --dem examples/02_train_custom_code.py --checkpoint runs/bb_72_12.pt --p 0.01
"""
import argparse

import numpy as np
import torch

import triage
from triage.codes import DATA_A, DATA_B

ROUNDS = 3   # syndrome-extraction rounds of the memory experiment


# ---------------------------------------------------------------------------
# 1. The code
# ---------------------------------------------------------------------------
class BivariateBicycleCode(triage.CSSCode):
    """Hx = [A | B], Hz = [B^T | A^T] with A, B sums of monomials x^a y^b on an l x m torus.

    Only `hx` and `hz` are required: `triage.CSSCode(hx, hz)` is enough to get a
    working decoder. The four methods below are optional. They tell the network
    which nodes are equivalent, so that it can share parameters between them, and
    they let `triage.translation_symmetries` find the code's symmetries.
    """

    def __init__(self, l, m, a_terms, b_terms, name="bb"):
        self.l, self.m = l, m
        x = np.kron(np.roll(np.eye(l, dtype=int), 1, axis=1), np.eye(m, dtype=int))
        y = np.kron(np.eye(l, dtype=int), np.roll(np.eye(m, dtype=int), 1, axis=1))

        def poly(terms):
            mats = [np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(y, b) for a, b in terms]
            return sum(mats) % 2

        A, B = poly(a_terms), poly(b_terms)
        super().__init__(np.hstack([A, B]), np.hstack([B.T, A.T]), name=name)

    def _grid(self):                      # index i * m + j  ->  coordinates (i, j)
        i, j = np.meshgrid(np.arange(self.l), np.arange(self.m), indexing="ij")
        return np.stack([i.ravel(), j.ravel()], axis=1)

    def qubit_types(self):                # left and right qubit blocks play different roles
        half = self.l * self.m
        return np.concatenate([np.full(half, DATA_A), np.full(half, DATA_B)])

    def qubit_coords(self):
        return np.concatenate([self._grid(), self._grid()])

    def x_check_coords(self):
        return self._grid()

    def z_check_coords(self):
        return self._grid()

    def coord_axis_sizes(self):
        return (self.l, self.m)


def build_code() -> triage.CSSCode:
    # [[72, 12, 6]]: A = x^3 + y + y^2, B = y^3 + x + x^2 on a 6 x 6 torus
    return BivariateBicycleCode(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], name="bb_72_12")


# ---------------------------------------------------------------------------
# 2. The noise model
# ---------------------------------------------------------------------------
def build_dem(p: float) -> triage.DetectorErrorModel:
    """Detector error model at physical error rate p (also used by scripts/train.py and evaluate.py)."""
    return triage.depolarizing_phenomenological(build_code(), p, rounds=ROUNDS)


# Architecture used below; scripts/train.py and scripts/evaluate.py do not need it
# (a checkpoint stores its own architecture).
NETWORK = triage.NeuralMPConfig(hidden=64, rounds=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--p-train", type=float, default=0.02, help="physical error rate used for training")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/bb_72_12.pt")
    args = parser.parse_args()

    code = build_code()
    dem = build_dem(args.p_train)
    print(code)
    print(dem)

    # -----------------------------------------------------------------------
    # 3. Network and training
    # -----------------------------------------------------------------------
    model = triage.NeuralMP(dem, NETWORK).to(args.device)
    symmetries = triage.translation_symmetries(dem)          # verified on the DEM; may be empty
    config = triage.TrainConfig(
        steps=args.steps, batch_size=64, lr=1e-3, warmup_steps=100,
        hard_frac=0.3,              # 30% of each batch from the high-weight "hard band" ...
        hard_band=None,             # ... chosen automatically from the fault-count distribution
        replay_frac=0.35,           # up to 35% of each batch replayed from the mistake bank
        eval_every=500, eval_shots=4096, log_every=0, seed=args.seed,
    )
    trainer = triage.Trainer(model, config, symmetries=symmetries)
    trainer.fit()                                            # the model ends up with the best EMA weights
    triage.save_checkpoint(args.out, model, info={"code": code.name, "p_train": args.p_train, "rounds": ROUNDS})
    print(f"saved {args.out}\n")

    # -----------------------------------------------------------------------
    # 4. Decoding -- at the training error rate and below it, without retraining
    # -----------------------------------------------------------------------
    for p in (args.p_train, args.p_train / 2):
        model_p = triage.load_checkpoint(args.out, build_dem(p), device=args.device)
        shots = triage.sample(model_p.dem, 5000, seed=args.seed + 1)
        result = triage.TriageDecoder(model_p, seed=args.seed).decode(shots.syndromes)
        print(f"p = {p:g}")
        for label, predicted in (("iterative decoding", result.iterative_observables),
                                 ("Triage (full pipeline)", result.observables)):
            ler = triage.logical_error_rate(predicted, shots.observables, rounds=ROUNDS, k=code.k)
            print(f"  {label:<22}: {ler.failures:>4d} / {ler.shots} shots fail, "
                  f"per qubit per round {ler.epsilon:.2e} [{ler.ci_low:.2e}, {ler.ci_high:.2e}]")
        print("  " + result.summary())


if __name__ == "__main__":
    main()
