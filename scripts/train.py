#!/usr/bin/env python
"""Train a NeuralMP network.

Re-train one of the paper's networks with the hyperparameters recorded in
``configs/`` (values that were not recorded fall back to the trainer defaults):

    python scripts/train.py --model kasai_1152_580 --device cuda --out runs/kasai.pt

Train on your own code -- pass a python file that defines ``build_dem(p)``
(see examples/02_train_custom_code.py and docs/custom_code.md):

    python scripts/train.py --dem examples/02_train_custom_code.py --p 0.02 \\
        --hidden 64 --rounds 8 --steps 3000 --lr 1e-3 --out runs/bb_72_12.pt

The best snapshot (exponential moving average of the weights, selected by the
probe) is written to ``--out`` every time the probe improves, so an interrupted
run keeps its best network. ``--init`` warm-starts from an existing checkpoint.
"""
from __future__ import annotations

import argparse
import importlib.util

import torch

import triage
from triage import pretrained


def load_module(path):
    spec = importlib.util.spec_from_file_location("user_dem", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help=f"paper network to re-train: one of {triage.list_pretrained()}")
    ap.add_argument("--dem", help="python file defining build_dem(p) (custom codes)")
    ap.add_argument("--p", type=float, help="training error rate (default for --model: the recorded value)")
    ap.add_argument("--out", required=True, help="checkpoint to write")
    ap.add_argument("--init", help="checkpoint to warm-start from")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # architecture
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--rounds", type=int, help="message-passing rounds")
    ap.add_argument("--tied", action="store_true", help="share parameters across rounds")
    ap.add_argument("--grad-checkpoint", action="store_true", help="trade compute for memory in deep networks")
    # optimisation
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--optimizer", choices=["muon", "adamw"])
    ap.add_argument("--warmup-steps", type=int)
    ap.add_argument("--ema-decay", type=float)
    # data
    ap.add_argument("--hard-frac", type=float, help="fraction of each batch drawn from the hard band")
    ap.add_argument("--hard-band", type=int, nargs=2, metavar=("LO", "HI"), help="fault-count band (default: automatic)")
    ap.add_argument("--replay-frac", type=float, help="fraction of each batch replayed from the mistake bank")
    ap.add_argument("--no-augment", action="store_true", help="do not use symmetries of the detector error model")
    # probe
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--eval-shots", type=int)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    if bool(args.model) == bool(args.dem):
        ap.error("give either --model or --dem")

    train = {}
    arch = {"hidden": 64, "rounds": 16, "coord_dim": 8, "tied": False}
    code = None
    if args.model:
        config = pretrained.load_config(args.model)
        arch = {k: config["network"][k] for k in arch}
        recorded = config["training"]
        fields = triage.TrainConfig.__dataclass_fields__
        train = {k: v for k, v in recorded.items() if k in fields and v is not None}
        missing = sorted(k for k, v in recorded.items() if k in fields and v is None)
        if missing:
            print(f"not recorded for {args.model}, using trainer defaults: {', '.join(missing)}")
        if train.get("hard_band"):
            train["hard_band"] = tuple(train["hard_band"])
        p = args.p if args.p is not None else recorded["p_train"]
        dem = pretrained.dem_from_config(config, p)
        code = triage.get_code(config["code"]["name"])
        arch["grad_checkpoint"] = bool(recorded.get("grad_checkpoint", False))
    else:
        if args.p is None:
            ap.error("--dem needs --p")
        p = args.p
        dem = load_module(args.dem).build_dem(p)

    for key in ("hidden", "rounds"):
        if getattr(args, key) is not None:
            arch[key] = getattr(args, key)
    arch["tied"] = arch["tied"] or args.tied
    arch["grad_checkpoint"] = arch.get("grad_checkpoint", False) or args.grad_checkpoint
    for key in ("steps", "batch_size", "lr", "optimizer", "warmup_steps", "ema_decay", "hard_frac",
                "replay_frac", "eval_every", "eval_shots", "seed"):
        if getattr(args, key) is not None:
            train[key] = getattr(args, key)
    if args.hard_band:
        train["hard_band"] = tuple(args.hard_band)
    elif args.p is not None and args.model and args.p != config["training"]["p_train"]:
        train.pop("hard_band", None)        # the recorded band belongs to the recorded error rate
    train_config = triage.TrainConfig(**train)

    if args.init:
        model = triage.load_checkpoint(args.init, dem, device=args.device)
        model.config.grad_checkpoint = arch["grad_checkpoint"]
        print(f"warm start from {args.init}")
    else:
        model = triage.NeuralMP(dem, triage.NeuralMPConfig(**arch)).to(args.device)

    symmetries = None
    if not args.no_augment:
        if isinstance(code, triage.KasaiCode):
            symmetries = triage.kasai_symmetries(code, dem)
        elif not isinstance(code, triage.MittenCode):
            symmetries = triage.translation_symmetries(dem)

    print(dem)
    print(f"architecture: {model.config.to_dict()}")
    print(f"training    : {train_config.to_dict()}")
    info = {"p_train": p, "training": train_config.to_dict(), "dem": dem.name}

    def on_best(state, step, metric):
        current = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        triage.save_checkpoint(args.out, model, info={**info, "step": step, "probe": metric})
        model.load_state_dict(current)

    history = triage.Trainer(model, train_config, symmetries=symmetries).fit(on_best=on_best)
    if not history.evals:           # no probe was run: save the final (EMA) weights
        triage.save_checkpoint(args.out, model, info=info)
    print(f"best probe {history.best_metric:.5f} at step {history.best_step}; "
          f"saved {args.out} ({history.wall_time / 60:.1f} min)")


if __name__ == "__main__":
    main()
