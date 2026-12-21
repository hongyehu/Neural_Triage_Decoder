#!/usr/bin/env python
"""Monte-Carlo estimate of the logical error rate of a Triage decoder.

Released network at a chosen physical error rate:

    python scripts/evaluate.py --model lp_1122_148 --p 0.02 --shots 20000 --device cuda

Your own network (see docs/custom_code.md) -- pass a module that defines
``build_dem(p)`` together with the checkpoint written by the trainer:

    python scripts/evaluate.py --dem examples/my_code.py --checkpoint runs/my_code.pt --p 0.01

Reports the logical error rate per logical qubit per round after iterative
decoding alone and after the full pipeline (with diversification), with 95%
Clopper-Pearson intervals, and how the shots were routed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time

import numpy as np
import torch

import triage
from triage import pretrained
from triage.decoder import ROUTE_NAMES
from triage.metrics import error_rate_from_counts


def load_module(path):
    spec = importlib.util.spec_from_file_location("user_dem", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help=f"released network: one of {triage.list_pretrained()}")
    ap.add_argument("--dem", help="python file defining build_dem(p) (custom codes)")
    ap.add_argument("--checkpoint", help="checkpoint for --dem")
    ap.add_argument("--p", type=float, default=None, help="physical error rate (default: training value)")
    ap.add_argument("--shots", type=int, default=10_000)
    ap.add_argument("--chunk", type=int, default=1000, help="shots sampled and decoded at a time")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iterations", type=int, default=None)
    ap.add_argument("--no-search", action="store_true", help="iterative decoding only")
    ap.add_argument("--max-failures", type=int, default=None, help="stop once this many failures were seen")
    ap.add_argument("--out", help="write the result as JSON")
    args = ap.parse_args()

    if bool(args.model) == bool(args.dem):
        ap.error("give either --model or --dem (with --checkpoint)")
    if args.model:
        config = pretrained.load_config(args.model)
        model = triage.load_pretrained(args.model, p=args.p, device=args.device)
        search = None if args.no_search else pretrained.search_from_config(config)
        max_iterations = args.max_iterations or config["decoder"]["max_iterations"]
        temperature = config["decoder"]["temperature"]
    else:
        if args.p is None or not args.checkpoint:
            ap.error("--dem needs --checkpoint and --p")
        model = triage.load_checkpoint(args.checkpoint, load_module(args.dem).build_dem(args.p), device=args.device)
        search = None if args.no_search else triage.SearchConfig()
        max_iterations, temperature = args.max_iterations or 4, 1.0
    dem = model.dem
    rounds, k = dem.info.get("rounds"), dem.info.get("k")
    paper_metric = rounds is not None and k is not None and dem.num_observables == 2 * k
    decoder = triage.TriageDecoder(model, max_iterations=max_iterations, temperature=temperature,
                                   search=search, seed=args.seed)
    print(f"{dem} | p = {dem.info.get('p', args.p)} | {model.num_parameters():,} parameters on {model.device}")

    # failure counts [Z, X, any] for iterative decoding alone and for the full pipeline
    counts = {"iterative": np.zeros(3, dtype=np.int64), "triage": np.zeros(3, dtype=np.int64)}
    routes = np.zeros(len(ROUTE_NAMES), dtype=np.int64)
    failed_routes = np.zeros(len(ROUTE_NAMES), dtype=np.int64)      # route of the shots the full pipeline gets wrong
    single_pass = evaluations = done = 0
    split = k if paper_metric else dem.num_observables
    t0 = time.time()
    while done < args.shots:
        n = min(args.chunk, args.shots - done)
        shots = triage.sample(dem, n, seed=[args.seed, done])
        result = decoder.decode(shots.syndromes)
        for key, predicted in (("iterative", result.iterative_observables), ("triage", result.observables)):
            wrong = predicted != shots.observables
            wz, wx = wrong[:, :split].any(axis=1), wrong[:, split:].any(axis=1)
            counts[key] += [wz.sum(), wx.sum(), (wz | wx).sum()]
            if key == "triage":
                failed_routes += np.bincount(result.route[wz | wx], minlength=len(ROUTE_NAMES))
        routes += np.bincount(result.route, minlength=len(ROUTE_NAMES))
        single_pass += int((result.iterations <= 1).sum())
        evaluations += result.stats["forward_count"]
        done += n
        print(f"  {done:>9d} shots | failures: iterative {counts['iterative'][2]}, triage {counts['triage'][2]} "
              f"| {time.time() - t0:.0f}s", flush=True)
        if args.max_failures and counts["triage"][2] >= args.max_failures:
            break

    report = {"model": args.model or args.checkpoint, "p": dem.info.get("p", args.p), "shots": done,
              "seed": args.seed, "chunk": args.chunk, "max_iterations": max_iterations,
              "search": None if search is None else search.to_dict(),
              "routes": {ROUTE_NAMES[c]: int(v) for c, v in enumerate(routes)},
              "failures_by_route": {ROUTE_NAMES[c]: int(v) for c, v in enumerate(failed_routes)},
              "single_pass_fraction": single_pass / done, "network_evaluations_per_shot": evaluations / done}
    print(f"\nrouting: single pass {single_pass / done:.3%} | "
          + ", ".join(f"{ROUTE_NAMES[c]} {v / done:.4%}" for c, v in enumerate(routes))
          + f" | {evaluations / done:.2f} network evaluations per shot")
    print("failures by route: " + ", ".join(f"{ROUTE_NAMES[c]} {v}" for c, v in enumerate(failed_routes)))
    for key, label in (("iterative", "iterative decoding only"), ("triage", "Triage (full pipeline)   ")):
        if key == "triage" and search is None:
            continue
        fz, fx, fany = (int(v) for v in counts[key])
        if paper_metric:
            ler = error_rate_from_counts(done, fz, fx, rounds=rounds, k=k, failures=fany)
            report[key] = ler.to_dict()
            print(f"{label}: {ler}")
        else:
            lo, hi = triage.metrics.clopper_pearson(fany, done)
            report[key] = {"shots": done, "failures": fany, "rate": fany / done, "ci_low": lo, "ci_high": hi}
            print(f"{label}: word error rate {fany / done:.3e} (95% CI [{lo:.3e}, {hi:.3e}]), {fany} failures")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
