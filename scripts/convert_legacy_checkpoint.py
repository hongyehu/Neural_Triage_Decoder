#!/usr/bin/env python
"""Convert a checkpoint written by the original research code into the release format.

The tensors are copied unchanged; only the parameter names are mapped to those of
``triage.NeuralMP`` and the bookkeeping of the training scripts is dropped. The
target architecture and detector error model are taken from ``configs/<name>.json``
and the weights are loaded strictly, so a mismatch fails loudly.

    python scripts/convert_legacy_checkpoint.py OLD.pt --name kasai_1152_580

writes ``checkpoints/kasai_1152_580.pt`` and records its checksum in the config.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import triage
from triage import pretrained


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="legacy checkpoint (.pt)")
    ap.add_argument("--name", required=True, help="name of the config in configs/")
    ap.add_argument("--key", default="state_dict", help="entry of the legacy file holding the weights")
    args = ap.parse_args()

    config = pretrained.load_config(args.name)
    legacy = torch.load(args.source, map_location="cpu", weights_only=True)
    state = pretrained.convert_legacy_state_dict(legacy[args.key])

    arch = {k: config["network"][k] for k in ("hidden", "rounds", "coord_dim", "tied")}
    for new, old in (("hidden", "hidden"), ("rounds", "rounds"), ("coord_dim", "pos_coord_dim"), ("tied", "tied_rounds")):
        stored = legacy.get("decoder_kwargs", {}).get(old)
        if stored is not None and stored != arch[new]:
            raise SystemExit(f"architecture mismatch: config {new}={arch[new]}, checkpoint {old}={stored}")

    dem = pretrained.dem_from_config(config)
    model = triage.NeuralMP(dem, triage.NeuralMPConfig(**arch))
    model.load_state_dict(state, strict=True)
    if model.num_parameters() != config["network"]["parameters"]:
        raise SystemExit("parameter count differs from the config")

    out = pretrained.home() / "checkpoints" / config["checkpoint"]["file"]
    source_md5 = pretrained.md5sum(args.source)
    pretrained.save_checkpoint(out, model, info={
        "name": args.name, "code": config["code"]["name"], "noise": config["noise"], "source_md5": source_md5})

    config["checkpoint"].update(md5=pretrained.md5sum(out), source_md5=source_md5)
    path = pretrained.home() / "configs" / f"{args.name}.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"{args.name}: {model.num_parameters():,} parameters -> {out.name} (md5 {config['checkpoint']['md5']})")


if __name__ == "__main__":
    main()
