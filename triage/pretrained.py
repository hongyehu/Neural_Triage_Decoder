"""Checkpoints and the trained networks released with the paper.

Each released network is described by ``configs/<name>.json`` (code, noise model,
architecture, decoder settings, training hyperparameters) and stored in
``checkpoints/<name>.pt``.

    >>> from triage import load_pretrained, TriageDecoder
    >>> model = load_pretrained("lp_1122_148", p=0.015)
    >>> decoder = TriageDecoder(model)

A checkpoint is a plain ``torch.save`` dictionary holding only tensors and Python
primitives (loadable with ``weights_only=True``)::

    {"format": "triage-neuralmp-v1", "model": {hidden, rounds, coord_dim, tied},
     "state_dict": {...}, "info": {...}}

The repository root is located relative to this file, which works for a source
checkout or an editable install (``pip install -e .``). Set the environment
variable ``TRIAGE_HOME`` to point somewhere else.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import torch

from .codes import get_code
from .dem import DetectorErrorModel, build_dem
from .diversification import SearchConfig
from .neuralmp import NeuralMP, NeuralMPConfig

FORMAT = "triage-neuralmp-v1"


def home() -> Path:
    return Path(os.environ.get("TRIAGE_HOME", Path(__file__).resolve().parent.parent))


def list_pretrained() -> list[str]:
    """Names of the released networks (one per ``configs/*.json``)."""
    return sorted(p.stem for p in (home() / "configs").glob("*.json"))


def load_config(name: str) -> dict:
    path = home() / "configs" / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no config {path}; available: {list_pretrained()}")
    return json.loads(path.read_text())


def dem_from_config(config: dict, p: float | None = None) -> DetectorErrorModel:
    """Build the code and its detector error model as specified by a config."""
    noise = dict(config["noise"])
    p_train = noise.pop("p_train")
    return build_dem(get_code(config["code"]["name"]), noise.pop("model"),
                     p_train if p is None else p, noise.pop("rounds"), **noise)


def search_from_config(config: dict) -> SearchConfig:
    return SearchConfig(**config["decoder"]["search"])


def load_pretrained(name: str, p: float | None = None, device="cpu", verify: bool = True) -> NeuralMP:
    """Build a released network on its DEM at physical error rate ``p`` and load its weights.

    ``p`` defaults to the error rate the network was trained at. The number of
    rounds is fixed by the checkpoint. The returned model is in eval mode.
    """
    config = load_config(name)
    path = home() / "checkpoints" / config["checkpoint"]["file"]
    if verify and md5sum(path) != config["checkpoint"]["md5"]:
        raise ValueError(f"{path}: checksum mismatch (corrupted or outdated file)")
    return load_checkpoint(path, dem_from_config(config, p), device=device)


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------
def save_checkpoint(path, model: NeuralMP, info: dict | None = None) -> None:
    """Save the weights and architecture of ``model`` (plus free-form JSON-like ``info``)."""
    payload = {
        "format": FORMAT,
        "model": model.config.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "info": dict(info or {}),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, dem: DetectorErrorModel, device="cpu") -> NeuralMP:
    """Rebuild a :class:`NeuralMP` on ``dem`` from a checkpoint written by :func:`save_checkpoint`.

    ``dem`` must have the same structure (node types, coordinate axes) as the DEM
    the network was trained on; its priors may differ.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} checkpoint")
    model_cfg = {k: v for k, v in payload["model"].items() if k != "grad_checkpoint"}
    model = NeuralMP(dem, NeuralMPConfig(**model_cfg))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def md5sum(path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Legacy checkpoints
# ---------------------------------------------------------------------------
def convert_legacy_state_dict(state_dict: dict) -> dict:
    """Rename the parameters of a checkpoint written by the original research code.

    The tensors are unchanged; only the keys move to the names used by
    :class:`~triage.neuralmp.NeuralMP`.
    """
    out = {}
    for key, value in state_dict.items():
        key = key[4:] if key.startswith("net.") else key
        key = key.replace("graph_enc.lattice_enc.embs.", "coord_emb.")
        key = key.replace("graph_enc.lattice_enc.proj.", "coord_proj.")
        key = key.replace("graph_enc.", "")
        key = key.replace("syndrome_enc.enc.", "syndrome_proj.")
        key = key.replace("heads.node.out.", "readout.")
        key = re.sub(r"^mp_layers?\.(\d+)\.prop\.node_type_emb\.", r"rounds.\1.source_type.", key)
        key = re.sub(r"^mp_layers?\.(\d+)\.bit_update\.", r"rounds.\1.fault_update.", key)
        key = re.sub(r"^mp_layers?\.(\d+)\.check_update\.", r"rounds.\1.detector_update.", key)
        key = key.replace(".mlp.0.", ".lin1.").replace(".mlp.2.", ".lin2.")
        out[key] = value
    return out
