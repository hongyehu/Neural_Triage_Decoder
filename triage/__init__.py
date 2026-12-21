"""Triage: a neural decoder for high-rate quantum LDPC codes.

Pipeline: NeuralMP (message passing on the detector-error-model Tanner graph)
-> iterative decoding -> diversification (syndrome-flip search).

Typical use::

    import triage

    model = triage.load_pretrained("lp_1122_148", p=0.015)     # trained network on its DEM
    shots = triage.sample(model.dem, 1000, seed=0)             # sample the noise model
    result = triage.TriageDecoder(model).decode(shots.syndromes)
    print(triage.logical_error_rate(result.observables, shots.observables,
                                    rounds=model.dem.info["rounds"], k=model.dem.info["k"]))
"""
from .acceleration import AccelerationConfig
from . import codes, dem, metrics, symmetry
from .codes import CSSCode, KasaiCode, LiftedProductCode, MittenCode, get_code
from .decoder import TriageDecoder, TriageResult
from .dem import (
    DetectorErrorModel,
    build_dem,
    depolarizing_phenomenological,
    from_stim,
    independent_phenomenological,
)
from .diversification import SearchConfig
from .iterative import IterativeDecoder
from .losses import TriageLoss
from .metrics import logical_error_rate, word_error_rate
from .neuralmp import NeuralMP, NeuralMPConfig
from .pretrained import list_pretrained, load_checkpoint, load_config, load_pretrained, save_checkpoint
from .sampling import HardBandSampler, Shots, default_hard_band, sample
from .symmetry import SymmetryGroup, kasai_symmetries, translation_symmetries
from .training import TrainConfig, Trainer

__version__ = "1.0.0"

__all__ = [
    "codes", "dem", "metrics", "symmetry",
    "CSSCode", "LiftedProductCode", "KasaiCode", "MittenCode", "get_code",
    "DetectorErrorModel", "build_dem", "independent_phenomenological",
    "depolarizing_phenomenological", "from_stim",
    "Shots", "sample", "HardBandSampler", "default_hard_band",
    "NeuralMP", "NeuralMPConfig", "IterativeDecoder", "SearchConfig",
    "AccelerationConfig", "TriageDecoder", "TriageResult",
    "TriageLoss", "TrainConfig", "Trainer",
    "SymmetryGroup", "translation_symmetries", "kasai_symmetries",
    "logical_error_rate", "word_error_rate",
    "list_pretrained", "load_pretrained", "load_config", "load_checkpoint", "save_checkpoint",
    "__version__",
]
