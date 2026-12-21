"""The Triage decoder: NeuralMP -> iterative decoding -> diversification.

Shots are routed by difficulty. Most are solved by a single network evaluation;
those with a non-zero residual syndrome get up to ``max_iterations`` evaluations;
only the few that remain unresolved (or look suspicious, see
:class:`~triage.diversification.SearchConfig`) pay for the syndrome-flip search.

    >>> decoder = TriageDecoder(model)
    >>> result = decoder.decode(shots.syndromes)
    >>> failures = (result.observables != shots.observables).any(axis=1)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .acceleration import AccelerationConfig, Accelerator
from .diversification import SearchConfig, SyndromeFlipSearch
from .iterative import IterativeDecoder
from .neuralmp import NeuralMP

# How each shot was resolved (TriageResult.route)
DIRECT = 0       # iterative decoding converged; accepted as is
VERIFIED = 1     # converged, silent-failure trigger fired, search found nothing better
SEARCH = 2       # correction supplied by the main syndrome-flip search
FALLBACK = 3     # correction supplied by the fallback (higher-weight) search
UNRESOLVED = 4   # no syndrome-consistent correction found; iterative output returned
ROUTE_NAMES = {DIRECT: "direct", VERIFIED: "verified", SEARCH: "search",
               FALLBACK: "fallback", UNRESOLVED: "unresolved"}


@dataclass
class TriageResult:
    corrections: np.ndarray   # (B, F) uint8  predicted faults
    observables: np.ndarray   # (B, K) uint8  predicted logical flips, L @ corrections
    consistent: np.ndarray    # (B,) bool     H @ corrections == syndrome
    route: np.ndarray         # (B,) int8     DIRECT / VERIFIED / SEARCH / FALLBACK / UNRESOLVED
    iterations: np.ndarray    # (B,) int64    network evaluations of the first decoding attempt
    iterative_observables: np.ndarray | None = None   # (B, K) prediction of iterative decoding alone
    stats: dict = field(default_factory=dict)

    def summary(self) -> str:
        n = max(len(self.route), 1)
        routes = ", ".join(f"{name} {np.mean(self.route == code):.3%}" for code, name in ROUTE_NAMES.items())
        one = np.mean((self.iterations <= 1) & (self.route == DIRECT)) if len(self.route) else 0.0
        return (f"{len(self.route)} shots | solved in one iteration {one:.2%} | routes: {routes} | "
                f"{self.stats.get('forward_count', 0) / n:.2f} network evaluations per shot")


class TriageDecoder:
    """Full decoding pipeline around a trained :class:`~triage.neuralmp.NeuralMP`.

    model : the network; its DEM (``model.dem``) defines the decoding problem.
    max_iterations, temperature : iterative-decoding parameters (paper: 4 and 1).
    search : diversification parameters; ``None`` stops after iterative decoding.
    seed : seeds the sampling in iterative decoding and the random hypotheses.
    batch_size : shots per network evaluation (default: from the model size).
    acceleration : None (reference), "ultra-fast", or an AccelerationConfig.
    """

    def __init__(self, model: NeuralMP, *, max_iterations: int = 4, temperature: float = 1.0,
                 search: SearchConfig | None = SearchConfig(), seed: int | None = None,
                 batch_size: int | None = None,
                 acceleration: AccelerationConfig | str | None = None):
        self.model = model
        self.dem = model.dem
        iterative_cls, search_cls = IterativeDecoder, SyndromeFlipSearch
        self.accelerator = None
        if acceleration is not None:
            if acceleration == "ultra-fast":
                acceleration = AccelerationConfig()
            if not isinstance(acceleration, AccelerationConfig):
                raise ValueError("Expected None, ultra-fast or an AccelerationConfig")
            self.accelerator = Accelerator(model, acceleration)
            if acceleration.lean:
                from .acceleration.iterative import LeanIterativeDecoder
                from .acceleration.search import LeanSearch
                iterative_cls, search_cls = LeanIterativeDecoder, LeanSearch
        self.iterative = iterative_cls(model, max_iterations=max_iterations, temperature=temperature,
                                       seed=seed, batch_size=batch_size)
        if self.accelerator is not None:
            self.iterative.forward = self.accelerator
        self.search_config = search
        self.search = None if search is None else search_cls(
            self.iterative, search, seed=None if seed is None else seed + 1)

    @torch.no_grad()
    def decode(self, syndromes: np.ndarray, shots_per_step: int = 1024) -> TriageResult:
        """Decode a batch of syndromes ``(B, D)``; processed ``shots_per_step`` shots at a time."""
        syndromes = np.ascontiguousarray(np.atleast_2d(syndromes), dtype=np.uint8)
        if syndromes.shape[1] != self.dem.num_detectors:
            raise ValueError(f"expected syndromes with {self.dem.num_detectors} detectors, got {syndromes.shape}")
        if self.accelerator is not None:
            self.accelerator.refresh()
        start = self.iterative.forward_count
        parts = [self._decode_step(syndromes[lo:lo + shots_per_step])
                 for lo in range(0, syndromes.shape[0], shots_per_step)]
        if not parts:
            parts = [(np.zeros((0, self.dem.num_faults), np.uint8), np.zeros(0, np.int8), np.zeros(0, np.int64),
                      0, np.zeros((0, self.dem.num_observables), np.uint8))]
        corrections = np.concatenate([p[0] for p in parts])
        route = np.concatenate([p[1] for p in parts])
        iterations = np.concatenate([p[2] for p in parts])
        consistent = ~(self.dem.syndromes(corrections) ^ syndromes).any(axis=1)
        stats = {name: int(np.sum(route == code)) for code, name in ROUTE_NAMES.items()}
        stats.update(shots=int(len(route)), forward_count=int(self.iterative.forward_count - start),
                     hypotheses=int(sum(p[3] for p in parts)))
        return TriageResult(corrections, self.dem.observables(corrections), consistent, route, iterations,
                            np.concatenate([p[4] for p in parts]), stats)

    def _decode_step(self, syndromes: np.ndarray):
        first = self.iterative.decode(syndromes, record=True)
        corrections = first.corrections.cpu().numpy()
        converged = first.converged.cpu().numpy()
        iterations = first.iterations.cpu().numpy()
        route = np.where(converged, DIRECT, UNRESOLVED).astype(np.int8)
        first_observables = self.dem.observables(corrections)
        cfg, search = self.search_config, self.search
        if search is None:
            return corrections, route, iterations, 0, first_observables

        silent = np.zeros(len(route), dtype=bool)
        if cfg.silent_threshold is not None:
            excess = (first.corrections.sum(dim=1) - (first.first_logits > 0).sum(dim=1)).cpu().numpy()
            silent = converged & (iterations >= 1) & (excess >= cfg.silent_threshold)
        gated = np.flatnonzero(~converged | silent)
        if gated.size == 0:
            return corrections, route, iterations, 0, first_observables

        sel = torch.from_numpy(gated).to(first.first_logits.device)
        logits = first.first_logits[sel].cpu().numpy()
        flips = first.late_flips[sel].cpu().numpy()
        out = search.run(syndromes[gated], logits, flips, stage="main")
        hypotheses = out.num_hypotheses
        net_weight = search.weights_of(first.corrections[sel])
        still = []
        for j, g in enumerate(gated):
            if converged[g]:           # silent trigger: the network's solution competes, and wins ties
                if out.found[j] and out.weight[j] < net_weight[j]:
                    corrections[g], route[g] = out.corrections[j], SEARCH
                else:
                    route[g] = VERIFIED
            elif out.found[j]:
                corrections[g], route[g] = out.corrections[j], SEARCH
            else:
                still.append(j)
        if still and cfg.fallback_num > 0:
            still = np.asarray(still)
            fb = search.run(syndromes[gated[still]], logits[still], flips[still], stage="fallback")
            hypotheses += fb.num_hypotheses
            for j, g in enumerate(gated[still]):
                if fb.found[j]:
                    corrections[g], route[g] = fb.corrections[j], FALLBACK
        return corrections, route, iterations, hypotheses, first_observables
