"""Training NeuralMP (paper, Methods B).

The recipe has four ingredients on top of plain supervised learning on sampled
shots:

1. **Hard-band sampling** -- part of every batch is conditioned on an unusually
   large number of faults (:class:`~triage.sampling.HardBandSampler`).
2. **Mistake bank** -- shots whose thresholded prediction gives a wrong logical
   outcome are stored and replayed in later batches until the network gets them
   right ``evict_after`` times in a row (:class:`MistakeBank`).
3. **Symmetry augmentation** -- replayed shots are mapped through a random
   symmetry of the DEM (:mod:`triage.symmetry`).
4. **Muon + EMA** -- hidden weight matrices are updated with Muon
   (orthogonalised momentum), all other parameters with AdamW at ``lr / 15``; an
   exponential moving average of the weights is what gets evaluated and saved.

Every ``eval_every`` steps the EMA weights are probed on a fixed set of natural
shots (single network pass, thresholded) and the best snapshot is kept.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from .losses import TriageLoss
from .neuralmp import NeuralMP
from .sampling import HardBandSampler, default_hard_band, sample
from .symmetry import SymmetryGroup


@dataclass
class TrainConfig:
    """Training hyperparameters. Defaults follow the from-scratch recipe of the paper's networks."""

    steps: int = 20_000
    batch_size: int = 64
    lr: float = 3e-4
    optimizer: str = "muon"            # "muon" (Muon + AdamW hybrid) or "adamw"
    weight_decay: float = 0.01
    warmup_steps: int = 200            # linear warm-up, then cosine decay to zero
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    # loss
    pos_weight: float = 8.0
    logical_weight: float = 1.0
    syndrome_weight: float = 1.0
    # hard-band sampling
    hard_frac: float = 0.3
    hard_band: tuple[int, int] | None = None   # (w_lo, w_hi); None -> sampling.default_hard_band
    # mistake bank
    replay_frac: float = 0.35
    bank_capacity: int = 100_000
    bank_evict_after: int = 5
    bank_max_draw_frac: float | None = 0.1     # replay at most this fraction of the bank per batch
    # probe
    eval_every: int = 1000
    eval_shots: int = 4096
    log_every: int = 100
    seed: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hard_band"] = None if self.hard_band is None else list(self.hard_band)
        return d


class MistakeBank:
    """FIFO store of shots the network got logically wrong, with graduation."""

    def __init__(self, capacity: int = 100_000, evict_after: int = 5):
        self.capacity, self.evict_after = int(capacity), int(evict_after)
        self.syndromes = self.errors = self.streak = None
        self.num_added = self.num_graduated = 0

    def __len__(self) -> int:
        return 0 if self.syndromes is None else self.syndromes.shape[0]

    def add(self, syndromes: np.ndarray, errors: np.ndarray) -> None:
        streak = np.zeros(syndromes.shape[0], dtype=np.int16)
        if self.syndromes is None:
            self.syndromes, self.errors, self.streak = syndromes.copy(), errors.copy(), streak
        else:
            self.syndromes = np.concatenate([self.syndromes, syndromes])
            self.errors = np.concatenate([self.errors, errors])
            self.streak = np.concatenate([self.streak, streak])
        self.num_added += syndromes.shape[0]
        extra = len(self) - self.capacity
        if extra > 0:       # drop the oldest
            self.syndromes, self.errors, self.streak = (
                self.syndromes[extra:], self.errors[extra:], self.streak[extra:])

    def draw(self, n: int, rng: np.random.Generator):
        idx = rng.choice(len(self), size=min(n, len(self)), replace=False)
        return idx, self.syndromes[idx], self.errors[idx]

    def report(self, idx: np.ndarray, correct: np.ndarray) -> None:
        """Update the streak of replayed rows; rows answered correctly ``evict_after`` times in a row leave."""
        self.streak[idx[correct]] += 1
        self.streak[idx[~correct]] = 0
        keep = self.streak < self.evict_after
        self.num_graduated += int((~keep).sum())
        self.syndromes, self.errors, self.streak = self.syndromes[keep], self.errors[keep], self.streak[keep]


def _orthogonalize(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration towards the nearest semi-orthogonal matrix (Muon coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.mT if tall else X).to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Muon for parameter groups with ``use_muon=True``, AdamW (decoupled decay) for the others."""

    def __init__(self, groups):
        super().__init__(groups, dict(lr=1e-3, weight_decay=0.0, momentum=0.95, use_muon=False,
                                      betas=(0.9, 0.999), eps=1e-8))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if group["use_muon"]:
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(p.grad)
                    buf = state["buf"].mul_(group["momentum"]).add_(p.grad)
                    update = _orthogonalize(p.grad.add(buf, alpha=group["momentum"]))   # Nesterov
                    scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
                else:
                    if "m" not in state:
                        state["m"], state["v"], state["t"] = torch.zeros_like(p), torch.zeros_like(p), 0
                    b1, b2 = group["betas"]
                    state["t"] += 1
                    state["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    state["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    m_hat = state["m"] / (1 - b1 ** state["t"])
                    v_hat = state["v"] / (1 - b2 ** state["t"])
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(group["eps"]), value=-lr)


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if config.optimizer != "muon":
        raise ValueError(f"unknown optimizer {config.optimizer!r} (use 'muon' or 'adamw')")
    # Muon: weight matrices of hidden linear layers. AdamW: embeddings, biases, norms and
    # the rank-one input / output projections.
    muon = {id(m.weight) for m in model.modules()
            if isinstance(m, nn.Linear) and min(m.weight.shape) >= 4}
    params = list(model.parameters())
    return MuonAdamW([
        {"params": [p for p in params if id(p) in muon], "use_muon": True, "lr": config.lr,
         "weight_decay": config.weight_decay},
        {"params": [p for p in params if id(p) not in muon], "use_muon": False, "lr": config.lr / 15,
         "weight_decay": config.weight_decay},
    ])


@dataclass
class TrainHistory:
    losses: list = field(default_factory=list)   # (step, total, terms)
    evals: list = field(default_factory=list)    # (step, probe metric)
    best_step: int = 0
    best_metric: float = float("inf")
    wall_time: float = 0.0


class Trainer:
    """Trains a :class:`~triage.neuralmp.NeuralMP` on its own DEM.

    symmetries : optional :class:`~triage.symmetry.SymmetryGroup` applied to replayed shots.
    log : callable receiving progress lines (``None`` silences the trainer).

    After :meth:`fit` the model holds the best EMA weights seen by the probe.
    """

    def __init__(self, model: NeuralMP, config: TrainConfig | None = None, *,
                 symmetries: SymmetryGroup | None = None, log=print):
        self.model = model
        self.dem = model.dem
        self.config = config = config or TrainConfig()
        self.symmetries = symmetries
        self.log = log or (lambda msg: None)
        self.device = model.device
        band = config.hard_band or default_hard_band(self.dem)
        self.hard_band = (int(band[0]), int(band[1]))
        self.sampler = HardBandSampler(self.dem, hard_frac=config.hard_frac,
                                       w_lo=self.hard_band[0], w_hi=self.hard_band[1])
        self.loss = TriageLoss(self.dem, pos_weight=config.pos_weight, logical_weight=config.logical_weight,
                               syndrome_weight=config.syndrome_weight).to(self.device)
        self.optimizer = build_optimizer(model, config)
        self.bank = MistakeBank(config.bank_capacity, config.bank_evict_after) if config.replay_frac > 0 else None
        self.ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if config.ema_decay else None

    # -- pieces -----------------------------------------------------------------
    def _lr_factor(self, step: int) -> float:
        cfg = self.config
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    def _update_ema(self, step: int) -> None:
        # warm-up: early on the average follows the weights closely instead of the random initialisation
        d = min(self.config.ema_decay, (1 + step) / (10 + step))
        for k, v in self.model.state_dict().items():
            self.ema[k].mul_(d).add_(v.detach(), alpha=1 - d)

    @torch.no_grad()
    def probe(self, state: dict | None, shots) -> float:
        """Single-pass word error rate of ``state`` (default: current weights) on ``shots``.

        If every shot fails the mean per-observable error rate is added, so that the
        metric still orders checkpoints early in training.
        """
        model = self.model
        backup = None
        if state is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(state)
        model.eval()
        try:
            hard = (model.predict_logits(shots.syndromes) > 0).to(torch.uint8).cpu().numpy()
        finally:
            if backup is not None:
                model.load_state_dict(backup)
            model.train()
        wrong = self.dem.observables(hard) != shots.observables
        word = float(wrong.any(axis=1).mean())
        return word if word < 1.0 else 1.0 + float(wrong.mean())

    # -- main loop --------------------------------------------------------------
    def fit(self, on_best=None) -> TrainHistory:
        """Run the training loop. ``on_best(state_dict, step, metric)`` is called on every new best probe."""
        cfg, dem, model = self.config, self.dem, self.model
        rng = np.random.default_rng([cfg.seed, 1])
        replay_rng = np.random.default_rng([cfg.seed, 2])
        probe_shots = sample(dem, cfg.eval_shots, seed=[cfg.seed, 3]) if cfg.eval_every else None
        base_lrs = [g["lr"] for g in self.optimizer.param_groups]
        history = TrainHistory()
        best_state = None
        t0 = time.time()
        self.log(f"training {model.num_parameters():,} parameters on {self.device} | "
                 f"hard band {self.hard_band} ({cfg.hard_frac:.0%} of each batch) | "
                 f"symmetry group order {self.symmetries.order if self.symmetries else 1}")
        model.train()
        for step in range(cfg.steps):
            # ---- assemble the batch: fresh shots + replayed mistakes ----
            n_replay = 0
            if self.bank is not None and len(self.bank) > 0:
                n_replay = min(int(round(cfg.batch_size * cfg.replay_frac)), len(self.bank))
                if cfg.bank_max_draw_frac is not None:
                    n_replay = min(n_replay, int(math.floor(len(self.bank) * cfg.bank_max_draw_frac + 1e-9)))
            n_fresh = cfg.batch_size - n_replay
            errors = self.sampler.sample_errors(n_fresh, rng)
            syndromes = dem.syndromes(errors)
            if n_replay:
                idx, r_syn, r_err = self.bank.draw(n_replay, replay_rng)
                if self.symmetries is not None:
                    r_syn, r_err = self.symmetries.apply(replay_rng, r_syn, r_err)
                errors = np.concatenate([errors, r_err])
                syndromes = np.concatenate([syndromes, r_syn])
            observables = dem.observables(errors)

            # ---- optimisation step ----
            syn_t = torch.from_numpy(np.ascontiguousarray(syndromes)).to(self.device)
            logits = model(syn_t)
            total, terms = self.loss(
                logits, torch.from_numpy(errors).float().to(self.device), syn_t.float(),
                torch.from_numpy(observables).float().to(self.device))
            factor = self._lr_factor(step)
            for group, base in zip(self.optimizer.param_groups, base_lrs):
                group["lr"] = base * factor
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            self.optimizer.step()
            if self.ema is not None:
                self._update_ema(step)
            history.losses.append((step + 1, float(total.detach()), terms))

            # ---- mistake bank bookkeeping ----
            if self.bank is not None:
                hard = (logits.detach() > 0).to(torch.uint8).cpu().numpy()
                wrong = (dem.observables(hard) != observables).any(axis=1)
                if n_replay:
                    self.bank.report(idx, ~wrong[n_fresh:])
                if wrong[:n_fresh].any():
                    self.bank.add(syndromes[:n_fresh][wrong[:n_fresh]], errors[:n_fresh][wrong[:n_fresh]])

            # ---- logging and probing ----
            done = step + 1
            if cfg.eval_every and (done % cfg.eval_every == 0 or done == cfg.steps):
                metric = self.probe(self.ema, probe_shots)
                history.evals.append((done, metric))
                if metric < history.best_metric:
                    history.best_metric, history.best_step = metric, done
                    source = self.ema if self.ema is not None else model.state_dict()
                    best_state = {k: v.detach().clone() for k, v in source.items()}
                    if on_best is not None:
                        on_best(best_state, done, metric)
                bank = f" | bank {len(self.bank)}" if self.bank is not None else ""
                self.log(f"[{done}/{cfg.steps}] loss {float(total.detach()):.4f} | probe {metric:.5f} "
                         f"(best {history.best_metric:.5f} @ {history.best_step}){bank} | {time.time() - t0:.0f}s")
            elif cfg.log_every and done % cfg.log_every == 0:
                detail = " ".join(f"{k} {v:.4f}" for k, v in terms.items())
                self.log(f"[{done}/{cfg.steps}] loss {float(total.detach()):.4f} ({detail})")

        final = best_state if best_state is not None else self.ema
        if final is not None:
            model.load_state_dict(final)
        model.eval()
        history.wall_time = time.time() - t0
        return history
