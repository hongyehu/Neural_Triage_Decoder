"""NeuralMP: neural message passing on the Tanner graph of a detector error model.

The network (paper, Methods A) operates on the bipartite graph whose nodes are the
detectors and the fault mechanisms of a :class:`~triage.dem.DetectorErrorModel`,
with an edge ``(d, f)`` whenever fault ``f`` flips detector ``d``. Every node
carries a hidden vector of width ``chi`` (``config.hidden``).

Input embedding::

    detector d:  h_d = type_emb[type(d)] + coord(d) + relu(W_s * s_d + b_s)
    fault f:     h_f = W_p * log(p_f) + b_p + type_emb[type(f)] + coord(f)

where ``coord(.) = relu(Linear(concat_axis Embedding_axis(coordinate)))`` and
``s_d`` is the syndrome bit. Then ``config.rounds`` message-passing rounds, each
with its own parameters, update first the faults and then the detectors::

    m_f = sum_{d ~ f} (h_d + src_emb[type(d)])
    h_f = LayerNorm(h_f + W2 relu(W1 [h_f ; m_f] + b1) + b2)
    m_d = sum_{f ~ d} (h_f + src_emb[type(f)])          # uses the updated h_f
    h_d = LayerNorm(h_d + W2' relu(W1' [h_d ; m_d] + b1') + b2')

A linear readout of ``h_f`` gives one logit per fault; ``sigmoid(logit)`` is the
predicted probability that the fault occurred.

Only the syndrome changes from shot to shot. The physical error rate enters
through ``log(p_f)``, so a trained network can be evaluated at another error
rate by rebuilding the DEM (and the network around it) with the new priors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .dem import DetectorErrorModel


@dataclass
class NeuralMPConfig:
    """Architecture hyperparameters of :class:`NeuralMP`.

    hidden : width ``chi`` of every node state.
    rounds : number of message-passing rounds.
    coord_dim : embedding width per coordinate axis.
    tied : share one set of round parameters across all rounds (the paper's
        networks use independent parameters per round, ``tied=False``).
    grad_checkpoint : recompute round activations in the backward pass instead of
        storing them. Training memory becomes independent of ``rounds`` at the
        price of roughly one extra forward pass. No effect on the result.
    """

    hidden: int = 64
    rounds: int = 16
    coord_dim: int = 8
    tied: bool = False
    grad_checkpoint: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class NodeUpdate(nn.Module):
    """``h <- LayerNorm(h + W2 relu(W1 [h ; m] + b1) + b2)``."""

    def __init__(self, hidden: int):
        super().__init__()
        self.lin1 = nn.Linear(2 * hidden, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        # W1 [h ; m] evaluated without materialising the concatenation
        hidden = h.shape[-1]
        w = self.lin1.weight
        y = F.linear(h, w[:, :hidden], self.lin1.bias) + F.linear(m, w[:, hidden:])
        return self.norm(h + self.lin2(F.relu(y)))


class MessagePassingRound(nn.Module):
    """One round: detectors -> faults, then (updated) faults -> detectors."""

    def __init__(self, hidden: int, num_node_types: int):
        super().__init__()
        self.source_type = nn.Embedding(num_node_types, hidden)
        self.fault_update = NodeUpdate(hidden)
        self.detector_update = NodeUpdate(hidden)

    def forward(self, det: torch.Tensor, fault: torch.Tensor, graph: "TannerGraph"):
        fault = self.fault_update(fault, graph.to_faults(det, self.source_type))
        det = self.detector_update(det, graph.to_detectors(fault, self.source_type))
        return det, fault


class TannerGraph(nn.Module):
    """Graph structure and static node attributes of a DEM, as (non-trainable) buffers."""

    def __init__(self, dem: DetectorErrorModel):
        super().__init__()
        H = dem.H.tocoo()
        self.num_detectors, self.num_faults = dem.num_detectors, dem.num_faults

        def buf(name, array, dtype=torch.long):
            self.register_buffer(name, torch.as_tensor(np.asarray(array), dtype=dtype), persistent=False)

        buf("edge_detector", H.row.astype(np.int64))
        buf("edge_fault", H.col.astype(np.int64))
        buf("detector_types", dem.detector_types)
        buf("fault_types", dem.fault_types)
        buf("detector_coords", dem.detector_coords)
        buf("fault_coords", dem.fault_coords)
        buf("log_priors", np.log(np.clip(dem.priors, 1e-12, 1 - 1e-12))[:, None], torch.float32)
        self._incidence: dict = {}

    def _apply(self, fn, *args, **kwargs):
        self._incidence = {}
        return super()._apply(fn, *args, **kwargs)

    def _csr(self, to: str) -> torch.Tensor:
        """Sparse incidence matrix: ``(F, D)`` for ``to='faults'``, ``(D, F)`` for ``to='detectors'``."""
        if to not in self._incidence:
            if to == "faults":
                idx = torch.stack([self.edge_fault, self.edge_detector])
                shape = (self.num_faults, self.num_detectors)
            else:
                idx = torch.stack([self.edge_detector, self.edge_fault])
                shape = (self.num_detectors, self.num_faults)
            values = torch.ones(idx.shape[1], dtype=torch.float32)
            mat = torch.sparse_coo_tensor(idx.cpu(), values, shape).coalesce().to_sparse_csr()
            self._incidence[to] = mat.to(self.edge_fault.device)
        return self._incidence[to]

    def _aggregate(self, src: torch.Tensor, type_emb: nn.Embedding, to: str) -> torch.Tensor:
        """``out[b, v] = sum_{u ~ v} (src[b, u] + type_emb[type(u)])``."""
        if to == "faults":
            src_types, src_idx, dst_idx, n_dst = (self.detector_types, self.edge_detector,
                                                  self.edge_fault, self.num_faults)
        else:
            src_types, src_idx, dst_idx, n_dst = (self.fault_types, self.edge_fault,
                                                  self.edge_detector, self.num_detectors)
        B, N, hidden = src.shape
        if src.device.type == "mps":   # no sparse kernels on MPS: gather / scatter instead
            msg = src[:, src_idx, :] + type_emb(src_types[src_idx]).unsqueeze(0)
            out = torch.zeros(B, n_dst, hidden, device=src.device, dtype=src.dtype)
            return out.index_add_(1, dst_idx, msg)
        csr = self._csr(to)
        out = torch.sparse.mm(csr, src.permute(1, 0, 2).reshape(N, B * hidden))
        out = out.reshape(n_dst, B, hidden).permute(1, 0, 2)
        # the type term is the same for every shot: one small product, broadcast over the batch
        return out + torch.sparse.mm(csr, type_emb(src_types)).unsqueeze(0)

    def to_faults(self, det: torch.Tensor, type_emb: nn.Embedding) -> torch.Tensor:
        return self._aggregate(det, type_emb, "faults")

    def to_detectors(self, fault: torch.Tensor, type_emb: nn.Embedding) -> torch.Tensor:
        return self._aggregate(fault, type_emb, "detectors")


class NeuralMP(nn.Module):
    """NeuralMP network bound to one detector error model.

    ``forward(syndromes)`` maps a batch of syndromes ``(B, D)`` (any 0/1 dtype) to
    per-fault logits ``(B, F)``.
    """

    def __init__(self, dem: DetectorErrorModel, config: NeuralMPConfig | None = None):
        super().__init__()
        self.dem = dem
        self.config = config = config or NeuralMPConfig()
        hidden = config.hidden
        self.graph = TannerGraph(dem)

        self.prior_proj = nn.Linear(1, hidden)
        self.type_emb = nn.Embedding(dem.num_node_types, hidden)
        self.coord_emb = nn.ModuleList(nn.Embedding(size, config.coord_dim) for size in dem.coord_axis_sizes)
        self.coord_proj = nn.Linear(len(dem.coord_axis_sizes) * config.coord_dim, hidden)
        self.syndrome_proj = nn.Linear(1, hidden)
        self.rounds = nn.ModuleList(
            MessagePassingRound(hidden, dem.num_node_types)
            for _ in range(1 if config.tied else config.rounds))
        self.readout = nn.Linear(hidden, 1)

    @property
    def device(self) -> torch.device:
        return self.readout.weight.device

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _coords(self, coords: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([emb(coords[:, i]) for i, emb in enumerate(self.coord_emb)], dim=-1)
        return F.relu(self.coord_proj(feats))

    def static_features(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Syndrome-independent node features: ``(D, hidden)`` and ``(F, hidden)``."""
        g = self.graph
        det = self.type_emb(g.detector_types) + self._coords(g.detector_coords)
        fault = self.prior_proj(g.log_priors) + self.type_emb(g.fault_types) + self._coords(g.fault_coords)
        return det, fault

    def forward(self, syndromes: torch.Tensor) -> torch.Tensor:
        syndromes = torch.as_tensor(syndromes, device=self.device)
        det_static, fault_static = self.static_features()
        det = det_static.unsqueeze(0) + F.relu(self.syndrome_proj(syndromes.float().unsqueeze(-1)))
        fault = fault_static.unsqueeze(0).expand(syndromes.shape[0], -1, -1)
        use_ckpt = self.config.grad_checkpoint and self.training and torch.is_grad_enabled()
        for r in range(self.config.rounds):
            layer = self.rounds[0 if self.config.tied else r]
            if use_ckpt:
                det, fault = checkpoint(layer, det, fault, self.graph, use_reentrant=False)
            else:
                det, fault = layer(det, fault, self.graph)
        return self.readout(fault).squeeze(-1)

    def max_batch(self, budget: float | None = None, cap: int = 4096) -> int:
        """Largest inference batch whose activations ``B * (D + F) * hidden`` fit ``budget`` elements."""
        if budget is None:
            budget = 5e8 if self.device.type == "cuda" else 1e8
        per_shot = (self.dem.num_detectors + self.dem.num_faults) * self.config.hidden
        return int(max(8, min(cap, budget // max(per_shot, 1))))

    @torch.no_grad()
    def predict_logits(self, syndromes, batch_size: int | None = None) -> torch.Tensor:
        """Batched inference; returns logits ``(B, F)`` on the model's device."""
        syndromes = torch.as_tensor(np.asarray(syndromes) if not torch.is_tensor(syndromes) else syndromes)
        batch_size = batch_size or self.max_batch()
        out = [self(syndromes[lo:lo + batch_size].to(self.device))
               for lo in range(0, syndromes.shape[0], batch_size)]
        return torch.cat(out) if out else torch.zeros(0, self.dem.num_faults, device=self.device)
