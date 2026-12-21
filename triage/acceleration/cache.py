"""Syndrome-independent state for the optional inference backend."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class _PreparedUpdate:
    csr: torch.Tensor
    type_sum: torch.Tensor
    weights: tuple | None
    values: torch.Tensor | None


def _prepare_update(csr, type_features, update, fused, weighted):
    const = torch.sparse.mm(csr, type_features).contiguous()
    weights = None
    if fused:
        lin1, lin2, norm = update.lin1, update.lin2, update.norm
        weights = (
            lin1.weight.t().contiguous(), lin1.bias, lin2.weight.t().contiguous(),
            lin2.bias, norm.weight, norm.bias, float(norm.eps),
        )
    return _PreparedUpdate(csr, const, weights, csr.values() if weighted else None)


def _cached_aggregate(src, prepared):
    batch, nodes, hidden = src.shape
    flat = src.permute(1, 0, 2).reshape(nodes, batch * hidden)
    summed = torch.sparse.mm(prepared.csr, flat)
    return summed.reshape(prepared.csr.shape[0], batch, hidden).permute(1, 0, 2) + prepared.type_sum


class CachedForward:
    """Inference for one NeuralMP, with reusable features and fused arguments.

    The caller owns cache invalidation across model, device, or graph changes.
    `kernel_launches` counts Triton submissions, including CUDA Graph capture.
    CUDA Graph replay is counted separately by the graph runner.
    """

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.kernel_launches = 0
        self._prepared = None
        self._node_update = None
        if config.fused:
            from . import fused

            if fused.triton is None:
                raise RuntimeError("Triton is required for fused NeuralMP inference")
            if not fused.supported_width(model.config.hidden):
                raise ValueError("Fused NeuralMP requires a power-of-two hidden width of at least 16")
            self._node_update = fused.node_update
        elif config.precision == "bf16":
            raise ValueError("BF16 dot precision requires the fused NeuralMP backend")

    def clear(self):
        self._prepared = None

    def _prepare(self):
        model = self.model
        graph = model.graph
        det_static, fault_static = model.static_features()
        fused = self._node_update is not None
        if not fused and model.device.type == "mps":
            return det_static, fault_static, None
        to_faults, to_detectors = graph._csr("faults"), graph._csr("detectors")
        # Coalescing duplicate edges adds their values in the reference CSR.
        weighted = fused and to_faults._nnz() != graph.edge_fault.numel()
        updates = []
        for layer in model.rounds:
            updates.append((
                _prepare_update(to_faults, layer.source_type(graph.detector_types),
                                layer.fault_update, fused, weighted),
                _prepare_update(to_detectors, layer.source_type(graph.fault_types),
                                layer.detector_update, fused, weighted),
            ))
        return det_static, fault_static, updates

    def _fused_update(self, h, src, prepared):
        out = self._node_update(
            h, src, prepared.csr.crow_indices(), prepared.csr.col_indices(),
            prepared.values, prepared.type_sum, prepared.weights,
            bf16=self.config.precision == "bf16",
        )
        self.kernel_launches += 1
        return out

    @torch.no_grad()
    def __call__(self, syndromes):
        model = self.model
        syndromes = torch.as_tensor(syndromes, device=model.device)
        if syndromes.shape[0] == 0 or not (self.config.cache or self.config.fused):
            return model(syndromes).float()
        if self.config.fused:
            if model.device.type != "cuda" or model.readout.weight.dtype != torch.float32:
                raise ValueError("Fused NeuralMP requires a CUDA model with FP32 parameters")
            if torch.is_autocast_enabled():
                raise ValueError("Disable CUDA autocast for fused NeuralMP")
        context = torch.cuda.device(model.device) if self.config.fused else nullcontext()
        with context:
            return self._forward(syndromes)

    def _forward(self, syndromes):
        model = self.model
        prepared = self._prepared
        if prepared is None:
            prepared = self._prepare()
            if self.config.cache:
                self._prepared = prepared
        det_static, fault_static, updates = prepared
        det = det_static.unsqueeze(0) + F.relu(model.syndrome_proj(syndromes.float().unsqueeze(-1)))
        fault = fault_static.unsqueeze(0).expand(syndromes.shape[0], -1, -1)
        for round_index in range(model.config.rounds):
            i = 0 if model.config.tied else round_index
            layer = model.rounds[i]
            if updates is None:
                det, fault = layer(det, fault, model.graph)
                continue
            to_faults, to_detectors = updates[i]
            if self.config.fused:
                fault = self._fused_update(fault, det, to_faults)
                det = self._fused_update(det, fault, to_detectors)
            else:
                fault = layer.fault_update(fault, _cached_aggregate(det, to_faults))
                det = layer.detector_update(det, _cached_aggregate(fault, to_detectors))
        return model.readout(fault).squeeze(-1).float()
