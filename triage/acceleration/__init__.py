"""Opt-in inference backend. Importing triage does not require Triton."""
import torch

from .config import AccelerationConfig
from .cudagraph import GraphForward


class Accelerator:
    """Own caches for a single decoder. Use sequentially on one CUDA stream."""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.signature = None
        self.invalidations = 0
        self.refresh()

    def refresh(self):
        """Called at decode boundaries, never inside graph capture."""
        model, cfg = self.model, self.config
        if (cfg.fused or cfg.cuda_graphs) and model.device.type != "cuda":
            raise ValueError("CUDA model required for fused kernels or CUDA graphs")
        if model.readout.weight.dtype != torch.float32:
            raise ValueError("Keep model weights in FP32 even for BF16 dot products")
        if cfg.fused:
            if cfg.precision == "bf16" and torch.cuda.get_device_capability(model.device)[0] < 8:
                raise ValueError("BF16 fusion requires compute capability >= 8.0")
            try:
                import triton  # noqa: F401
            except ImportError as exc:
                raise ImportError("Install the acceleration extra to use Triton fusion") from exc
        signature = (model.device, tuple((id(t), t._version) for t in
                                         (*model.parameters(), *model.buffers())))
        if self.signature == signature:
            return
        from .cache import CachedForward
        self.cached = CachedForward(model, cfg)
        self.graph = GraphForward(self.cached, cfg)
        self.invalidations += int(self.signature is not None)
        self.signature = signature

    @torch.no_grad()
    def __call__(self, x):
        if torch.is_autocast_enabled():
            raise RuntimeError("Run accelerated decoding outside autocast")
        if x.device != self.model.device:
            raise ValueError("syndromes and model must be on the same device")
        if x.is_cuda:
            with torch.cuda.device(x.device):
                return self.graph(x)
        return self.graph(x)

    def stats(self):
        return dict(kernel_launches=self.cached.kernel_launches,
                    captured=len(self.graph.entries), replays=self.graph.replays,
                    invalidations=self.invalidations)
