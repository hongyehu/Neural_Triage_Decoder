"""Inference options. Nothing here is saved in a model checkpoint."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AccelerationConfig:
    fused: bool = True
    precision: str = "bf16"
    cache: bool = True
    cuda_graphs: bool = True
    lean: bool = True
    graph_max_batch: int = 16
    max_graphs: int = 16
    graph_min_hits: int = 1

    def __post_init__(self):
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("precision must be bf16 or fp32")
        if not self.fused and self.precision != "fp32":
            raise ValueError("BF16 dot products require fused=True")
        if min(self.graph_max_batch, self.max_graphs, self.graph_min_hits) < 1:
            raise ValueError("graph limits must be positive")
