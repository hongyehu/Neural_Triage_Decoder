"""Replay a deterministic forward. Sampling and routing stay outside capture."""
import torch


class GraphForward:
    def __init__(self, forward, config):
        self.forward = forward
        self.config = config
        self.entries = {}
        self.hits = {}
        self.replays = 0

    def __call__(self, x):
        key = (tuple(x.shape), x.dtype, x.device)
        if not self.config.cuda_graphs or not 0 < len(x) <= self.config.graph_max_batch:
            return self.forward(x)
        if key not in self.entries:
            self.hits[key] = self.hits.get(key, 0) + 1
            if (len(self.entries) >= self.config.max_graphs
                    or self.hits[key] < self.config.graph_min_hits):
                return self.forward(x)
            # Independent pools allow arbitrary replay order across batch sizes.
            static = x.contiguous().clone()
            stream = torch.cuda.Stream(device=x.device)
            current = torch.cuda.current_stream(x.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.forward(static)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                output = self.forward(static)
            self.entries[key] = graph, static, output
        graph, static, output = self.entries[key]
        static.copy_(x)
        graph.replay()
        self.replays += 1
        return output.clone()
