# Accelerated inference

Install a CUDA build of PyTorch and its matching Triton on a Linux GPU server,
then run `python -m pip install -e '.[acceleration]'` in the checkout.
Use `python examples/accelerated_decode.py` for a small LP20 example.
The reference decoder works without Triton. Training and checkpoint formats
are unchanged. Use the weights in FP32 and disable autocast.

```python
import triage

net = triage.load_pretrained("kasai_1152_580", p=0.02, device="cuda")
config = triage.AccelerationConfig(
    fused=True, precision="bf16", cache=True, cuda_graphs=True, lean=True,
    graph_max_batch=16, max_graphs=16, graph_min_hits=1,
)
decoder = triage.TriageDecoder(net, acceleration=config, seed=11)
shots = triage.sample(net.dem, 64, seed=12)
result = decoder.decode(shots.syndromes, shots_per_step=64)
print(decoder.accelerator.stats())
```

The string `"ultra-fast"` selects the options above. Omit the argument for the
reference implementation. To isolate the lean driver on CPU set
`fused=False, precision="fp32", cuda_graphs=False, cache=False`.

## How the forward works

1. Prepare node type, position and prior features, both CSR directions,
   the sums of source-type embeddings and transposed MLP weights.
   Add the shot syndrome embedding once at initialization.
2. In each round update faults from detectors, then detectors from the new
   faults. Each direction launches one Triton kernel for CSR gather, the two
   linear layers, ReLU, residual addition and LayerNorm. The fused path
   requires a power-of-two width of at least 16. BF16 requires compute
   capability 8.0 or newer. Only dot operands are rounded to BF16.
   Accumulation, normalization and readout stay in FP32.
3. Replay eligible forward shapes with CUDA Graphs. Larger shapes run
   eagerly with the same fusion settings. Per-shape graph buffers consume
   memory. Lower the limits or disable capture for limited VRAM.
   Compilation, warmup and capture can dominate the first call.
4. Sample corrections outside the graph and update the active shots on
   device. Keep first logits and late flips on the initial pass for search.
   The CPU handles routing, hypothesis construction and scoring. Candidate
   forwards use the same backend. Lean mode avoids gathers on fully active
   batches and transfers valid rows once for both scoring and selection.

Use one decoder on one stream at a time. At each public `decoder.decode`
call the backend checks tensor identity and version to discard stale caches
and graphs after ordinary parameter updates. Create a new decoder for a new
DEM, topology or prior distribution. Avoid writes through `.data` and edits
during decoding. Graph capture errors are propagated. Kernel counts include
warmup and capture submissions. Replays are counted separately.

## Interpretation

The release uses shared random generators for shot batches and search.
Some archived experiments seeded each candidate separately. Keep chunk
sizes and seeds fixed for comparisons. Floating-point reduction order can
affect logits, particularly in deep networks. A changed sample may alter
early stopping, random-number consumption and subsequent routes.
Run `python -m pytest -s tests/test_equivalence.py` on the GPU to inspect
paired diagnostics. Use much larger ensembles to estimate rare logical
failures.
