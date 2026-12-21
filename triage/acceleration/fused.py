"""CUDA inference kernel adapted from the fused3 node update for NVIDIA H-series GPUs."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def supported_width(hidden: int) -> bool:
    return hidden >= 16 and (hidden & (hidden - 1)) == 0


if triton is not None:

    @triton.jit
    def _dot_acc(a, b, acc, BF16: tl.constexpr):
        if BF16:
            out = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc)
        else:
            out = tl.dot(a, b, acc, input_precision="ieee")
        return out

    @triton.jit
    def _dot(a, b, BF16: tl.constexpr):
        if BF16:
            out = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            out = tl.dot(a, b, input_precision="ieee", out_dtype=tl.float32)
        return out

    @triton.jit
    def _mlp_residual_tail(acc, h_ptr, hoff, rows, rmask, b1_ptr, w2t_ptr, b2_ptr,
                           lnw_ptr, lnb_ptr, out_ptr, eps, H: tl.constexpr,
                           BF16: tl.constexpr):
        cols = tl.arange(0, H)
        mask = rmask[:, None]
        y1 = acc + tl.load(b1_ptr + cols)[None, :]
        y1 = tl.where(y1 > 0.0, y1, 0.0)
        w2 = tl.load(w2t_ptr + cols[:, None] * H + cols[None, :])
        y2 = _dot(y1, w2, BF16) + tl.load(b2_ptr + cols)[None, :]
        x = tl.load(h_ptr + hoff[:, None] + cols[None, :], mask=mask, other=0.0) + y2
        mean = tl.sum(x, axis=1) / H
        centered = x - mean[:, None]
        var = tl.sum(centered * centered, axis=1) / H
        normalized = centered * (1.0 / tl.sqrt(var + eps))[:, None]
        out = normalized * tl.load(lnw_ptr + cols)[None, :] + tl.load(lnb_ptr + cols)[None, :]
        tl.store(out_ptr + rows[:, None] * H + cols[None, :], out, mask=mask)

    @triton.jit
    def _update_kernel(h_ptr, src_ptr, crow_ptr, col_ptr, values_ptr, const_ptr, w1t_ptr,
                       b1_ptr, w2t_ptr, b2_ptr, lnw_ptr, lnb_ptr, out_ptr, M, N, eps,
                       h_sb, h_sn, s_sb, s_sn, WEIGHTED: tl.constexpr, H: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BF16: tl.constexpr):
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        rmask = rows < M
        mask = rmask[:, None]
        b = rows // N
        n = rows - b * N
        hoff = b * h_sb + n * h_sn
        soff = b * s_sb
        start = tl.load(crow_ptr + n, mask=rmask, other=0)
        degree = tl.load(crow_ptr + n + 1, mask=rmask, other=0) - start
        max_degree = tl.max(degree, axis=0)
        cols = tl.arange(0, H)
        ks = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, H), dtype=tl.float32)
        for k0 in tl.static_range(0, H, BLOCK_K):
            kk = k0 + ks
            h = tl.load(h_ptr + hoff[:, None] + kk[None, :], mask=mask, other=0.0)
            weights = tl.load(w1t_ptr + kk[:, None] * H + cols[None, :])
            acc = _dot_acc(h, weights, acc, BF16)
            aggregate = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            for j in range(max_degree):
                # Keep CSR indices and masks two-dimensional through the gather.
                valid = (j < degree)[:, None]
                edge = (start + j)[:, None]
                u = tl.load(col_ptr + edge, mask=valid, other=0).to(tl.int64)
                msg = tl.load(src_ptr + soff[:, None] + u * s_sn + kk[None, :],
                              mask=valid, other=0.0)
                if WEIGHTED:
                    msg *= tl.load(values_ptr + edge, mask=valid, other=0.0)
                aggregate += msg
            aggregate += tl.load(const_ptr + n[:, None] * H + kk[None, :],
                                 mask=mask, other=0.0)
            weights = tl.load(w1t_ptr + (H + kk)[:, None] * H + cols[None, :])
            acc = _dot_acc(aggregate, weights, acc, BF16)
        _mlp_residual_tail(acc, h_ptr, hoff, rows, rmask, b1_ptr, w2t_ptr, b2_ptr,
                           lnw_ptr, lnb_ptr, out_ptr, eps, H, BF16)


def node_update(h, src, crow, col, values, const, weights, *, bf16):
    """Gather CSR neighbors, apply the MLP, residual connection and LayerNorm."""
    h = h if h.stride(-1) == 1 else h.contiguous()
    src = src if src.stride(-1) == 1 else src.contiguous()
    batch, nodes, hidden = h.shape
    w1t, b1, w2t, b2, ln_w, ln_b, eps = weights
    out = torch.empty_like(h, memory_format=torch.contiguous_format)
    block_m = 64
    _update_kernel[(triton.cdiv(batch * nodes, block_m),)](
        h, src, crow, col, const if values is None else values, const,
        w1t, b1, w2t, b2, ln_w, ln_b, out, batch * nodes, nodes, eps,
        h.stride(0), h.stride(1), src.stride(0), src.stride(1),
        WEIGHTED=values is not None, H=hidden, BLOCK_M=block_m,
        BLOCK_K=min(32, hidden), BF16=bf16, num_warps=8,
    )
    return out
