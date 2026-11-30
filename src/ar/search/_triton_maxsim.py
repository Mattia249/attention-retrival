"""Fused Triton GPU kernel for exact ColBERT tile-32 MaxSim without materializing ``[Q, N]``."""

from __future__ import annotations

import os
import torch

_TRITON_OK: bool | None = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _tile_max_kernel(
        q_ptr,
        v_ptr,
        ok_ptr,
        out_ptr,
        Q,
        n_tiles,
        stride_qq,
        stride_qd,
        stride_vn,
        stride_vd,
        stride_oq,
        stride_ot,
        BLOCK_Q: tl.constexpr,
        TILES_PER_BLK: tl.constexpr,
        TILE: tl.constexpr,
        D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_q = tl.program_id(1)

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        q_mask = q_offs < Q
        d_offs = tl.arange(0, D)

        # Load query block [BLOCK_Q, D] into SRAM once
        q_ptrs = q_ptr + q_offs[:, None] * stride_qq + d_offs[None, :] * stride_qd
        q_blk = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

        t_start = pid_t * TILES_PER_BLK
        tok_start = t_start * TILE
        N_tok = n_tiles * TILE
        BLOCK_N: tl.constexpr = TILES_PER_BLK * TILE
        n_offs = tok_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N_tok

        # Load token vectors [BLOCK_N, D] (as [D, BLOCK_N] transposed for dot)
        v_ptrs = v_ptr + n_offs[None, :] * stride_vn + d_offs[:, None] * stride_vd
        v_blk = tl.load(v_ptrs, mask=n_mask[None, :], other=0.0)

        # Tensor-core matmul -> [BLOCK_Q, BLOCK_N] in fp32
        sim = tl.dot(q_blk, v_blk, out_dtype=tl.float32)

        # Apply valid-token mask in registers
        ok_blk = tl.load(ok_ptr + n_offs, mask=n_mask, other=0) != 0
        neg_inf = -float("inf")
        sim = tl.where(ok_blk[None, :], sim, neg_inf)

        # Reduce max per 32-token tile in registers -> [BLOCK_Q, TILES_PER_BLK]
        sim_3d = tl.reshape(sim, (BLOCK_Q, TILES_PER_BLK, TILE))
        tmax = tl.max(sim_3d, axis=2)

        t_offs = t_start + tl.arange(0, TILES_PER_BLK)
        out_mask = q_mask[:, None] & (t_offs[None, :] < n_tiles)
        out_ptrs = out_ptr + q_offs[:, None] * stride_oq + t_offs[None, :] * stride_ot
        tl.store(out_ptrs, tmax, mask=out_mask)

    _TRITON_IMPORTED = True
except Exception:
    _TRITON_IMPORTED = False


def is_triton_maxsim_available() -> bool:
    global _TRITON_OK
    if _TRITON_OK is not None:
        return _TRITON_OK
    if not _TRITON_IMPORTED or os.environ.get("AR_DISABLE_TRITON_MAXSIM") == "1":
        _TRITON_OK = False
        return False
    _TRITON_OK = bool(torch.cuda.is_available())
    return _TRITON_OK


def tile_max_triton(
    q: torch.Tensor,
    vec: torch.Tensor,
    ok: torch.Tensor,
    *,
    tile: int = 32,
) -> torch.Tensor | None:
    """Compute ``[Q, N_tiles]`` max cosine per ``tile``-token block via fused Triton kernel.

    Returns ``None`` if Triton cannot handle the given inputs (caller falls back to PyTorch).
    """
    if not is_triton_maxsim_available() or not q.is_cuda or not vec.is_cuda:
        return None
    Q, D = int(q.shape[0]), int(q.shape[1])
    N = int(vec.shape[0])
    if Q == 0 or N == 0 or N % tile != 0 or D not in (64, 128, 256):
        return None
    if vec.dtype not in (torch.float16, torch.bfloat16):
        return None

    q_c = q.to(device=vec.device, dtype=vec.dtype).contiguous()
    v_c = vec.contiguous()
    ok_u8 = ok.to(device=vec.device, dtype=torch.uint8).contiguous()
    n_tiles = N // tile

    out = torch.empty((Q, n_tiles), device=vec.device, dtype=torch.float32)
    BLOCK_Q = 32 if Q <= 32 else 64
    TILES_PER_BLK = 4  # 4 * 32 = 128 tokens per CTA
    grid = ((n_tiles + TILES_PER_BLK - 1) // TILES_PER_BLK, (Q + BLOCK_Q - 1) // BLOCK_Q)
    _tile_max_kernel[grid](
        q_c,
        v_c,
        ok_u8,
        out,
        Q,
        n_tiles,
        q_c.stride(0),
        q_c.stride(1),
        v_c.stride(0),
        v_c.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_Q=BLOCK_Q,
        TILES_PER_BLK=TILES_PER_BLK,
        TILE=tile,
        D=D,
        num_warps=4,
        num_stages=2,
    )
    return out
