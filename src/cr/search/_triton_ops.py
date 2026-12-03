"""Portable Triton GPU fused kernels (Windows + Linux) for B3 Qwen3 Cascade Reranker.

Includes:
- ``triton_rmsnorm``: fused RMSNorm (for input_layernorm, post_attention_layernorm, q_norm, k_norm)
- ``triton_swiglu``: fused ``silu(gate) * up`` over a concatenated ``[*, 2*I]`` gate_up projection
- ``triton_cascade_merge``: fused online-softmax merge of ``(o_pre, lse_pre)`` + ``(o_loc, lse_loc)``
  directly transposed into ``[B, L, Hq * D]`` ready for ``o_proj``.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        n_rows,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        eps,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        inv = tl.rsqrt(var + eps)
        y = x * inv * w
        tl.store(y_ptr + row * D + cols, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_kernel(
        gu_ptr,
        out_ptr,
        n_rows,
        I: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        if pid_r >= n_rows:
            return
        cols = pid_c * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = cols < I
        base = pid_r * (2 * I) + cols
        g = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + I, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + pid_r * I + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _cascade_merge_transpose_kernel(
        op_ptr,
        lp_ptr,
        ol_ptr,
        ll_ptr,
        out_ptr,
        B,
        Hkv: tl.constexpr,
        G: tl.constexpr,
        L,
        D: tl.constexpr,
        lp_stride_h,
        ll_stride_b,
        ll_stride_h,
    ):
        # Grid: (B * L, Hq) where Hq = Hkv * G
        pid_bl = tl.program_id(0)
        h = tl.program_id(1)
        Hq: tl.constexpr = Hkv * G
        b = pid_bl // L
        t = pid_bl % L
        hkv = h // G
        g = h % G

        # op_ptr has layout [1, Hkv, B * G * L, D] -> index (hkv, (b*G + g)*L + t, d)
        bgl = (b * G + g) * L + t
        pre_idx = hkv * (B * G * L) + bgl
        lp = tl.load(lp_ptr + hkv * lp_stride_h + bgl).to(tl.float32)
        ll = tl.load(ll_ptr + b * ll_stride_b + h * ll_stride_h + t).to(tl.float32)

        lmax = tl.maximum(lp, ll)
        wp = tl.exp(lp - lmax)
        wl = tl.exp(ll - lmax)
        inv = 1.0 / (wp + wl)
        wp = wp * inv
        wl = wl * inv

        d_offs = tl.arange(0, D)
        op = tl.load(op_ptr + pre_idx * D + d_offs).to(tl.float32)
        # ol_ptr has layout [B, Hq, L, D]
        loc_idx = (b * Hq + h) * L + t
        ol = tl.load(ol_ptr + loc_idx * D + d_offs).to(tl.float32)

        res = op * wp + ol * wl
        # out_ptr has layout [B, L, Hq, D] -> contiguous [B, L, Hq * D]
        out_idx = (b * L + t) * Hq + h
        tl.store(out_ptr + out_idx * D + d_offs, res.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _qkv_norm_rope_pack_kernel(
        qkv_ptr,      # [B, L, (Hq + 2*Hkv) * D]
        qw_ptr,       # [D] q_norm weight
        kw_ptr,       # [D] k_norm weight
        cos_ptr,      # [L, D] (pos_ids are shared across batch B!)
        sin_ptr,      # [L, D]
        q_ptr,        # [B, Hq, L, D]
        qf_ptr,       # [1, Hkv, B*G*L, D]
        kr_ptr,       # [B, Hq, L, D] (already GQA-repeated!)
        vr_ptr,       # [B, Hq, L, D] (already GQA-repeated!)
        B,
        L,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        eps,
    ):
        # Grid: (B * L, Hq + Hkv)
        # pid_h < Hq       -> process Q head h (RMSNorm + RoPE -> q and q_flat)
        # Hq <= pid_h      -> process KV head hkv = pid_h - Hq (k_norm + RoPE -> G copies in kr; v -> G copies in vr)
        pid_bl = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bl // L
        t = pid_bl % L

        total_cols: tl.constexpr = (Hq + 2 * Hkv) * D
        row_base = (b * L + t) * total_cols
        d1 = tl.arange(0, HALF_D)
        d2 = d1 + HALF_D

        if pid_h < Hq:
            h = pid_h
            base = row_base + h * D
            x1 = tl.load(qkv_ptr + base + d1).to(tl.float32)
            x2 = tl.load(qkv_ptr + base + d2).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = tl.rsqrt(var + eps)
            w1 = tl.load(qw_ptr + d1).to(tl.float32)
            w2 = tl.load(qw_ptr + d2).to(tl.float32)
            x1 = x1 * inv * w1
            x2 = x2 * inv * w2

            c1 = tl.load(cos_ptr + t * D + d1).to(tl.float32)
            s1 = tl.load(sin_ptr + t * D + d1).to(tl.float32)
            c2 = tl.load(cos_ptr + t * D + d2).to(tl.float32)
            s2 = tl.load(sin_ptr + t * D + d2).to(tl.float32)
            r1 = (x1 * c1 - x2 * s1).to(q_ptr.dtype.element_ty)
            r2 = (x2 * c2 + x1 * s2).to(q_ptr.dtype.element_ty)

            q_idx = ((b * Hq + h) * L + t) * D
            tl.store(q_ptr + q_idx + d1, r1)
            tl.store(q_ptr + q_idx + d2, r2)

            hkv = h // G
            g = h % G
            qf_idx = (hkv * (B * G * L) + (b * G + g) * L + t) * D
            tl.store(qf_ptr + qf_idx + d1, r1)
            tl.store(qf_ptr + qf_idx + d2, r2)
        else:
            hkv = pid_h - Hq
            k_base = row_base + (Hq + hkv) * D
            v_base = row_base + (Hq + Hkv + hkv) * D
            x1 = tl.load(qkv_ptr + k_base + d1).to(tl.float32)
            x2 = tl.load(qkv_ptr + k_base + d2).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = tl.rsqrt(var + eps)
            w1 = tl.load(kw_ptr + d1).to(tl.float32)
            w2 = tl.load(kw_ptr + d2).to(tl.float32)
            x1 = x1 * inv * w1
            x2 = x2 * inv * w2

            c1 = tl.load(cos_ptr + t * D + d1).to(tl.float32)
            s1 = tl.load(sin_ptr + t * D + d1).to(tl.float32)
            c2 = tl.load(cos_ptr + t * D + d2).to(tl.float32)
            s2 = tl.load(sin_ptr + t * D + d2).to(tl.float32)
            rk1 = (x1 * c1 - x2 * s1).to(kr_ptr.dtype.element_ty)
            rk2 = (x2 * c2 + x1 * s2).to(kr_ptr.dtype.element_ty)

            v1 = tl.load(qkv_ptr + v_base + d1)
            v2 = tl.load(qkv_ptr + v_base + d2)

            for g_i in tl.static_range(0, G):
                h_out = hkv * G + g_i
                kv_idx = ((b * Hq + h_out) * L + t) * D
                tl.store(kr_ptr + kv_idx + d1, rk1)
                tl.store(kr_ptr + kv_idx + d2, rk2)
                tl.store(vr_ptr + kv_idx + d1, v1)
                tl.store(vr_ptr + kv_idx + d2, v2)

    _TRITON_OPS_OK = True
except Exception:
    _TRITON_OPS_OK = False


def has_triton_ops() -> bool:
    return _TRITON_OPS_OK and torch.cuda.is_available()


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused Triton RMSNorm over the last dimension of ``x``."""
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.contiguous().view(-1, D)
    n_rows = x_2d.shape[0]
    y = torch.empty_like(x_2d)
    BLOCK_D = triton.next_power_of_2(D)
    _rmsnorm_kernel[(n_rows,)](
        x_2d, weight, y, n_rows, D=D, BLOCK_D=BLOCK_D, eps=float(eps), num_warps=4
    )
    return y.view(orig_shape)


def triton_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused ``silu(gate) * up`` on concatenated ``[..., 2*I]`` tensor."""
    orig_shape = gate_up.shape
    I = orig_shape[-1] // 2
    gu_2d = gate_up.contiguous().view(-1, 2 * I)
    n_rows = gu_2d.shape[0]
    out = torch.empty((n_rows, I), device=gate_up.device, dtype=gate_up.dtype)
    BLOCK_I = 512
    grid = (n_rows, (I + BLOCK_I - 1) // BLOCK_I)
    _swiglu_kernel[grid](gu_2d, out, n_rows, I=I, BLOCK_I=BLOCK_I, num_warps=4)
    return out.view(*orig_shape[:-1], I)


def triton_cascade_merge(
    o_pre_flat: torch.Tensor,
    lse_pre_flat: torch.Tensor,
    o_loc: torch.Tensor,
    lse_loc: torch.Tensor,
    *,
    B: int,
    Hkv: int,
    G: int,
    L: int,
) -> torch.Tensor:
    """Fused online-softmax cascade merge directly into contiguous ``[B, L, Hq * D]``."""
    Hq = Hkv * G
    D = int(o_loc.shape[-1])
    op_c = o_pre_flat.contiguous()
    lp_c = lse_pre_flat.contiguous()
    ol_c = o_loc.contiguous()
    ll_c = lse_loc.contiguous()
    out = torch.empty((B, L, Hq * D), device=o_loc.device, dtype=o_loc.dtype)
    # lse_pre_flat shape is [1, Hkv, padded_BGL]; lse_loc shape is [B, Hq, padded_L]
    lp_stride_h = int(lp_c.stride(1))
    ll_stride_b = int(ll_c.stride(0))
    ll_stride_h = int(ll_c.stride(1))
    _cascade_merge_transpose_kernel[(B * L, Hq)](
        op_c,
        lp_c,
        ol_c,
        ll_c,
        out,
        B,
        Hkv=Hkv,
        G=G,
        L=L,
        D=D,
        lp_stride_h=lp_stride_h,
        ll_stride_b=ll_stride_b,
        ll_stride_h=ll_stride_h,
        num_warps=4,
    )
    return out


def triton_qkv_norm_rope_pack(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_1d: torch.Tensor,
    sin_1d: torch.Tensor,
    *,
    Hq: int,
    Hkv: int,
    D: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + NeoX RoPE + transpose + GQA expand directly from fused ``qkv``.

    ``cos_1d`` and ``sin_1d`` have shape ``[L, D]`` (shared across batch ``B``).
    Returns ``(q [B, Hq, L, D], q_flat [1, Hkv, B*G*L, D], k_rep [B, Hq, L, D], v_rep [B, Hq, L, D])``.
    """
    B, L = int(qkv.shape[0]), int(qkv.shape[1])
    G = Hq // Hkv
    qkv_c = qkv.contiguous()
    cos_c = cos_1d.contiguous()
    sin_c = sin_1d.contiguous()
    q = torch.empty((B, Hq, L, D), device=qkv.device, dtype=qkv.dtype)
    qf = torch.empty((1, Hkv, B * G * L, D), device=qkv.device, dtype=qkv.dtype)
    kr = torch.empty((B, Hq, L, D), device=qkv.device, dtype=qkv.dtype)
    vr = torch.empty((B, Hq, L, D), device=qkv.device, dtype=qkv.dtype)
    _qkv_norm_rope_pack_kernel[(B * L, Hq + Hkv)](
        qkv_c,
        q_norm_w,
        k_norm_w,
        cos_c,
        sin_c,
        q,
        qf,
        kr,
        vr,
        B,
        L,
        Hq=Hq,
        Hkv=Hkv,
        G=G,
        D=D,
        HALF_D=D // 2,
        eps=float(eps),
        num_warps=2,
    )
    return q, qf, kr, vr
