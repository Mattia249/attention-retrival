"""EXACT blockwise cached prefill for the truncated backbone (layer-L hidden states).

Problem: ``Backbone.encode`` runs a single forward over the entire document, so peak
VRAM grows with length (12.5 GB at 103K tokens, 16.5 GB at 136K, OOM above ~190K on
3090). Here the document is processed in chunks of ``block`` tokens with a cache
carrying state from one block to the next, bounding VRAM by block size rather than
document length. The result matches the monolithic forward (up to bf16 rounding),
not an approximation:

* **Gated DeltaNet** (9 of 12 layers): ``Qwen3_5GatedDeltaNet`` accepts chunked cache
  updates, carrying conv state (last 4 tokens) and recurrent state (fp32) across
  blocks. When ``block`` is a multiple of 64, the kernel's internal 64-token chunk grid
  matches the single-pass forward.
* **Full attention** (layers 3, 7, 11): K/V of all previous blocks stay in
  ``DynamicCache`` (~6 KB/token across 3 layers, 1.8 GB at 300K, 3.7 GB at 600K)
  and each block attends over prefix + current block with a lower-right causal mask.
* **Positions**: absolute ``position_ids`` passed explicitly per block (partial RoPE).

Transformers' dense ``[q x kv]`` mask (with cache) at kv=600K and q=8192 takes
5-10 GB and is never materialized here. We pass
``attention_mask={"full_attention": None, "linear_attention": None}`` so the model
skips mask construction and install a custom attention hook (:func:`_block_attention`)
with two backends selected via ``attention``:

* ``"sdpa"``: ``scaled_dot_product_attention`` with lower-right ``CausalBias``, one
  query head at a time (K/V are not expanded to 8 heads: no multi-GB temporaries).
  On CUDA, we first verify flash/efficient usability (``can_use_*_attention``);
  otherwise ``CausalBias`` would silently materialize a dense mask — we raise instead.
* ``"manual"``: blockwise online softmax over keys with matmul in pure torch: zero
  kernel dependencies, memory governed by ``budget_score`` (fp32 key-block scores).
  Serves as fallback and test reference; slower than fused kernels.
* ``"auto"`` (default): ``sdpa`` on CUDA if pre-check passes, else ``manual``.
* ``"native"``: no replacement; transformers builds the dense mask (for comparison
  and tests only: does not scale).

Beyond ``limit`` tokens (``max_position_embeddings``, 262144), positions exceed what
the model saw during training. Caller chooses policy via ``over_limit``: ``"error"``
(default), ``"extrapolate"`` (single stream past the limit, unknown quality), or
``"windows"`` (independent streams of at most ``max_window`` tokens with ``overlap``;
each overlapped token keeps the earlier window's copy, matching ``cr.train.hidden.window_plan``).
"""

from __future__ import annotations

import contextlib
import copy
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field

METHOD = "block_prefill"
DEFAULT_BLOCK = 8192
MAX_WINDOW_DEFAULT = 262144
OVERLAP_DEFAULT = 32768
CHUNK_GDN = 64  # internal chunk size of the gated-delta kernel (torch_chunk_gated_delta_rule)
OVER_LIMIT_POLICIES = ("error", "extrapolate", "windows")
ATTENTIONS = ("auto", "sdpa", "manual", "native")
ATTENTION_NAME = "block_prefill"
BUDGET_SCORE_BYTES = 512 << 20  # fp32 scores per key block in the "manual" backend

__all__ = [
    "METHOD",
    "PrefillStats",
    "encode_blocks",
    "encode_blocks_with_stats",
    "describe_method",
    "block_plan",
    "stream_plan",
]


# --------------------------------------------------------------------------- plans


def block_plan(n: int, block: int, *, merge_tail: bool = True) -> list[tuple[int, int]]:
    """``[(a, b)]``: consecutive blocks of ``block`` tokens over ``[0, n)``.

    With ``merge_tail``, a trailing 1-token block is merged into the preceding block:
    a single-token block would enter the DeltaNet "decode" branch (different kernel)
    rather than the chunk branch.
    """
    if block < 1:
        raise ValueError("block must be >= 1")
    if n <= 0:
        return []
    out = [(a, min(a + block, n)) for a in range(0, n, block)]
    if merge_tail and len(out) > 1 and out[-1][1] - out[-1][0] == 1:
        a, _ = out[-2]
        out[-2:] = [(a, n)]
    return out


def stream_plan(
    n: int,
    *,
    limit: int,
    over_limit: str = "error",
    max_window: int = MAX_WINDOW_DEFAULT,
    overlap: int = OVERLAP_DEFAULT,
) -> list[tuple[int, int, int]]:
    """``[(start, end, keep_from)]`` of independent streams (each restarts at pos 0)."""
    from cr.train.hidden import window_plan

    if over_limit not in OVER_LIMIT_POLICIES:
        raise ValueError(f"over_limit={over_limit!r}: allowed values {OVER_LIMIT_POLICIES}")
    if n <= 0:
        return []
    if n <= limit or over_limit == "extrapolate":
        return [(0, n, 0)]
    if over_limit == "error":
        raise ValueError(
            f"document of {n} tokens exceeds model position limit ({limit}): "
            "choose over_limit='windows' (independent streams) or 'extrapolate' (unknown quality)"
        )
    if max_window > limit:
        raise ValueError(f"max_window={max_window} exceeds position limit {limit}")
    return window_plan(n, max_window, overlap)


def describe_method(
    *,
    block: int,
    over_limit: str,
    n_tokens: int,
    limit: int,
    max_window: int = MAX_WINDOW_DEFAULT,
    overlap: int = OVERLAP_DEFAULT,
    attention: str = "auto",
) -> dict:
    """Method metadata fields for a document manifest entry (and top-level manifest).

    ``window`` and ``overlap`` are populated only when the document actually uses windows.
    """
    plan = stream_plan(
        n_tokens,
        limit=limit,
        over_limit="extrapolate" if over_limit == "error" else over_limit,
        max_window=max_window,
        overlap=overlap,
    )
    entry = {
        "method": METHOD,
        "block": block,
        "over_limit": over_limit,
        "position_limit": limit,
        "attention": attention,
        "n_windows": len(plan),
        "window": None,
        "overlap": None,
        "extrapolated": bool(over_limit == "extrapolate" and n_tokens > limit),
    }
    if len(plan) > 1:
        entry["window"] = max_window
        entry["overlap"] = overlap
    return entry


# --------------------------------------------------------------------------- stats


@dataclass
class PrefillStats:
    n_tokens: int = 0
    n_streams: int = 0
    n_blocks: int = 0
    block: int = 0
    attention: str = ""
    seconds: float = 0.0
    peak_MiB: float | None = None  # CUDA only: max across block peaks
    block_seconds: list[float] = field(default_factory=list)
    block_peak_MiB: list[float] = field(default_factory=list)  # CUDA only, per block
    block_tokens: list[int] = field(default_factory=list)  # tokens already cached at block start

    def to_dict(self, *, detail: bool = False) -> dict:
        d = asdict(self)
        if not detail:
            for k in ("block_seconds", "block_peak_MiB", "block_tokens"):
                d.pop(k)
        return d


# --------------------------------------------------------------------------- attention


class _State:
    """Settings read by the registered attention function (process-local)."""

    backend = "manual"  # "sdpa" | "manual"
    auto = False
    budget_score = BUDGET_SCORE_BYTES
    kernel_ok: dict = {}


def _fused_kernel_usable(q1, k1, v1) -> bool:
    """``True`` if on CUDA flash or efficient attention accepts these shapes (no explicit mask)."""
    from torch.backends.cuda import SDPAParams, can_use_efficient_attention, can_use_flash_attention

    p = SDPAParams(q1, k1, v1, None, 0.0, False, False)
    return bool(can_use_flash_attention(p, False) or can_use_efficient_attention(p, False))


def _attention_sdpa(query, key, value, scaling):
    """SDPA with lower-right causal mask, one query head at a time (no GQA expand)."""
    import torch
    import torch.nn.functional as F

    _, h, q, d = query.shape
    kv_heads, n_kv = key.shape[1], key.shape[2]
    g = h // kv_heads
    cuda = query.device.type == "cuda"
    if cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.attention.bias import causal_lower_right

        # Never fall back to math backend: raise instead of silently blowing up memory
        ctx = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    else:
        ctx = contextlib.nullcontext()
    if q == n_kv:  # first block: pure causal
        k = key.repeat_interleave(g, dim=1) if g > 1 else key
        v = value.repeat_interleave(g, dim=1) if g > 1 else value
        with ctx:
            return F.scaled_dot_product_attention(query, k, v, is_causal=True, scale=scaling)
    if cuda:
        mask = causal_lower_right(q, n_kv)
    else:  # CPU (tests): dense mask, allowed only for small test shapes
        mask = torch.ones(q, n_kv, dtype=torch.bool, device=query.device).tril(n_kv - q)
    out = torch.empty_like(query)
    with ctx:
        for i in range(h):
            j = i // g
            out[:, i : i + 1] = F.scaled_dot_product_attention(
                query[:, i : i + 1],
                key[:, j : j + 1],
                value[:, j : j + 1],
                attn_mask=mask,
                scale=scaling,
            )
    return out


def _attention_manual(query, key, value, scaling, budget_bytes):
    """Online softmax over key blocks; Q heads of a GQA group are stacked on rows.

    Mask: key ``j`` is visible to row ``i`` (absolute position ``P + i``) iff ``j <= P + i``.
    Scores in fp32 (keys cast to fp32 one block at a time), P cast to value dtype like
    fused kernels. Memory: ``kv_heads * (g*q) * key_block * 4`` bytes for scores.
    """
    import torch

    _, h, q, d = query.shape
    kv_heads, n_kv = key.shape[1], key.shape[2]
    g = h // kv_heads
    p0 = n_kv - q
    rows = g * q
    # [kv_heads, g*q, d]: row r = gi*q + i belongs to absolute position p0 + (r % q)
    qf = query[0].reshape(kv_heads, rows, d).float() * scaling
    kb = int(max(256, budget_bytes // (kv_heads * rows * 4)))
    row_pos = p0 + (torch.arange(rows, device=query.device) % q)
    m = torch.full((kv_heads, rows), float("-inf"), device=query.device, dtype=torch.float32)
    den = torch.zeros((kv_heads, rows), device=query.device, dtype=torch.float32)
    acc = torch.zeros((kv_heads, rows, d), device=query.device, dtype=torch.float32)
    for s in range(0, n_kv, kb):
        e = min(s + kb, n_kv)
        sc = torch.matmul(qf, key[0, :, s:e].float().transpose(-1, -2))
        if e - 1 > p0:  # block overlaps the causal region
            j = torch.arange(s, e, device=query.device)
            sc.masked_fill_(j[None, :] > row_pos[:, None], float("-inf"))
        m_new = torch.maximum(m, sc.amax(dim=-1))
        alpha = torch.exp(m - m_new)  # on first block: exp(-inf) = 0 (m_new is finite)
        sc.sub_(m_new[..., None]).exp_()
        den = den * alpha + sc.sum(dim=-1)
        acc = acc * alpha[..., None] + torch.matmul(sc.to(value.dtype), value[0, :, s:e]).float()
        m = m_new
        del sc
    out = (acc / den[..., None]).reshape(h, q, d)
    return out.unsqueeze(0).to(query.dtype)


def _block_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """Attention registered in ``AttentionInterface`` (matches ``sdpa_attention_forward``)."""
    if query.shape[0] != 1:
        raise ValueError("block prefill: supports batch size 1 only")
    if attention_mask is not None:
        raise ValueError("block prefill: mask is computed internally (attention_mask=None)")
    scaling = scaling if scaling is not None else query.shape[-1] ** -0.5
    backend = _State.backend
    if query.device.type == "cuda" and backend == "sdpa" and query.shape[2] != key.shape[2]:
        key_id = (query.dtype, query.shape[-1])
        if key_id not in _State.kernel_ok:
            _State.kernel_ok[key_id] = _fused_kernel_usable(query[:, :1], key[:, :1], value[:, :1])
        if not _State.kernel_ok[key_id]:
            if _State.auto:
                warnings.warn(
                    "prefill: flash/efficient unusable for these shapes, falling back to 'manual'",
                    stacklevel=2,
                )
                _State.backend = backend = "manual"
            else:
                raise RuntimeError(
                    f"prefill: no flash/efficient kernel for q{tuple(query.shape)} "
                    f"k{tuple(key.shape)} {query.dtype}: CausalBias would materialize a dense "
                    "mask. Use attention='manual' (or 'auto')."
                )
    if backend == "sdpa":
        out = _attention_sdpa(query, key, value, scaling)
    else:
        out = _attention_manual(query, key, value, scaling, _State.budget_score)
    return out.transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def _installed_attention(bb, mode: str, budget_score: int) -> Iterator[None]:
    """Temporarily replace backbone attention within the ``with`` block (restored on exit)."""
    if mode not in ATTENTIONS:
        raise ValueError(f"attention={mode!r}: allowed values {ATTENTIONS}")
    if mode == "native":
        yield
        return
    from transformers import AttentionInterface

    cfg = bb.text_model.config
    prev = cfg._attn_implementation
    saved = (_State.backend, _State.auto, _State.budget_score)
    cuda = next(bb.model.parameters()).device.type == "cuda"
    _State.auto = mode == "auto"
    _State.backend = "manual" if mode == "manual" or (mode == "auto" and not cuda) else "sdpa"
    _State.budget_score = budget_score
    _State.kernel_ok = {}
    AttentionInterface.register(ATTENTION_NAME, _block_attention)
    cfg._attn_implementation = ATTENTION_NAME
    try:
        yield
    finally:
        cfg._attn_implementation = prev
        _State.backend, _State.auto, _State.budget_score = saved


# --------------------------------------------------------------------------- cache and stream


def _new_cache(bb):
    """``DynamicCache`` sized to the L layers of the truncated backbone (full config has 24)."""
    from transformers import DynamicCache

    n_layers = len(bb.layers)
    cfg = copy.deepcopy(bb.text_model.config)
    cfg.layer_types = list(cfg.layer_types[:n_layers])
    cfg.num_hidden_layers = n_layers
    cache = DynamicCache(config=cfg)
    if len(cache.layers) != n_layers:
        raise RuntimeError(f"cache has {len(cache.layers)} layers, backbone has {n_layers}")
    return cache


def _stream_blocks(
    bb, ids, plan: list[tuple[int, int]], mode: str, device
) -> Iterator[tuple[int, int, object]]:
    """Yield ``(a, b, h)`` per block: ``h`` [b-a, H] layer-L output (on device)."""
    import torch

    if getattr(bb, "final_norm", None) is None:
        raise RuntimeError("backbone lacks final_norm: cannot capture layer-L output")
    cache = _new_cache(bb)
    masks = None if mode == "native" else {"full_attention": None, "linear_attention": None}
    for a, b in plan:
        x = ids[a:b].to(device).unsqueeze(0)
        pos = torch.arange(a, b, device=device).unsqueeze(0)  # absolute stream positions
        bb._captured.pop("h", None)
        with torch.no_grad():
            bb.text_model(
                input_ids=x,
                position_ids=pos,
                attention_mask=masks,
                cache=cache,
                use_cache=True,
            )
        h = bb._captured.pop("h", None)
        if h is None:
            raise RuntimeError("forward pass did not produce layer-L output")
        yield a, b, h[0]


# --------------------------------------------------------------------------- API


def encode_blocks_with_stats(
    bb,
    ids,
    *,
    block: int = DEFAULT_BLOCK,
    over_limit: str = "error",
    max_window: int = MAX_WINDOW_DEFAULT,
    overlap: int = OVERLAP_DEFAULT,
    limit: int | None = None,
    attention: str = "auto",
    budget_score: int = BUDGET_SCORE_BYTES,
    device=None,
    merge_tail: bool = True,
    progress: Callable[[int, int], None] | None = None,
):
    """``(h, stats)``: ``h`` [N, 1024] on CPU (model dtype, bf16 on real backbone).

    ``ids``: int [N] (numpy or torch). ``limit``: model max positions (default config's
    ``max_position_embeddings``). ``progress(done, total)``: called after each block.
    """
    import torch

    ids = torch.as_tensor(ids).to(torch.long).reshape(-1)
    n = int(ids.shape[0])
    if limit is None:
        limit = int(bb.text_model.config.max_position_embeddings)
    if device is None:
        device = next(bb.model.parameters()).device
    device = torch.device(device)
    if block % CHUNK_GDN and n > block:
        warnings.warn(
            f"block={block} is not a multiple of {CHUNK_GDN}: internal padding in the DeltaNet "
            "kernel shifts the chunk grid (valid, but slightly less close to single-pass forward)",
            stacklevel=2,
        )
    streams = stream_plan(
        n,
        limit=limit,
        over_limit=over_limit,
        max_window=max_window,
        overlap=overlap,
    )
    plans = [block_plan(end - start, block, merge_tail=merge_tail) for start, end, _ in streams]
    total = sum(len(p) for p in plans)
    stats = PrefillStats(
        n_tokens=n, n_streams=len(streams), n_blocks=total, block=block, attention=attention
    )
    cuda = device.type == "cuda"
    out = None
    done = 0
    t_tot = time.perf_counter()
    with _installed_attention(bb, attention, budget_score):
        for (start, end, keep_from), plan in zip(streams, plans, strict=True):
            t0 = time.perf_counter()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            for a, b, h in _stream_blocks(bb, ids[start:end], plan, attention, device):
                if out is None:
                    out = torch.empty((n, h.shape[-1]), dtype=h.dtype)
                # Keep only tokens with global index >= keep_from (overlap region stays
                # from the previous stream)
                from_idx = max(start + a, keep_from)
                if start + b > from_idx:
                    out[from_idx : start + b].copy_(h[from_idx - (start + a) :].cpu())
                if cuda:
                    torch.cuda.synchronize(device)
                    peak = torch.cuda.max_memory_allocated(device) / 2**20
                    stats.block_peak_MiB.append(round(peak, 1))
                    torch.cuda.reset_peak_memory_stats(device)
                    stats.peak_MiB = max(stats.peak_MiB or 0.0, peak)
                stats.block_seconds.append(round(time.perf_counter() - t0, 3))
                stats.block_tokens.append(a)
                t0 = time.perf_counter()
                done += 1
                del h
                if progress is not None:
                    progress(done, total)
    stats.seconds = round(time.perf_counter() - t_tot, 3)
    if out is None:
        out = torch.empty((0, 0))
    return out, stats


def encode_blocks(bb, ids, **kwargs):
    """Same as :func:`encode_blocks_with_stats` but returns only ``h`` [N, 1024] (CPU)."""
    return encode_blocks_with_stats(bb, ids, **kwargs)[0]
