"""Query-row attention recomputation (M1-S4-T1, QRHead PREREG gate A).

Contract: docs/01-architecture-and-repository.md#crmodelattention-m1.

Idea: The document is processed ONCE in cached blocks (:func:`build_prefix`:
DeltaNet recurrent state carried across blocks, full-attention KV cache as in
``cr.model.prefill``). The question is then processed AGAINST the cache
(:meth:`Prefix.continue_with`): its tokens are the query rows. On every
full-attention layer containing a requested head, we recompute
``softmax(q k^T / sqrt(d))`` using the V3-verified formula (``scripts/verify_v1_v3.py``,
``_linear``, ``_norm_as_mod``, ``manual_rope`` copied verbatim): ``(1 + w)`` norms and
fp32 dot product, partial RoPE (64 of 256 channels), GQA (Q head h -> KV head h // 4).
``q`` is computed from the module's input hidden states (pre-hook) and ``K`` comes from
what the module actually stored in cache (``cache.layers[l].keys`` post-update).
Never materializes ``n_ctx x n_ctx``: only ``n_q x n_kv`` per head in 32K key chunks.

After continuation the cache is restored (KV sliced back to prefix, DeltaNet states
restored), so the same prefix serves every question on the document and the null query.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

DEFAULT_BLOCK = 8192  # multiple of 64: DeltaNet chunk grid matches monolithic forward
KEY_CHUNK = 32768  # keys per chunk during fp32 score computation
# "fp32": fp32 scores (production). "eager_dtype": gate-A test only, replicates eager
# module arithmetic (matmul in model dtype, fp32 softmax, cast back to model dtype)
# to isolate formula error from eager bf16 rounding.
ARITHMETIC = "fp32"

__all__ = [
    "DEFAULT_BLOCK",
    "Prefix",
    "build_prefix",
    "query_rows_attention",
    "monolithic_rows",
]


# --------------------------------------------------------------------------- V3 (verbatim)


def _linear(x, lin):
    import torch.nn.functional as F

    weight = lin.weight.to(x.dtype)
    bias = lin.bias.to(x.dtype) if lin.bias is not None else None
    return F.linear(x, weight, bias)


def _norm_as_mod(x, mod):
    """Manual RMSNorm matching ``Qwen3_5RMSNorm`` (discovered in V3).

    Two non-standard details that a naive implementation gets wrong:
    weight is applied as ``(1 + w)`` (zero-initialized weight) and the weight
    product runs in **fp32**, casting back to ``x.dtype`` only at the end.
    """
    import torch

    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + mod.eps)
    out = out * (1.0 + mod.weight.float())
    return out.to(x.dtype)


def manual_rope(q, k, cos, sin):
    """Hand-written RoPE: rotates only the first ``cos.shape[-1]`` channels (partial)."""
    import torch

    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    rotary_dim = c.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    def rotate(t):
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    q_embed = torch.cat([(q_rot * c) + (rotate(q_rot) * s), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * c) + (rotate(k_rot) * s), k_pass], dim=-1)
    return q_embed, k_embed, rotary_dim


# --------------------------------------------------------------------------- per-layer math


def _q_rows(attn, hs, position_embeddings, n: int):
    """q (after norm and RoPE) for the last ``n`` rows of the block: ``[n_q_heads, n, head_dim]``."""
    import torch

    b = hs.shape[0]
    hd = attn.head_dim
    nh = attn.q_proj.out_features // (hd * 2)  # half of q_proj output is the gate
    cos, sin = position_embeddings
    hs_r = hs[:, -n:]
    q_lin, _gate = torch.chunk(_linear(hs_r, attn.q_proj).view(b, n, nh, hd * 2), 2, dim=-1)
    q = _norm_as_mod(q_lin, attn.q_norm).transpose(1, 2)
    q_man, _, _ = manual_rope(q, q, cos[:, -n:].to(q.dtype), sin[:, -n:].to(q.dtype))
    return q_man[0]


def _probabilities(q, keys, scaling: float, groups: int, heads: list[int]):
    """fp32 probabilities ``[len(heads), n, n_kv]`` for the last ``n`` rows over all keys.

    ``q`` ``[n_q_heads, n, d]``; ``keys`` ``[1, n_kv_heads, n_kv, d]`` (post-RoPE). Row i
    of the block sits at absolute position ``n_kv - n + i`` and sees keys ``j <= n_kv - n + i``.
    Scores are computed in fp32 (bf16 q and k cast in key chunks).
    """
    import torch

    n, n_kv = q.shape[1], keys.shape[2]
    out_list = []
    for h in heads:
        k = keys[0, h // groups]
        sc = torch.empty((n, n_kv), dtype=torch.float32, device=q.device)
        if ARITHMETIC == "eager_dtype":
            sc = ((q[h] @ k.transpose(0, 1)) * scaling).float()
        else:
            qh = q[h].float() * scaling
            for s in range(0, n_kv, KEY_CHUNK):
                e = min(s + KEY_CHUNK, n_kv)
                sc[:, s:e] = qh @ k[s:e].float().transpose(0, 1)
        tail = sc[:, n_kv - n :]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        tail.masked_fill_(mask, float("-inf"))
        p = torch.softmax(sc, dim=-1)
        out_list.append(p.to(q.dtype).float() if ARITHMETIC == "eager_dtype" else p)
        del sc
    return torch.stack(out_list)


# --------------------------------------------------------------------------- cache snapshot/restore


def _snapshot(cache):
    """Keep references to KV tensors (cache grows via ``cat`` so old tensors stay intact)
    and clone DeltaNet states (updated in-place via ``copy_``)."""
    s = []
    for layer in cache.layers:
        if hasattr(layer, "conv_states"):
            conv = {
                i: layer.conv_states[i].clone()
                for i in layer.conv_states
                if layer.is_conv_states_initialized[i]
            }
            rec = {
                i: layer.recurrent_states[i].clone()
                for i in layer.recurrent_states
                if layer.is_recurrent_states_initialized[i]
            }
            s.append(("lin", layer, conv, rec))
        else:
            s.append(("att", layer, getattr(layer, "keys", None), getattr(layer, "values", None)))
    return s


def _restore(snap) -> None:
    for kind, layer, a, b in snap:
        if kind == "lin":
            for i, t in a.items():
                layer.conv_states[i].copy_(t)
            for i, t in b.items():
                layer.recurrent_states[i].copy_(t)
        else:
            layer.keys, layer.values = a, b


def _forward_capturing(bb, cache, block_ids, pos0: int, heads, n_rows: int, attention: str):
    """Run one forward of ``block_ids`` [t] (positions ``pos0..``) against ``cache``.

    Returns fp32 probabilities of the last ``n_rows`` rows across all keys:
    ``[n_heads, n_rows, n_kv]`` (where ``n_kv`` is cache length after the block).
    """
    import torch

    device = next(bb.model.parameters()).device
    per_layer: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, (layer, h) in enumerate(heads):
        per_layer[layer].append((i, h))
    captured: dict[int, object] = {}
    results: dict[int, object] = {}
    hooks = []
    for li, entries in per_layer.items():
        attn = bb.layers[li].self_attn

        def pre(mod, args, kwargs, li=li):
            hs = args[0] if args else kwargs["hidden_states"]
            captured[li] = _q_rows(mod, hs, kwargs["position_embeddings"], n_rows)

        def post(mod, args, kwargs, out, li=li, entries=entries):
            q = captured.pop(li)
            keys = cache.layers[li].keys
            groups = mod.q_proj.out_features // (mod.head_dim * 2) // keys.shape[1]
            p = _probabilities(q, keys, mod.scaling, groups, [h for _, h in entries])
            results[li] = p

        hooks.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(attn.register_forward_hook(post, with_kwargs=True))
    x = block_ids.to(device).unsqueeze(0)
    pos = torch.arange(pos0, pos0 + x.shape[1], device=device).unsqueeze(0)
    masks = None if attention == "native" else {"full_attention": None, "linear_attention": None}
    try:
        with torch.no_grad():
            bb.text_model(
                input_ids=x, position_ids=pos, attention_mask=masks, cache=cache, use_cache=True
            )
    finally:
        for h in hooks:
            h.remove()
    n_kv = pos0 + x.shape[1]
    out = torch.empty((len(heads), n_rows, n_kv), dtype=torch.float32, device=device)
    for li, entries in per_layer.items():
        for j, (i, _h) in enumerate(entries):
            out[i] = results[li][j]
    return out


def _check_heads(bb, heads) -> list[tuple[int, int]]:
    full = set(bb.full_attention_layers())
    out = []
    for layer, h in heads:
        if layer not in full:
            raise ValueError(
                f"layer {layer}: not a full-attention layer of backbone {sorted(full)}"
            )
        attn = bb.layers[layer].self_attn
        nq = attn.q_proj.out_features // (attn.head_dim * 2)
        if not 0 <= h < nq:
            raise ValueError(f"head {h} out of range 0..{nq - 1}")
        out.append((int(layer), int(h)))
    return out


# --------------------------------------------------------------------------- API


@dataclass
class Prefix:
    """Document (or window) processed in blocks, with cache reusable across continuations."""

    bb: object
    cache: object
    n_ctx: int
    attention: str = "auto"
    budget_score: int = 512 << 20
    seconds: float = 0.0
    n_continuations: int = 0
    continuation_seconds: float = 0.0
    log: list = field(default_factory=list)

    def continue_with(self, query_ids, heads, *, with_query: bool = False):
        """Attention of ``query_ids`` rows (after the prefix) for ``heads``.

        Returns ``[n_heads, n_q, n_ctx]`` fp32 (on the backbone's device): columns are
        prefix tokens; probabilities are still normalized over ALL visible positions
        (prefix + already-seen question tokens). With ``with_query=True`` returns full
        rows ``[n_heads, n_q, n_ctx + n_q]``. Restores cache before returning.
        """
        import torch

        from cr.model.prefill import _installed_attention

        heads = _check_heads(self.bb, heads)
        ids = torch.as_tensor(query_ids).to(torch.long).reshape(-1)
        n_q = int(ids.shape[0])
        if n_q < 1:
            raise ValueError("empty query_ids")
        dev = next(self.bb.model.parameters()).device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        snap = _snapshot(self.cache)
        try:
            with _installed_attention(self.bb, self.attention, self.budget_score):
                out = _forward_capturing(
                    self.bb, self.cache, ids, self.n_ctx, heads, n_q, self.attention
                )
        finally:
            _restore(snap)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.n_continuations += 1
        self.continuation_seconds += time.perf_counter() - t0
        return out if with_query else out[:, :, : self.n_ctx]


def build_prefix(
    bb,
    context_ids,
    *,
    block: int = DEFAULT_BLOCK,
    attention: str = "auto",
    budget_score: int = 512 << 20,
) -> Prefix:
    """Process ``context_ids`` in blocks (exact vs single-pass up to bf16 noise)."""
    import torch

    from cr.model.prefill import _installed_attention, _new_cache, block_plan

    ids = torch.as_tensor(context_ids).to(torch.long).reshape(-1)
    n = int(ids.shape[0])
    if n < 1:
        raise ValueError("empty context")
    dev = next(bb.model.parameters()).device
    cache = _new_cache(bb)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    masks = None if attention == "native" else {"full_attention": None, "linear_attention": None}
    with _installed_attention(bb, attention, budget_score), torch.no_grad():
        for a, b in block_plan(n, block):
            x = ids[a:b].to(dev).unsqueeze(0)
            pos = torch.arange(a, b, device=dev).unsqueeze(0)
            bb.text_model(
                input_ids=x, position_ids=pos, attention_mask=masks, cache=cache, use_cache=True
            )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return Prefix(
        bb=bb,
        cache=cache,
        n_ctx=n,
        attention=attention,
        budget_score=budget_score,
        seconds=time.perf_counter() - t0,
    )


def query_rows_attention(
    backbone,
    context_ids,
    query_ids,
    heads,
    *,
    prefix: Prefix | None = None,
    block: int = DEFAULT_BLOCK,
    attention: str = "auto",
    with_query: bool = False,
):
    """Attention probabilities from query-token rows to all preceding positions.

    ``heads``: list of ``(layer, head)``. Returns ``[n_heads, n_q, n_ctx]`` fp32 (or
    ``[n_heads, n_q, n_ctx + n_q]`` with ``with_query``). If ``prefix`` is provided
    (already-processed document), ``context_ids`` is ignored and the question runs
    directly against the cache. Otherwise the document is processed in ``block`` chunks.
    """
    if prefix is None:
        prefix = build_prefix(backbone, context_ids, block=block, attention=attention)
    return prefix.continue_with(query_ids, heads, with_query=with_query)


def monolithic_rows(bb, ids, n_q: int, heads, *, attention: str = "auto"):
    """Test reference: ONE single forward over ``ids`` (document + question), rows of
    the last ``n_q`` positions: ``[n_heads, n_q, len(ids)]`` fp32."""
    import torch

    from cr.model.prefill import _installed_attention, _new_cache

    heads = _check_heads(bb, heads)
    ids = torch.as_tensor(ids).to(torch.long).reshape(-1)
    cache = _new_cache(bb)
    with _installed_attention(bb, attention, 512 << 20):
        return _forward_capturing(bb, cache, ids, 0, heads, n_q, attention)
