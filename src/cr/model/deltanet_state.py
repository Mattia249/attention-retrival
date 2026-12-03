"""Recurrent state of Gated DeltaNet layers (probe 3): per-doc final states and query readouts.

Orientation (verified against transformers' ``Qwen3_5GatedDeltaNet``,
``torch_chunk_gated_delta_rule``, and ``torch_recurrent_gated_delta_rule``):
per-head state has shape ``[d_k, d_v]`` (KEY x VALUE) and token ``t`` output is
``o_t = S_t^T q_t`` (key axis summed with q, ``(S * q[:, None]).sum(-2)``),
where ``S_t`` is the state AFTER updating with token ``t`` and ``q_t`` is:

    mixed = in_proj_qkv(x) -> causal depthwise conv1d (kernel 4) -> SiLU -> split [q | k | v]
    q = l2norm(q, eps=1e-6) / sqrt(d_k)          (fp32; heads repeated if Hk != Hv)

Reading the final state with the LAST token's ``q`` reproduces the recurrent branch
output (before gated norm and ``out_proj``) of the last token. For a standalone question
(no cache), conv starts from zeros: identical preparation with ``cache=None``.

No training: everything uses the frozen backbone.
"""

from __future__ import annotations

import contextlib
import time

DELTANET_LAYERS = (0, 1, 2, 4, 5, 6, 8, 9, 10)  # DeltaNet layers below 12 (3, 7, 11 are full attn)
POSITION_LIMIT = 262144


def q_from_module(module, hidden_states):
    """``q`` [B, T, Hv, d_k] fp32, prepared like the module's recurrent branch (no cache)."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn, l2norm

    mixed = module.in_proj_qkv(hidden_states).transpose(1, 2)
    mixed = causal_conv1d_fn(
        mixed, module.conv1d.weight.squeeze(1), module.conv1d.bias, activation=module.activation
    )
    mixed = mixed.transpose(1, 2)
    q = mixed[..., : module.key_dim]
    b, t, _ = q.shape
    q = q.reshape(b, t, -1, module.head_k_dim)
    if module.num_k_heads != module.num_v_heads:
        q = q.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
    q = q.to(torch.float32)
    return l2norm(q, dim=-1, eps=1e-6) * (module.head_k_dim**-0.5)


def read_state(q, state):
    """``o = S^T q`` per head: ``q`` [..., H, d_k], ``state`` [H, d_k, d_v] -> [..., H, d_v]."""
    import torch

    return torch.einsum("...hk,hkv->...hv", q, state)


@contextlib.contextmanager
def capture_q(bb, layers=DELTANET_LAYERS):
    """Hook DeltaNet modules: ``store[l]`` = q [T, H, d_k] fp32 for batch 0 (last run)."""
    store: dict[int, object] = {}
    hooks = []
    for l in layers:
        mod = bb.layers[l].linear_attn

        def pre(m, args, kwargs, l=l):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            store[l] = q_from_module(m, hs)[0]

        hooks.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        yield store
    finally:
        for h in hooks:
            h.remove()


def final_states(
    bb,
    ids,
    *,
    block: int = 8192,
    attention: str = "auto",
    limit: int = POSITION_LIMIT,
    layers=DELTANET_LAYERS,
    device=None,
):
    """Final recurrent states from ONE continuous pass over the document (cached block prefill).

    Returns ``(states, info)``: ``states`` fp32 CPU ``[len(layers), Hv, d_k, d_v]``;
    ``info`` has ``n_tokens``, ``start`` (first stream token: 0 if doc fits within model
    positions; otherwise ``n - limit`` — earlier tokens do NOT enter the state), and
    ``seconds``.
    """
    import torch

    from cr.model import prefill as P

    ids = torch.as_tensor(ids).to(torch.long).reshape(-1)
    n = int(ids.shape[0])
    if device is None:
        device = next(bb.model.parameters()).device
    device = torch.device(device)
    start = max(0, n - limit)
    stream = ids[start:]
    plan = P.block_plan(len(stream), block)
    cache = P._new_cache(bb)
    masks = None if attention == "native" else {"full_attention": None, "linear_attention": None}
    t0 = time.perf_counter()
    with P._installed_attention(bb, attention, P.BUDGET_SCORE_BYTES):
        for a, b in plan:
            x = stream[a:b].to(device).unsqueeze(0)
            pos = torch.arange(a, b, device=device).unsqueeze(0)
            with torch.no_grad():
                bb.text_model(
                    input_ids=x, position_ids=pos, attention_mask=masks, cache=cache, use_cache=True
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    states = torch.stack(
        [cache.get_recurrent_state(l, state_idx=0)[0].float().cpu() for l in layers]
    )
    return states, {"n_tokens": n, "start": start, "seconds": round(time.perf_counter() - t0, 3)}
