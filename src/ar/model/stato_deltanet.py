"""Stato ricorrente dei layer Gated DeltaNet (sonda 3): stati finali per documento e query del modulo.

Orientamento (controllato contro ``Qwen3_5GatedDeltaNet`` di transformers, ``torch_chunk_gated_delta_rule``
e ``torch_recurrent_gated_delta_rule``): lo stato per testa ha forma ``[d_k, d_v]`` (CHIAVE x VALORE) e
l'uscita del token ``t`` e' ``o_t = S_t^T q_t`` (riga chiave sommata col q, ``(S * q[:, None]).sum(-2)``),
dove ``S_t`` e' lo stato DOPO l'aggiornamento col token ``t`` e ``q_t`` e':

    mixed = in_proj_qkv(x) -> conv1d causale depthwise (kernel 4) -> SiLU -> split [q | k | v]
    q = l2norm(q, eps=1e-6) / sqrt(d_k)          (in fp32; teste ripetute se Hk != Hv)

Quindi la lettura dello stato finale con il q dell'ULTIMO token riproduce l'uscita del ramo ricorrente
(prima della norma gated e della ``out_proj``) dell'ultimo token. Per una domanda codificata da sola
(nessuna cache) la conv parte da zeri: e' la stessa preparazione del modulo con ``cache=None``.

Nessun addestramento: tutto sul backbone congelato.
"""

from __future__ import annotations

import contextlib
import time

LAYER_DELTANET = (0, 1, 2, 4, 5, 6, 8, 9, 10)  # layer DeltaNet sotto il 12 (3, 7, 11 sono attenzione piena)
LIMITE_POSIZIONI = 262144


def q_da_modulo(modulo, hidden_states):
    """``q`` [B, T, Hv, d_k] fp32, preparato come nel ramo ricorrente del modulo (senza cache)."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn, l2norm

    mixed = modulo.in_proj_qkv(hidden_states).transpose(1, 2)
    mixed = causal_conv1d_fn(
        mixed, modulo.conv1d.weight.squeeze(1), modulo.conv1d.bias, activation=modulo.activation
    )
    mixed = mixed.transpose(1, 2)
    q = mixed[..., : modulo.key_dim]
    b, t, _ = q.shape
    q = q.reshape(b, t, -1, modulo.head_k_dim)
    if modulo.num_k_heads != modulo.num_v_heads:
        q = q.repeat_interleave(modulo.num_v_heads // modulo.num_k_heads, dim=2)
    q = q.to(torch.float32)
    return l2norm(q, dim=-1, eps=1e-6) * (modulo.head_k_dim**-0.5)


def lettura(q, stato):
    """``o = S^T q`` per testa: ``q`` [..., H, d_k], ``stato`` [H, d_k, d_v] -> [..., H, d_v]."""
    import torch

    return torch.einsum("...hk,hkv->...hv", q, stato)


@contextlib.contextmanager
def cattura_q(bb, layers=LAYER_DELTANET):
    """Hook sui moduli DeltaNet: ``store[l]`` = q [T, H, d_k] fp32 del batch 0 (ultima esecuzione)."""
    store: dict[int, object] = {}
    hooks = []
    for l in layers:
        mod = bb.layers[l].linear_attn

        def pre(m, args, kwargs, l=l):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            store[l] = q_da_modulo(m, hs)[0]

        hooks.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        yield store
    finally:
        for h in hooks:
            h.remove()


def stati_finali(bb, ids, *, blocco: int = 8192, attenzione: str = "auto", limite: int = LIMITE_POSIZIONI,
                 layers=LAYER_DELTANET, device=None):
    """Stati ricorrenti finali di UNA passata continua sul documento (prefill a blocchi con cache).

    Ritorna ``(stati, info)``: ``stati`` fp32 CPU ``[len(layers), Hv, d_k, d_v]``; ``info`` con
    ``n_token``, ``inizio`` (primo token del flusso: 0 se il documento sta nelle posizioni del modello;
    altrimenti ``n - limite``, i token prima NON entrano nello stato: sono oltre il limite di posizioni)
    e ``secondi``.
    """
    import torch

    from ar.model import prefill as P

    ids = torch.as_tensor(ids).to(torch.long).reshape(-1)
    n = int(ids.shape[0])
    if device is None:
        device = next(bb.model.parameters()).device
    device = torch.device(device)
    inizio = max(0, n - limite)
    flusso = ids[inizio:]
    piano = P.piano_blocchi(len(flusso), blocco)
    cache = P._nuova_cache(bb)
    maschere = None if attenzione == "nativa" else {"full_attention": None, "linear_attention": None}
    t0 = time.perf_counter()
    with P._attenzione_installata(bb, attenzione, P.BUDGET_SCORE_BYTES):
        for a, b in piano:
            x = flusso[a:b].to(device).unsqueeze(0)
            pos = torch.arange(a, b, device=device).unsqueeze(0)
            with torch.no_grad():
                bb.text_model(
                    input_ids=x, position_ids=pos, attention_mask=maschere, cache=cache, use_cache=True
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    stati = torch.stack(
        [cache.get_recurrent_state(l, state_idx=0)[0].float().cpu() for l in layers]
    )
    return stati, {"n_token": n, "inizio": inizio, "secondi": round(time.perf_counter() - t0, 3)}
