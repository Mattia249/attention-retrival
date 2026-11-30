"""Ricalcolo dell'attenzione delle righe di query (M1-S4-T1, cancello A della PREREG QRHead).

Contratto: docs/01-architettura-e-repository.md#armodelattention-m1.

Idea. Il documento si processa UNA volta a blocchi con una cache (:func:`costruisci_prefisso`:
DeltaNet con stato ricorrente portato fra i blocchi, attenzione piena con cache KV, come
``ar.model.prefill``). La domanda si processa poi CONTRO la cache (:meth:`Prefisso.continua`): i suoi
token sono le righe di query. Su ogni layer di attenzione piena che contiene una testa richiesta si
ricalcola ``softmax(q k^T / sqrt(d))`` con il ricalcolo VERIFICATO in V3 (``scripts/verify_v1_v3.py``,
funzioni ``_linear``, ``_norm_comme``, ``rope_manuale`` portate qui alla lettera): norme con peso
``(1 + w)`` e prodotto in fp32, RoPE parziale (64 canali su 256), GQA (testa Q h -> testa KV h // 4).
q si calcola dagli hidden state in ingresso al modulo (pre-hook) e le K sono quelle realmente
messe in cache dal modulo (``cache.layers[l].keys`` dopo l'aggiornamento): esattamente cio' che ha
usato il forward. Non si materializza mai n_ctx x n_ctx: solo ``n_q x n_kv`` per testa, a blocchi di
32K chiavi.

Dopo la continuazione la cache torna com'era (KV tagliate al prefisso, stati DeltaNet ripristinati):
lo stesso prefisso serve a tutte le domande del documento e alla query neutra.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

BLOCCO_DEFAULT = 8192  # multiplo di 64: la griglia a chunk di DeltaNet coincide col forward unico
CHUNK_CHIAVI = 32768  # chiavi per blocco nel calcolo dei punteggi fp32
# "fp32": punteggi in fp32 (produzione). "eager_dtype": solo per i test del cancello A, replica
# l'aritmetica del modulo eager (matmul nel dtype del modello, softmax fp32, cast al dtype), per
# separare l'errore di formula dall'arrotondamento bf16 dell'attenzione eager.
ARITMETICA = "fp32"

__all__ = [
    "BLOCCO_DEFAULT",
    "Prefisso",
    "costruisci_prefisso",
    "query_rows_attention",
    "righe_monolitico",
]


# --------------------------------------------------------------------------- V3 (alla lettera)


def _linear(x, lin):
    import torch.nn.functional as F

    weight = lin.weight.to(x.dtype)
    bias = lin.bias.to(x.dtype) if lin.bias is not None else None
    return F.linear(x, weight, bias)


def _norm_comme(x, mod):
    """RMSNorm applicata a mano, come `Qwen3_5RMSNorm` (scoperto in V3).

    Due dettagli non standard, che un'implementazione ingenua sbaglierebbe:
    il peso e` usato come ``(1 + w)`` (peso inizializzato a zero) e il prodotto
    con il peso avviene **in fp32**, con il cast al dtype di x solo alla fine.
    """
    import torch

    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + mod.eps)
    out = out * (1.0 + mod.weight.float())
    return out.to(x.dtype)


def rope_manuale(q, k, cos, sin):
    """RoPE scritta a mano: ruota solo i primi ``cos.shape[-1]`` canali (parziale)."""
    import torch

    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    rotary_dim = c.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    def ruota(t):
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    q_embed = torch.cat([(q_rot * c) + (ruota(q_rot) * s), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * c) + (ruota(k_rot) * s), k_pass], dim=-1)
    return q_embed, k_embed, rotary_dim


# --------------------------------------------------------------------------- calcolo per layer


def _q_righe(attn, hs, position_embeddings, n: int):
    """q (dopo norma e RoPE) delle ultime ``n`` righe del blocco: ``[n_teste_q, n, head_dim]``."""
    import torch

    b = hs.shape[0]
    hd = attn.head_dim
    nh = attn.q_proj.out_features // (hd * 2)  # meta' dell'uscita di q_proj e' il gate
    cos, sin = position_embeddings
    hs_r = hs[:, -n:]
    q_lin, _gate = torch.chunk(_linear(hs_r, attn.q_proj).view(b, n, nh, hd * 2), 2, dim=-1)
    q = _norm_comme(q_lin, attn.q_norm).transpose(1, 2)
    q_man, _, _ = rope_manuale(q, q, cos[:, -n:].to(q.dtype), sin[:, -n:].to(q.dtype))
    return q_man[0]


def _probabilita(q, keys, scaling: float, gruppi: int, teste: list[int]):
    """Probabilita' fp32 ``[len(teste), n, n_kv]`` delle ultime ``n`` righe su tutte le chiavi.

    ``q`` ``[n_teste_q, n, d]``; ``keys`` ``[1, n_kv_heads, n_kv, d]`` (dopo RoPE). La riga i del blocco
    sta alla posizione assoluta ``n_kv - n + i``: vede le chiavi ``j <= n_kv - n + i``. Punteggi in
    fp32 (q e k in bf16 si portano a fp32 un blocco di chiavi alla volta).
    """
    import torch

    n, n_kv = q.shape[1], keys.shape[2]
    fuori = []
    for h in teste:
        k = keys[0, h // gruppi]
        sc = torch.empty((n, n_kv), dtype=torch.float32, device=q.device)
        if ARITMETICA == "eager_dtype":
            sc = ((q[h] @ k.transpose(0, 1)) * scaling).float()
        else:
            qh = q[h].float() * scaling
            for s in range(0, n_kv, CHUNK_CHIAVI):
                e = min(s + CHUNK_CHIAVI, n_kv)
                sc[:, s:e] = qh @ k[s:e].float().transpose(0, 1)
        coda = sc[:, n_kv - n :]
        vieta = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        coda.masked_fill_(vieta, float("-inf"))
        p = torch.softmax(sc, dim=-1)
        fuori.append(p.to(q.dtype).float() if ARITMETICA == "eager_dtype" else p)
        del sc
    return torch.stack(fuori)


# --------------------------------------------------------------------------- cache: stato e ripristino


def _snapshot(cache):
    """Riferimenti alle KV (la cache cresce per ``cat``: il vecchio tensore resta intatto) e copie
    degli stati DeltaNet (aggiornati sul posto con ``copy_``)."""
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


def _ripristina(snap) -> None:
    for tipo, layer, a, b in snap:
        if tipo == "lin":
            for i, t in a.items():
                layer.conv_states[i].copy_(t)
            for i, t in b.items():
                layer.recurrent_states[i].copy_(t)
        else:
            layer.keys, layer.values = a, b


def _forward_catturando(bb, cache, ids_blocco, pos0: int, heads, n_righe: int, attenzione: str):
    """Un forward del blocco ``ids_blocco`` [t] (posizioni ``pos0..``) contro ``cache``.

    Per ogni testa richiesta ritorna le probabilita' fp32 delle ultime ``n_righe`` righe del blocco
    su tutte le chiavi: ``[n_teste, n_righe, n_kv]`` (n_kv = lunghezza della cache dopo il blocco).
    """
    import torch

    device = next(bb.model.parameters()).device
    per_layer: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, (layer, h) in enumerate(heads):
        per_layer[layer].append((i, h))
    catturato: dict[int, object] = {}
    risultati: dict[int, object] = {}
    hook = []
    for li, voci in per_layer.items():
        attn = bb.layers[li].self_attn

        def pre(mod, args, kwargs, li=li):
            hs = args[0] if args else kwargs["hidden_states"]
            catturato[li] = _q_righe(mod, hs, kwargs["position_embeddings"], n_righe)

        def post(mod, args, kwargs, out, li=li, voci=voci):
            q = catturato.pop(li)
            keys = cache.layers[li].keys
            gruppi = mod.q_proj.out_features // (mod.head_dim * 2) // keys.shape[1]
            p = _probabilita(q, keys, mod.scaling, gruppi, [h for _, h in voci])
            risultati[li] = p

        hook.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
        hook.append(attn.register_forward_hook(post, with_kwargs=True))
    x = ids_blocco.to(device).unsqueeze(0)
    pos = torch.arange(pos0, pos0 + x.shape[1], device=device).unsqueeze(0)
    maschere = None if attenzione == "nativa" else {"full_attention": None, "linear_attention": None}
    try:
        with torch.no_grad():
            bb.text_model(
                input_ids=x, position_ids=pos, attention_mask=maschere, cache=cache, use_cache=True
            )
    finally:
        for h in hook:
            h.remove()
    n_kv = pos0 + x.shape[1]
    out = torch.empty((len(heads), n_righe, n_kv), dtype=torch.float32, device=device)
    for li, voci in per_layer.items():
        for j, (i, _h) in enumerate(voci):
            out[i] = risultati[li][j]
    return out


def _controlla_teste(bb, heads) -> list[tuple[int, int]]:
    pieni = set(bb.full_attention_layers())
    out = []
    for layer, h in heads:
        if layer not in pieni:
            raise ValueError(f"layer {layer}: non e' un layer di attenzione piena del backbone {sorted(pieni)}")
        attn = bb.layers[layer].self_attn
        nq = attn.q_proj.out_features // (attn.head_dim * 2)
        if not 0 <= h < nq:
            raise ValueError(f"testa {h} fuori da 0..{nq - 1}")
        out.append((int(layer), int(h)))
    return out


# --------------------------------------------------------------------------- API


@dataclass
class Prefisso:
    """Documento (o finestra) processato a blocchi, con cache riusabile per piu' continuazioni."""

    bb: object
    cache: object
    n_ctx: int
    attenzione: str = "auto"
    budget_score: int = 512 << 20
    secondi: float = 0.0
    n_continuazioni: int = 0
    secondi_continuazioni: float = 0.0
    log: list = field(default_factory=list)

    def continua(self, query_ids, heads, *, con_query: bool = False):
        """Attenzione delle righe di ``query_ids`` (dopo il prefisso) per le teste ``heads``.

        Ritorna ``[n_teste, n_q, n_ctx]`` fp32 (sul device del backbone): le colonne sono i token
        del prefisso; le probabilita' sono pero' normalizzate su TUTTE le posizioni visibili (prefisso
        e token della domanda gia' visti). Con ``con_query=True`` ritorna le righe complete
        ``[n_teste, n_q, n_ctx + n_q]`` (colonne della domanda oltre la diagonale a zero). Al ritorno
        la cache e' identica a prima della chiamata.
        """
        import torch

        from ar.model.prefill import _attenzione_installata

        heads = _controlla_teste(self.bb, heads)
        ids = torch.as_tensor(query_ids).to(torch.long).reshape(-1)
        n_q = int(ids.shape[0])
        if n_q < 1:
            raise ValueError("query_ids vuota")
        dev = next(self.bb.model.parameters()).device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        snap = _snapshot(self.cache)
        try:
            with _attenzione_installata(self.bb, self.attenzione, self.budget_score):
                out = _forward_catturando(
                    self.bb, self.cache, ids, self.n_ctx, heads, n_q, self.attenzione
                )
        finally:
            _ripristina(snap)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.n_continuazioni += 1
        self.secondi_continuazioni += time.perf_counter() - t0
        return out if con_query else out[:, :, : self.n_ctx]


def costruisci_prefisso(
    bb,
    context_ids,
    *,
    blocco: int = BLOCCO_DEFAULT,
    attenzione: str = "auto",
    budget_score: int = 512 << 20,
) -> Prefisso:
    """Processa ``context_ids`` a blocchi (esatto rispetto al forward unico, a meno del rumore bf16)."""
    import torch

    from ar.model.prefill import _attenzione_installata, _nuova_cache, piano_blocchi

    ids = torch.as_tensor(context_ids).to(torch.long).reshape(-1)
    n = int(ids.shape[0])
    if n < 1:
        raise ValueError("contesto vuoto")
    dev = next(bb.model.parameters()).device
    cache = _nuova_cache(bb)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    maschere = None if attenzione == "nativa" else {"full_attention": None, "linear_attention": None}
    with _attenzione_installata(bb, attenzione, budget_score), torch.no_grad():
        for a, b in piano_blocchi(n, blocco):
            x = ids[a:b].to(dev).unsqueeze(0)
            pos = torch.arange(a, b, device=dev).unsqueeze(0)
            bb.text_model(
                input_ids=x, position_ids=pos, attention_mask=maschere, cache=cache, use_cache=True
            )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return Prefisso(
        bb=bb,
        cache=cache,
        n_ctx=n,
        attenzione=attenzione,
        budget_score=budget_score,
        secondi=time.perf_counter() - t0,
    )


def query_rows_attention(
    backbone,
    context_ids,
    query_ids,
    heads,
    *,
    prefisso: Prefisso | None = None,
    blocco: int = BLOCCO_DEFAULT,
    attenzione: str = "auto",
    con_query: bool = False,
):
    """Probabilita' di attenzione dalle righe dei token di query alle posizioni precedenti.

    ``heads``: lista di ``(layer, testa)``. Ritorna ``[n_heads, n_q, n_ctx]`` fp32 (o
    ``[n_heads, n_q, n_ctx + n_q]`` con ``con_query``). Se ``prefisso`` e' dato (documento gia'
    processato) ``context_ids`` si ignora e il documento non si ricalcola: la domanda si processa
    contro la cache. Altrimenti il documento si processa a blocchi di ``blocco`` token.
    """
    if prefisso is None:
        prefisso = costruisci_prefisso(backbone, context_ids, blocco=blocco, attenzione=attenzione)
    return prefisso.continua(query_ids, heads, con_query=con_query)


def righe_monolitico(bb, ids, n_q: int, heads, *, attenzione: str = "auto"):
    """Riferimento per i test: UN solo forward di ``ids`` (documento + domanda), righe delle ultime
    ``n_q`` posizioni: ``[n_teste, n_q, len(ids)]`` fp32 (con ``attenzione="nativa"`` e il backbone
    configurato ``eager`` e' la stessa esecuzione del modulo)."""
    import torch

    from ar.model.prefill import _attenzione_installata, _nuova_cache

    heads = _controlla_teste(bb, heads)
    ids = torch.as_tensor(ids).to(torch.long).reshape(-1)
    cache = _nuova_cache(bb)
    with _attenzione_installata(bb, attenzione, 512 << 20):
        return _forward_catturando(bb, cache, ids, 0, heads, n_q, attenzione)
