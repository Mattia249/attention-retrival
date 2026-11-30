"""Prefill a blocchi con cache ESATTO per il backbone troncato (hidden state al layer L).

Problema: ``Backbone.encode`` fa un solo forward sull'intero documento, e il picco di VRAM cresce
con la lunghezza (12,5 GB a 103K token, 16,5 GB a 136K, OOM sopra ~190K sulla 3090). Qui il
documento si processa a blocchi di ``blocco`` token con una cache che porta lo stato da un blocco
al successivo, e la VRAM e' limitata dal blocco, non dal documento. Il risultato e' lo stesso del
forward unico (a meno del rumore numerico bf16), non un'approssimazione:

* **Gated DeltaNet** (9 layer su 12): ``Qwen3_5GatedDeltaNet`` accetta blocchi con cache e porta
  lo stato di convoluzione (ultimi 4 token) e lo stato ricorrente (fp32) da un blocco al
  successivo. Con ``blocco`` multiplo di 64 la griglia interna a chunk di 64 del kernel coincide con
  quella del forward unico.
* **Attenzione piena** (layer 3, 7, 11): le K/V di tutti i blocchi precedenti stanno nella cache
  (``DynamicCache``: ~6 KB/token per i 3 layer, 1,8 GB a 300K token, 3,7 GB a 600K) e i blocchi
  attendono su prefisso + blocco corrente con maschera causale "in basso a destra".
* **Posizioni**: ``position_ids`` assoluti passati esplicitamente a ogni blocco (RoPE parziale).

La maschera densa ``[q x kv]`` di transformers (con cache) a kv = 600K e q = 8192 pesa 5-10 GB: qui
non si crea mai. Si passa ``attention_mask={"full_attention": None, "linear_attention": None}``
(il modello salta allora la costruzione) e si installa una funzione di attenzione propria
(:func:`_attenzione_blocchi`) con due backend, scelti da ``attenzione``:

* ``"sdpa"``: ``scaled_dot_product_attention`` con ``CausalBias`` lower-right, una testa alla volta
  (le K/V non si espandono a 8 teste: niente transitori da GB). Su CUDA, PRIMA si verifica che il
  backend flash/efficient sia usabile per quelle forme (``can_use_*_attention``): senza,
  ``CausalBias``
  materializzerebbe la maschera densa in silenzio; qui invece si solleva un errore.
* ``"manuale"``: softmax online a blocchi di chiavi con matmul, solo torch: nessuna dipendenza da
  un kernel, memoria governata da ``budget_score`` (punteggi fp32 per blocco). E' il ripiego e
  il riferimento dei test; piu' lento dei kernel fusi.
* ``"auto"`` (default): ``sdpa`` su CUDA se il pre-controllo passa, altrimenti ``manuale``.
* ``"nativa"``: nessuna sostituzione, transformers costruisce la maschera densa (solo per
  confronti e test: non scala).

Oltre ``limite`` token (``max_position_embeddings``, 262144) le posizioni escono da quanto il
modello
ha visto in addestramento. La politica la sceglie il chiamante (``oltre_limite``): ``"errore"``
(default), ``"estrapola"`` (un solo flusso, posizioni oltre il limite, qualita' ignota) o
``"finestre"`` (flussi indipendenti di al piu' ``finestra_max`` token con ``sovrapposizione``;
per ogni token resta la copia della finestra precedente, come ``ar.train.hidden.piano_finestre``).
"""

from __future__ import annotations

import contextlib
import copy
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field

METODO = "prefill_a_blocchi"
BLOCCO_DEFAULT = 8192
FINESTRA_MAX_DEFAULT = 262144
SOVRAPPOSIZIONE_DEFAULT = 32768
CHUNK_GDN = 64  # chunk interno del kernel gated-delta (torch_chunk_gated_delta_rule)
POLITICHE_OLTRE_LIMITE = ("errore", "estrapola", "finestre")
ATTENZIONI = ("auto", "sdpa", "manuale", "nativa")
NOME_ATTENZIONE = "prefill_blocchi"
BUDGET_SCORE_BYTES = 512 << 20  # punteggi fp32 per blocco di chiavi nel backend "manuale"

__all__ = [
    "METODO",
    "StatsPrefill",
    "codifica_a_blocchi",
    "codifica_a_blocchi_con_stats",
    "descrizione_metodo",
    "piano_blocchi",
    "piano_flussi",
]


# --------------------------------------------------------------------------- piani


def piano_blocchi(n: int, blocco: int, *, unisci_coda: bool = True) -> list[tuple[int, int]]:
    """``[(a, b)]``: blocchi consecutivi di ``blocco`` token su ``[0, n)``.

    Con ``unisci_coda`` un ultimo blocco di 1 solo token si fonde col precedente: un blocco di
    un token prenderebbe il ramo "decode" del layer DeltaNet (kernel diverso), non quello a chunk.
    """
    if blocco < 1:
        raise ValueError("blocco deve essere >= 1")
    if n <= 0:
        return []
    out = [(a, min(a + blocco, n)) for a in range(0, n, blocco)]
    if unisci_coda and len(out) > 1 and out[-1][1] - out[-1][0] == 1:
        a, _ = out[-2]
        out[-2:] = [(a, n)]
    return out


def piano_flussi(
    n: int,
    *,
    limite: int,
    oltre_limite: str = "errore",
    finestra_max: int = FINESTRA_MAX_DEFAULT,
    sovrapposizione: int = SOVRAPPOSIZIONE_DEFAULT,
) -> list[tuple[int, int, int]]:
    """``[(inizio, fine, tieni_da)]`` dei flussi indipendenti (ognuno riparte da posizione 0)."""
    from ar.train.hidden import piano_finestre

    if oltre_limite not in POLITICHE_OLTRE_LIMITE:
        raise ValueError(f"oltre_limite={oltre_limite!r}: valori ammessi {POLITICHE_OLTRE_LIMITE}")
    if n <= 0:
        return []
    if n <= limite or oltre_limite == "estrapola":
        return [(0, n, 0)]
    if oltre_limite == "errore":
        raise ValueError(
            f"documento di {n} token oltre il limite di posizioni del modello ({limite}): "
            "scegli oltre_limite='finestre' (flussi indipendenti) o 'estrapola' (qualita' ignota)"
        )
    if finestra_max > limite:
        raise ValueError(f"finestra_max={finestra_max} oltre il limite di posizioni {limite}")
    return piano_finestre(n, finestra_max, sovrapposizione)


def descrizione_metodo(
    *,
    blocco: int,
    oltre_limite: str,
    n_token: int,
    limite: int,
    finestra_max: int = FINESTRA_MAX_DEFAULT,
    sovrapposizione: int = SOVRAPPOSIZIONE_DEFAULT,
    attenzione: str = "auto",
) -> dict:
    """Campi del metodo per la voce di manifest di un documento (e per il manifest in testa).

    ``finestra`` e ``sovrapposizione`` compaiono solo se il documento e' davvero andato a finestre.
    """
    piano = piano_flussi(
        n_token,
        limite=limite,
        oltre_limite="estrapola" if oltre_limite == "errore" else oltre_limite,
        finestra_max=finestra_max,
        sovrapposizione=sovrapposizione,
    )
    voce = {
        "metodo": METODO,
        "blocco": blocco,
        "oltre_limite": oltre_limite,
        "limite_posizioni": limite,
        "attenzione": attenzione,
        "n_finestre": len(piano),
        "finestra": None,
        "sovrapposizione": None,
        "estrapolato": bool(oltre_limite == "estrapola" and n_token > limite),
    }
    if len(piano) > 1:
        voce["finestra"] = finestra_max
        voce["sovrapposizione"] = sovrapposizione
    return voce


# --------------------------------------------------------------------------- statistiche


@dataclass
class StatsPrefill:
    n_token: int = 0
    n_flussi: int = 0
    n_blocchi: int = 0
    blocco: int = 0
    attenzione: str = ""
    secondi: float = 0.0
    picco_MiB: float | None = None  # solo CUDA: massimo dei picchi dei blocchi
    secondi_blocchi: list[float] = field(default_factory=list)
    picco_blocchi_MiB: list[float] = field(default_factory=list)  # solo CUDA, per blocco
    token_blocchi: list[int] = field(default_factory=list)  # token gia' in cache al blocco

    def a_dict(self, *, dettaglio: bool = False) -> dict:
        d = asdict(self)
        if not dettaglio:
            for k in ("secondi_blocchi", "picco_blocchi_MiB", "token_blocchi"):
                d.pop(k)
        return d


# --------------------------------------------------------------------------- attenzione


class _Stato:
    """Impostazioni lette dalla funzione di attenzione registrata (una per processo)."""

    backend = "manuale"  # "sdpa" | "manuale"
    auto = False
    budget_score = BUDGET_SCORE_BYTES
    kernel_ok: dict = {}


def _kernel_fuso_usabile(q1, k1, v1) -> bool:
    """``True`` se su CUDA flash o efficient accettano queste forme (senza maschera esplicita)."""
    from torch.backends.cuda import SDPAParams, can_use_efficient_attention, can_use_flash_attention

    p = SDPAParams(q1, k1, v1, None, 0.0, False, False)
    return bool(can_use_flash_attention(p, False) or can_use_efficient_attention(p, False))


def _attenzione_sdpa(query, key, value, scaling):
    """SDPA con maschera causale lower-right, una testa di query alla volta (no expand GQA)."""
    import torch
    import torch.nn.functional as F

    _, h, q, d = query.shape
    kv_heads, n_kv = key.shape[1], key.shape[2]
    g = h // kv_heads
    cuda = query.device.type == "cuda"
    if cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.attention.bias import causal_lower_right

        # niente backend math: se flash/efficient non vanno, solleva invece di consumare memoria
        contesto = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    else:
        contesto = contextlib.nullcontext()
    if q == n_kv:  # primo blocco: causale pura
        k = key.repeat_interleave(g, dim=1) if g > 1 else key
        v = value.repeat_interleave(g, dim=1) if g > 1 else value
        with contesto:
            return F.scaled_dot_product_attention(query, k, v, is_causal=True, scale=scaling)
    if cuda:
        maschera = causal_lower_right(q, n_kv)
    else:  # CPU (test): maschera densa, ammessa solo per forme piccole
        maschera = torch.ones(q, n_kv, dtype=torch.bool, device=query.device).tril(n_kv - q)
    out = torch.empty_like(query)
    with contesto:
        for i in range(h):
            j = i // g
            out[:, i : i + 1] = F.scaled_dot_product_attention(
                query[:, i : i + 1],
                key[:, j : j + 1],
                value[:, j : j + 1],
                attn_mask=maschera,
                scale=scaling,
            )
    return out


def _attenzione_manuale(query, key, value, scaling, budget_bytes):
    """Softmax online a blocchi di chiavi; le teste Q di un gruppo GQA si impilano sulle righe.

    Maschera: chiave ``j`` visibile alla riga ``i`` (posizione assoluta ``P + i``) se ``j <= P+i``.
    Punteggi in fp32 (le K si portano a fp32 un blocco alla volta), P in dtype del modello come i
    kernel fusi. Memoria: ``kv_heads * (g*q) * blocco_chiavi * 4`` byte per i punteggi.
    """
    import torch

    _, h, q, d = query.shape
    kv_heads, n_kv = key.shape[1], key.shape[2]
    g = h // kv_heads
    p0 = n_kv - q
    rows = g * q
    # [kv_heads, g*q, d]: la riga r = gi*q + i appartiene alla posizione assoluta p0 + (r % q)
    qf = query[0].reshape(kv_heads, rows, d).float() * scaling
    kb = int(max(256, budget_bytes // (kv_heads * rows * 4)))
    pos_riga = p0 + (torch.arange(rows, device=query.device) % q)
    m = torch.full((kv_heads, rows), float("-inf"), device=query.device, dtype=torch.float32)
    den = torch.zeros((kv_heads, rows), device=query.device, dtype=torch.float32)
    acc = torch.zeros((kv_heads, rows, d), device=query.device, dtype=torch.float32)
    for s in range(0, n_kv, kb):
        e = min(s + kb, n_kv)
        sc = torch.matmul(qf, key[0, :, s:e].float().transpose(-1, -2))
        if e - 1 > p0:  # il blocco tocca la zona dove la causalita' conta
            j = torch.arange(s, e, device=query.device)
            sc.masked_fill_(j[None, :] > pos_riga[:, None], float("-inf"))
        m_nuovo = torch.maximum(m, sc.amax(dim=-1))
        alfa = torch.exp(m - m_nuovo)  # al primo blocco: exp(-inf) = 0 (m_nuovo e' finito)
        sc.sub_(m_nuovo[..., None]).exp_()
        den = den * alfa + sc.sum(dim=-1)
        acc = acc * alfa[..., None] + torch.matmul(sc.to(value.dtype), value[0, :, s:e]).float()
        m = m_nuovo
        del sc
    out = (acc / den[..., None]).reshape(h, q, d)
    return out.unsqueeze(0).to(query.dtype)


def _attenzione_blocchi(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """Attenzione registrata in ``AttentionInterface`` (firma di ``sdpa_attention_forward``)."""
    if query.shape[0] != 1:
        raise ValueError("prefill a blocchi: supporta solo batch 1")
    if attention_mask is not None:
        raise ValueError("prefill a blocchi: la maschera si calcola da se' (attention_mask=None)")
    scaling = scaling if scaling is not None else query.shape[-1] ** -0.5
    backend = _Stato.backend
    if query.device.type == "cuda" and backend == "sdpa" and query.shape[2] != key.shape[2]:
        chiave = (query.dtype, query.shape[-1])
        if chiave not in _Stato.kernel_ok:
            _Stato.kernel_ok[chiave] = _kernel_fuso_usabile(query[:, :1], key[:, :1], value[:, :1])
        if not _Stato.kernel_ok[chiave]:
            if _Stato.auto:
                warnings.warn(
                    "prefill: flash/efficient non usabili per queste forme, ripiego su 'manuale'",
                    stacklevel=2,
                )
                _Stato.backend = backend = "manuale"
            else:
                raise RuntimeError(
                    f"prefill: nessun kernel flash/efficient per q{tuple(query.shape)} "
                    f"k{tuple(key.shape)} {query.dtype}: CausalBias materializzerebbe la maschera "
                    "densa. Usa attenzione='manuale' (o 'auto')."
                )
    if backend == "sdpa":
        out = _attenzione_sdpa(query, key, value, scaling)
    else:
        out = _attenzione_manuale(query, key, value, scaling, _Stato.budget_score)
    return out.transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def _attenzione_installata(bb, modo: str, budget_score: int) -> Iterator[None]:
    """Sostituisce l'attenzione del backbone per la durata del blocco ``with`` (poi la rimette)."""
    if modo not in ATTENZIONI:
        raise ValueError(f"attenzione={modo!r}: valori ammessi {ATTENZIONI}")
    if modo == "nativa":
        yield
        return
    from transformers import AttentionInterface

    cfg = bb.text_model.config
    prima = cfg._attn_implementation
    salvato = (_Stato.backend, _Stato.auto, _Stato.budget_score)
    cuda = next(bb.model.parameters()).device.type == "cuda"
    _Stato.auto = modo == "auto"
    _Stato.backend = "manuale" if modo == "manuale" or (modo == "auto" and not cuda) else "sdpa"
    _Stato.budget_score = budget_score
    _Stato.kernel_ok = {}
    AttentionInterface.register(NOME_ATTENZIONE, _attenzione_blocchi)
    cfg._attn_implementation = NOME_ATTENZIONE
    try:
        yield
    finally:
        cfg._attn_implementation = prima
        _Stato.backend, _Stato.auto, _Stato.budget_score = salvato


# --------------------------------------------------------------------------- cache e flusso


def _nuova_cache(bb):
    """``DynamicCache`` coi soli L layer del backbone troncato (la config intera ne ha 24)."""
    from transformers import DynamicCache

    n_layer = len(bb.layers)
    cfg = copy.deepcopy(bb.text_model.config)
    cfg.layer_types = list(cfg.layer_types[:n_layer])
    cfg.num_hidden_layers = n_layer
    cache = DynamicCache(config=cfg)
    if len(cache.layers) != n_layer:
        raise RuntimeError(f"cache con {len(cache.layers)} layer, il backbone ne ha {n_layer}")
    return cache


def _blocchi_del_flusso(
    bb, ids, piano: list[tuple[int, int]], modo: str, device
) -> Iterator[tuple[int, int, object]]:
    """Genera ``(a, b, h)`` per blocco: ``h`` [b-a, H] uscita del layer L (sul device)."""
    import torch

    if getattr(bb, "norm_finale", None) is None:
        raise RuntimeError("il backbone non ha la norma finale: manca la cattura del layer L")
    cache = _nuova_cache(bb)
    maschere = None if modo == "nativa" else {"full_attention": None, "linear_attention": None}
    for a, b in piano:
        x = ids[a:b].to(device).unsqueeze(0)
        pos = torch.arange(a, b, device=device).unsqueeze(0)  # posizioni assolute nel flusso
        bb._catturato.pop("h", None)
        with torch.no_grad():
            bb.text_model(
                input_ids=x,
                position_ids=pos,
                attention_mask=maschere,
                cache=cache,
                use_cache=True,
            )
        h = bb._catturato.pop("h", None)
        if h is None:
            raise RuntimeError("il forward non ha prodotto l'uscita del layer L")
        yield a, b, h[0]


# --------------------------------------------------------------------------- API


def codifica_a_blocchi_con_stats(
    bb,
    ids,
    *,
    blocco: int = BLOCCO_DEFAULT,
    oltre_limite: str = "errore",
    finestra_max: int = FINESTRA_MAX_DEFAULT,
    sovrapposizione: int = SOVRAPPOSIZIONE_DEFAULT,
    limite: int | None = None,
    attenzione: str = "auto",
    budget_score: int = BUDGET_SCORE_BYTES,
    device=None,
    unisci_coda: bool = True,
    progresso: Callable[[int, int], None] | None = None,
):
    """``(h, stats)``: ``h`` [N, 1024] sulla CPU (dtype del modello, bf16 sul backbone reale).

    ``ids``: int [N] (numpy o torch). ``limite``: posizioni massime del modello (default
    ``max_position_embeddings`` della config). ``progresso(fatti, totale)``: a ogni blocco.
    """
    import torch

    ids = torch.as_tensor(ids).to(torch.long).reshape(-1)
    n = int(ids.shape[0])
    if limite is None:
        limite = int(bb.text_model.config.max_position_embeddings)
    if device is None:
        device = next(bb.model.parameters()).device
    device = torch.device(device)
    if blocco % CHUNK_GDN and n > blocco:
        warnings.warn(
            f"blocco={blocco} non e' multiplo di {CHUNK_GDN}: il padding interno del kernel "
            "DeltaNet cambia la griglia dei chunk (corretto, ma meno vicino al forward unico)",
            stacklevel=2,
        )
    flussi = piano_flussi(
        n,
        limite=limite,
        oltre_limite=oltre_limite,
        finestra_max=finestra_max,
        sovrapposizione=sovrapposizione,
    )
    piani = [
        piano_blocchi(fine - inizio, blocco, unisci_coda=unisci_coda) for inizio, fine, _ in flussi
    ]
    totale = sum(len(p) for p in piani)
    stats = StatsPrefill(
        n_token=n, n_flussi=len(flussi), n_blocchi=totale, blocco=blocco, attenzione=attenzione
    )
    cuda = device.type == "cuda"
    out = None
    fatti = 0
    t_tot = time.perf_counter()
    with _attenzione_installata(bb, attenzione, budget_score):
        for (inizio, fine, tieni), piano in zip(flussi, piani, strict=True):
            t0 = time.perf_counter()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            for a, b, h in _blocchi_del_flusso(bb, ids[inizio:fine], piano, attenzione, device):
                if out is None:
                    out = torch.empty((n, h.shape[-1]), dtype=h.dtype)
                # tieni solo i token con indice globale >= tieni (la zona di sovrapposizione
                # resta quella del flusso precedente)
                da = max(inizio + a, tieni)
                if inizio + b > da:
                    out[da : inizio + b].copy_(h[da - (inizio + a) :].cpu())
                if cuda:
                    torch.cuda.synchronize(device)
                    picco = torch.cuda.max_memory_allocated(device) / 2**20
                    stats.picco_blocchi_MiB.append(round(picco, 1))
                    torch.cuda.reset_peak_memory_stats(device)
                    stats.picco_MiB = max(stats.picco_MiB or 0.0, picco)
                stats.secondi_blocchi.append(round(time.perf_counter() - t0, 3))
                stats.token_blocchi.append(a)
                t0 = time.perf_counter()
                fatti += 1
                del h
                if progresso is not None:
                    progresso(fatti, totale)
    stats.secondi = round(time.perf_counter() - t_tot, 3)
    if out is None:
        out = torch.empty((0, 0))
    return out, stats


def codifica_a_blocchi(bb, ids, **kwargs):
    """Come :func:`codifica_a_blocchi_con_stats` ma restituisce solo ``h`` [N, 1024] (CPU)."""
    return codifica_a_blocchi_con_stats(bb, ids, **kwargs)[0]
