"""Valutazione rapida dell'indexer sul dev sintetico (M3-S10-T4).

Corpus = i 51 documenti dev di ``dev-p2r1`` con gli hidden state a L = 12 gia' su disco
(``scripts/hidden_dev.py``, formato in ``ar.train.hidden``). Per ogni checkpoint:

1. le key si ricalcolano dalla head (``head.keys``) su tutti i token, a blocchi, e restano in
   VRAM (fp16);
2. per ogni domanda, gli hidden state della sola domanda (``"Query: {q}"``, codificata UNA
   volta dal backbone e messa in cache: non dipendono dalla head) danno ``q, w`` con
   ``head.queries``; i token del template non entrano nel punteggio; il punteggio di tutti i
   token del corpus e' ``head.score(q, w, k)`` a blocchi;
3. smoothing a box (15) PER DOCUMENTO, mai attraverso i confini; i token esclusi (righe
   ``[[pagina N]]`` e righe vuote) non contano nella media ne' possono essere picchi;
4. picchi con soppressione dei non-massimi (greedy, raggio ``finestra - 1``), una finestra di
   96 token per picco (spinta dentro il documento), in ordine di punteggio;
5. budget (default 2048): si scorrono le finestre, i token gia' restituiti non si contano due
   volte, l'ultima unita' si tronca (docs/04); circa 21 finestre;
6. copertura = frazione dei caratteri dello span oro (``answer_char_spans[0]``; l'intestazione
   delle tabelle, ``[1]``, e' solo un campo a parte) coperti dai token restituiti; recall
   binaria = copertura >= 50%.

Confronti: BM25 sui blocchi di layout (tagliati a ~96 token, stessa tokenizzazione ``bm25s`` di
``ar.eval.difficolta``, stesso budget e stessa metrica) e head a pesi casuali (seed fisso,
pavimento). Bootstrap appaiato (``ar.eval.bootstrap``) con margine 0,03 (+-3 punti, provvisorio).

La head si usa solo tramite ``keys(h)``, ``queries(h)`` e ``score(q, w, k)`` (docs/01).
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import time
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from ar.train import data as D
from ar.train import hidden as H

BUDGET = 2048
SMOOTHING = 15
FINESTRA = 96
BUDGET_EXTRA = (1024, 4096)
SOGLIA_COPERTURA = 0.5
MARGINE = 0.03  # +-3 punti (configs/eval.yaml bootstrap.margin_points = 3.0), provvisorio
SEME_CASUALE = 0


def _nome_budget(b: int) -> str:
    return f"{b // 1024}K" if b % 1024 == 0 else str(b)


# ---------------------------------------------------------------------------
# corpus dev (metadati; gli hidden restano su disco)
# ---------------------------------------------------------------------------


@dataclass
class CorpusDev:
    hidden_dir: Path
    doc_ids: list[str]
    limiti: np.ndarray  # int64 [n_docs + 1]: confini globali dei documenti
    offsets: list[np.ndarray]  # per documento, int32 [N, 2] (caratteri)
    esclusi: np.ndarray  # bool [N_tot]
    testi: dict[str, str]

    @property
    def n_token(self) -> int:
        return int(self.limiti[-1])

    def indice_doc(self, token_globale: int) -> int:
        return int(bisect_right(self.limiti.tolist(), token_globale) - 1)

    @classmethod
    def carica(
        cls,
        hidden_dir: str | Path,
        doc_ids: list[str],
        estrazioni: str | Path | None = None,
        *,
        verifica_manifest: bool = True,
    ) -> CorpusDev:
        hidden_dir = Path(hidden_dir)
        manifest = H.leggi_manifest(hidden_dir).get("documenti", {})
        offsets, esclusi, testi, n = [], [], {}, [0]
        for d in doc_ids:
            testo = D.leggi_testo(d, estrazioni)
            off = H.leggi_offsets(hidden_dir, d)
            voce = manifest.get(d)
            if verifica_manifest and voce:
                if voce["sha256_testo"] != D.sha256_testo(testo):
                    raise ValueError(f"{d}: text.txt e' cambiato dopo il calcolo degli hidden")
                if voce["n_token"] != len(off):
                    raise ValueError(f"{d}: n_token del manifest != offsets")
            h = H.leggi_hidden(hidden_dir, d)
            if h.shape[0] != len(off):
                raise ValueError(f"{d}: hidden {h.shape[0]} token, offsets {len(off)}")
            offsets.append(off)
            esclusi.append(D.maschera_token_esclusi(testo, off))
            testi[d] = testo
            n.append(n[-1] + len(off))
        return cls(
            hidden_dir,
            list(doc_ids),
            np.asarray(n, dtype=np.int64),
            offsets,
            np.concatenate(esclusi) if esclusi else np.zeros(0, bool),
            testi,
        )


# ---------------------------------------------------------------------------
# domande: hidden state della sola domanda (una volta, in cache)
# ---------------------------------------------------------------------------


def _leggi_cache_domande(cache, template: str, max_token: int) -> dict[str, tuple]:
    import torch

    if cache is None or not Path(cache).is_file():
        return {}
    dati = torch.load(cache, weights_only=False)
    if dati.get("chiave") != {"template": template, "max_token": max_token}:
        return {}
    return dati["voci"]


def domande_in_cache(
    cache, domande: list[dict], template: str = D.TEMPLATE_DOMANDA, max_token: int = 64
) -> dict[str, tuple] | None:
    """Gli hidden delle domande dalla cache, o ``None`` se non ci sono tutte."""
    voci = _leggi_cache_domande(cache, template, max_token)
    if all(q["qid"] in voci for q in domande):
        return {q["qid"]: voci[q["qid"]] for q in domande}
    return None


def codifica_domande_dev(
    backbone,
    tokenizer,
    domande: list[dict],
    *,
    template: str = D.TEMPLATE_DOMANDA,
    max_token: int = D.MAX_TOKEN_DOMANDA,
    cache: str | Path | None = None,
    device: str = "cuda",
) -> dict[str, tuple]:
    """``{qid: (hidden bf16 [n, H] CPU, inizio)}`` con cache su ``cache`` (un file torch).

    Le domande si codificano da sole (nessun documento), col template: il backbone non
    dipende dalla head, quindi basta una volta per tutti i checkpoint.
    """
    import torch

    voci = _leggi_cache_domande(cache, template, max_token)
    mancano = [q for q in domande if q["qid"] not in voci]
    for q in mancano:
        ids, inizio = D.codifica_domanda(tokenizer, q["question"], template, max_token)
        x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(device)
        h = backbone.encode(x)[0].cpu()
        voci[q["qid"]] = (h, inizio)
    if cache is not None and mancano:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"chiave": {"template": template, "max_token": max_token}, "voci": voci}, cache)
    return {q["qid"]: voci[q["qid"]] for q in domande}


# ---------------------------------------------------------------------------
# key, punteggi, smoothing, picchi, budget (funzioni pure, testate)
# ---------------------------------------------------------------------------


def _param_dtype(head):
    import torch

    try:
        return next(iter(head.parameters())).dtype
    except (AttributeError, StopIteration):
        return torch.float32


def calcola_keys(head, corpus: CorpusDev, device, *, blocco: int = 16384):
    """Key di tutti i token del corpus ``[N_tot, d_I]`` fp16 sul device (hidden letti da disco)."""
    import torch

    dt = _param_dtype(head)
    pezzi = []
    with torch.no_grad():
        for d in corpus.doc_ids:
            h = H.leggi_hidden(corpus.hidden_dir, d)
            for i in range(0, h.shape[0], blocco):
                x = H.a_torch_bf16(h[i : i + blocco], device).to(dt)
                pezzi.append(head.keys(x).to(torch.float16))
    return torch.cat(pezzi) if pezzi else torch.zeros(0, 0, dtype=torch.float16, device=device)


def punteggi_token(head, q, w, keys, *, blocco: int = 131072):
    """``head.score(q, w, k)`` su tutti i token, a blocchi: ``[N_tot]`` fp32."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, keys.shape[0], blocco):
            out.append(head.score(q, w, keys[i : i + blocco].float()).float())
    return torch.cat(out)


def indici_smoothing(limiti: np.ndarray, larghezza: int, device):
    """``(lo, hi)`` inclusivi per token: finestra di ``larghezza`` ritagliata al documento."""
    import torch

    n = int(limiti[-1])
    idx = np.arange(n, dtype=np.int64)
    doc = np.searchsorted(limiti[1:], idx, side="right")
    s, e = limiti[doc], limiti[doc + 1]
    r = larghezza // 2
    lo = np.maximum(idx - r, s)
    hi = np.minimum(idx + (larghezza - 1 - r), e - 1)
    return torch.from_numpy(lo).to(device), torch.from_numpy(hi).to(device)


def smussa(punteggi, validi, lo, hi):
    """Media mobile per documento sui soli token validi; esclusi -> ``-inf`` (mai picchi).

    ``validi`` bool [N]; ``lo``/``hi`` da :func:`indici_smoothing` (bordi tronchi, mai
    attraverso i documenti). Un token valido senza vicini validi tiene il proprio valore.
    """
    import torch

    x = torch.where(validi, punteggi, torch.zeros_like(punteggi)).double()
    z = torch.zeros(1, dtype=torch.float64, device=x.device)
    C = torch.cat([z, torch.cumsum(x, 0)])
    V = torch.cat([z, torch.cumsum(validi.double(), 0)])
    num = C[hi + 1] - C[lo]
    den = (V[hi + 1] - V[lo]).clamp(min=1.0)
    sm = (num / den).float()
    return torch.where(validi, sm, torch.full_like(sm, -math.inf))


def scegli_finestre(sm, limiti: np.ndarray, finestra: int, n_max: int):
    """Picchi con soppressione dei non-massimi: ``[(doc, a, b, valore)]`` per punteggio decrescente.

    Dopo ogni picco ``p`` si sopprimono i token con ``|t - p| < finestra`` dentro lo stesso
    documento. La finestra e' centrata su ``p`` e spinta dentro il documento
    (un documento piu' corto di ``finestra``: tutto il documento). ``sm`` e' modificato in copia.
    """
    import torch

    sm = sm.clone()
    lim = limiti.tolist()
    out = []
    for _ in range(n_max):
        p = int(torch.argmax(sm))
        v = float(sm[p])
        if v == -math.inf:
            break
        d = bisect_right(lim, p) - 1
        s, e = lim[d], lim[d + 1]
        a = min(max(p - finestra // 2, s), max(s, e - finestra))
        out.append((d, a, min(a + finestra, e), v))
        sm[max(p - finestra + 1, s) : min(p + finestra, e)] = -math.inf
    return out


def _sottrai(a: int, b: int, presi: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Parti di ``[a, b)`` non coperte dagli intervalli gia' restituiti."""
    parti = [(a, b)]
    for x, y in presi:
        nuove = []
        for p, q in parti:
            if y <= p or x >= q:
                nuove.append((p, q))
                continue
            if p < x:
                nuove.append((p, x))
            if y < q:
                nuove.append((y, q))
        parti = nuove
    return parti


def applica_budget(finestre, budget: int) -> list[tuple[int, int, int]]:
    """Intervalli ``(doc, a, b)`` restituiti entro ``budget`` token (regole di docs/04).

    I token gia' restituiti non si contano due volte; l'ultima unita' si tronca a ``budget``
    (una finestra intera e senza sovrapposizioni si accorcia attorno al suo centro).
    """
    usati = 0
    per_doc: dict[int, list[tuple[int, int]]] = {}
    out: list[tuple[int, int, int]] = []
    for d, a, b, *_ in finestre:
        presi = per_doc.setdefault(d, [])
        nuovi = _sottrai(a, b, presi)
        for x, y in nuovi:
            resto = budget - usati
            if resto <= 0:
                return out
            if y - x > resto:
                if len(nuovi) == 1 and (x, y) == (a, b):
                    x = min(max(a, (a + b) // 2 - resto // 2), b - resto)
                y = x + resto
            presi.append((x, y))
            out.append((d, x, y))
            usati += y - x
        if usati >= budget:
            break
    return out


def copertura_oro(
    intervalli: list[tuple[int, int, int]],
    corpus: CorpusDev,
    doc_oro: int,
    spans_car: list[tuple[int, int]],
) -> float:
    """Frazione dei caratteri degli span ``spans_car`` coperti dai token restituiti (stesso doc)."""
    s = int(corpus.limiti[doc_oro])
    off = corpus.offsets[doc_oro]
    car = _unisci_intervalli(
        (int(off[a - s, 0]), int(off[b - s - 1, 1])) for d, a, b in intervalli if d == doc_oro
    )
    spans_car = _unisci_intervalli(spans_car)
    tot = sum(max(0, y - x) for x, y in spans_car)
    if tot == 0:
        return 0.0
    coperti = 0
    for x, y in spans_car:
        for p, q in car:
            coperti += max(0, min(y, q) - max(x, p))
    return coperti / tot


def _unisci_intervalli(intervalli):
    uniti = []
    for a, b in sorted(intervalli):
        if b <= a:
            continue
        if uniti and a <= uniti[-1][1]:
            uniti[-1] = (uniti[-1][0], max(b, uniti[-1][1]))
        else:
            uniti.append((a, b))
    return uniti


def coperture_span_token(intervalli, corpus, doc_oro, spans_car):
    """Una copertura per span, sui token Qwen del documento (docs/04)."""
    base = int(corpus.limiti[doc_oro])
    restituiti = _unisci_intervalli((a - base, b - base) for d, a, b in intervalli if d == doc_oro)
    coperture = []
    for a, b in spans_car:
        span = D.span_in_token(corpus.offsets[doc_oro], a, b)
        if span is None:
            coperture.append(0.0)
            continue
        x, y = span
        coperti = sum(max(0, min(y, q) - max(x, p)) for p, q in restituiti)
        coperture.append(coperti / (y - x))
    return coperture


def _riga_metriche(finestre, corpus: CorpusDev, q: dict, budgets: list[int], budget: int) -> dict:
    doc_oro = corpus.doc_ids.index(q["doc_id"])
    spans = [tuple(s) for s in q["answer_char_spans"]]
    dato = [spans[0]]
    r: dict = {}
    for b in budgets:
        iv = applica_budget(finestre, b)
        cov = copertura_oro(iv, corpus, doc_oro, dato)
        nome = _nome_budget(b)
        r[f"copertura@{nome}"] = cov
        r[f"recall@{nome}"] = float(cov >= SOGLIA_COPERTURA)
        per_span = coperture_span_token(iv, corpus, doc_oro, spans)
        r[f"recall_token_primo@{nome}"] = float(per_span[0] >= SOGLIA_COPERTURA)
        r[f"recall_token_ogni_span@{nome}"] = float(min(per_span) >= SOGLIA_COPERTURA)
        if b == budget:
            r["copertura"] = cov
            r["recall"] = r[f"recall@{nome}"]
            r["copertura_con_header"] = copertura_oro(iv, corpus, doc_oro, spans)
            r["n_token_restituiti"] = int(sum(y - x for _, x, y in iv))
    rango = None
    for i, (d, a, b, *_) in enumerate(finestre, 1):
        if copertura_oro([(d, a, b)], corpus, doc_oro, dato) > 0:
            rango = i
            break
    r["rango_oro"] = rango
    r["n_finestre"] = len(finestre)
    return r


def _base(q: dict, sistema: str) -> dict:
    return {
        "qid": q["qid"],
        "sistema": sistema,
        "doc_id": q["doc_id"],
        "type": q["type"],
        "lingua": q.get("lingua"),
    }


# ---------------------------------------------------------------------------
# head: valutazione
# ---------------------------------------------------------------------------


def valuta(
    head,
    hidden_dir: str | Path,
    domande_dev: list[dict],
    *,
    hidden_domande: dict | None = None,
    backbone=None,
    tokenizer=None,
    budget: int = BUDGET,
    smoothing: int = SMOOTHING,
    finestra: int = FINESTRA,
    budget_extra: tuple[int, ...] = BUDGET_EXTRA,
    sistema: str = "head",
    device: str | None = None,
    blocco_token: int = 131072,
    corpus: CorpusDev | None = None,
    estrazioni: str | Path | None = None,
    template: str = D.TEMPLATE_DOMANDA,
    max_token_domanda: int = D.MAX_TOKEN_DOMANDA,
) -> list[dict]:
    """Una riga di metriche per domanda (``per_question.jsonl``) per ``head`` sul corpus dev.

    ``hidden_domande`` = ``{qid: (hidden [n, H], inizio)}`` (da :func:`codifica_domande_dev`);
    se manca, si codificano con ``backbone``/``tokenizer`` (cache in ``hidden_dir/domande.pt``).
    I token del template (``< inizio``) non entrano nel punteggio.
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    doc_ids = sorted({q["doc_id"] for q in domande_dev})
    if corpus is None:
        corpus = CorpusDev.carica(hidden_dir, doc_ids, estrazioni)
    mancanti = set(doc_ids) - set(corpus.doc_ids)
    if mancanti:
        raise KeyError(f"documenti non nel corpus: {sorted(mancanti)[:3]}")
    if hidden_domande is None:
        if backbone is None or tokenizer is None:
            raise ValueError("servono hidden_domande oppure backbone e tokenizer")
        hidden_domande = codifica_domande_dev(
            backbone,
            tokenizer,
            domande_dev,
            template=template,
            max_token=max_token_domanda,
            cache=Path(hidden_dir) / "domande.pt",
            device=device,
        )
    if hasattr(head, "eval"):
        head.eval()
    dt = _param_dtype(head)
    t0 = time.perf_counter()
    keys = calcola_keys(head, corpus, device)
    t_keys = time.perf_counter() - t0
    validi = torch.from_numpy(~corpus.esclusi).to(device)
    lo, hi = indici_smoothing(corpus.limiti, smoothing, device)
    budgets = sorted({budget, *budget_extra})
    n_max = math.ceil(max(budgets) / finestra) + 2

    righe = []
    with torch.no_grad():
        for q in domande_dev:
            t1 = time.perf_counter()
            hq, inizio = hidden_domande[q["qid"]]
            qq, ww = head.queries(hq.to(device).to(dt))
            qq, ww = qq[inizio:].float(), ww[inizio:].float()
            sc = punteggi_token(head, qq, ww, keys, blocco=blocco_token)
            sm = smussa(sc, validi, lo, hi)
            fin = scegli_finestre(sm, corpus.limiti, finestra, n_max)
            r = _base(q, sistema)
            r.update(_riga_metriche(fin, corpus, q, budgets, budget))
            r["latenza_ms"] = round((time.perf_counter() - t1) * 1000, 1)
            r["n_vettori_query"] = int(qq.shape[0])
            righe.append(r)
    if righe:
        righe[0]["secondi_key_corpus"] = round(t_keys, 2)
    return righe


def testa_casuale(head, seed: int = SEME_CASUALE):
    """Copia di ``head`` con le proiezioni (parametri con >= 2 dimensioni) riestratte a caso.

    Pavimento della valutazione. Re-inizializzazione come ``nn.Linear`` (Kaiming uniforme) con
    seed fisso; pesi di norma e bias non si toccano.
    """
    import torch

    h = copy.deepcopy(head)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for p in h.parameters():
            if p.ndim >= 2:
                torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
    if hasattr(h, "eval"):
        h.eval()
    return h


# ---------------------------------------------------------------------------
# BM25 sui blocchi
# ---------------------------------------------------------------------------


def pezzi_dei_blocchi(
    corpus: CorpusDev, estrazioni: str | Path | None = None, token_pezzo: int = FINESTRA
) -> list[tuple[int, int, int]]:
    """``[(doc, a, b)]`` token globali: blocchi di layout con testo tagliati a ~``token_pezzo``.

    Un blocco piu' lungo si divide in ``ceil(n / token_pezzo)`` parti di lunghezza simile; uno
    piu' corto resta intero (nel budget costa i suoi token). Si saltano i blocchi senza testo
    (``char_start == -1``: figure e contenitori di tabella).
    """
    import pyarrow.parquet as pq

    out: list[tuple[int, int, int]] = []
    for di, d in enumerate(corpus.doc_ids):
        tab = pq.read_table(
            D.percorso_estrazioni(estrazioni) / d / "blocks.parquet",
            columns=["char_start", "char_end"],
        ).to_pydict()
        off = corpus.offsets[di]
        base = int(corpus.limiti[di])
        for cs, ce in sorted(zip(tab["char_start"], tab["char_end"], strict=True)):
            if cs < 0 or ce <= cs:
                continue
            sp = D.span_in_token(off, cs, ce)
            if sp is None:
                continue
            i, j = sp
            k = max(1, math.ceil((j - i) / token_pezzo))
            for m in range(k):
                a = i + round(m * (j - i) / k)
                b = i + round((m + 1) * (j - i) / k)
                if b > a:
                    out.append((di, base + a, base + b))
    return out


class IndiceBM25:
    """BM25 sui pezzi di blocco, un indice per lingua (stemmer e stopwords come ``difficolta``)."""

    def __init__(self, corpus: CorpusDev, pezzi: list[tuple[int, int, int]], lingue=("it", "en")):
        from ar.eval import difficolta as Dif

        self.corpus = corpus
        self.pezzi = pezzi
        per_doc: dict[str, tuple[str, list[tuple[int, int]]]] = {
            d: (corpus.testi[d], []) for d in corpus.doc_ids
        }
        ordine = []
        for di, a, b in pezzi:
            s = int(corpus.limiti[di])
            off = corpus.offsets[di]
            per_doc[corpus.doc_ids[di]][1].append((int(off[a - s, 0]), int(off[b - s - 1, 1])))
            ordine.append((di, a, b))
        # IndiceFinestre mette le finestre documento per documento nell'ordine del dict:
        # l'ordine dei pezzi deve coincidere (i pezzi sono gia' per documento crescente)
        self.ordine = sorted(range(len(pezzi)), key=lambda i: (pezzi[i][0], i))
        self.indici = {lg: Dif.IndiceFinestre.costruisci(per_doc, lg) for lg in lingue}

    def finestre(self, domanda: str, lingua: str, n_max: int):
        """``[(doc, a, b, punteggio)]`` dei pezzi con punteggio > 0, ordinati, al piu' ``n_max``."""
        sc = self.indici[lingua].punteggi(domanda)
        pos = np.flatnonzero(sc > 0)
        if len(pos) > n_max:
            pos = pos[np.argpartition(-sc[pos], n_max)[:n_max]]
        pos = pos[np.argsort(-sc[pos], kind="stable")]
        out = []
        for i in pos:
            di, a, b = self.pezzi[self.ordine[i]]
            out.append((di, a, b, float(sc[i])))
        return out


def valuta_bm25(
    corpus: CorpusDev,
    domande_dev: list[dict],
    *,
    estrazioni: str | Path | None = None,
    budget: int = BUDGET,
    budget_extra: tuple[int, ...] = BUDGET_EXTRA,
    token_pezzo: int = FINESTRA,
    sistema: str = "bm25_blocchi",
    indice: IndiceBM25 | None = None,
) -> list[dict]:
    """BM25 sui blocchi (pezzi di ~96 token), stesso budget e stessa metrica della head."""
    if indice is None:
        indice = IndiceBM25(corpus, pezzi_dei_blocchi(corpus, estrazioni, token_pezzo))
    budgets = sorted({budget, *budget_extra})
    n_max = max(budgets) + 5  # i pezzi hanno >= 1 token: basta un tetto largo
    righe = []
    for q in domande_dev:
        t1 = time.perf_counter()
        fin = indice.finestre(q["question"], q["lingua"], n_max)
        r = _base(q, sistema)
        r.update(_riga_metriche(fin, corpus, q, budgets, budget))
        r["latenza_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        righe.append(r)
    return righe


# ---------------------------------------------------------------------------
# riepilogo, confronti, record del run
# ---------------------------------------------------------------------------


def _media(righe: list[dict], chiave: str) -> float | None:
    v = [r[chiave] for r in righe if r.get(chiave) is not None]
    return float(np.mean(v)) if v else None


def riepilogo_sistema(righe: list[dict], budget: int = BUDGET, n_boot: int = 2000) -> dict:
    """Medie per tipo e lingua; intervallo bootstrap sui documenti (cluster) del recall."""
    from ar.eval.difficolta import bootstrap_per_gruppo

    chiavi = ["recall", "copertura", "copertura_con_header"] + [
        c for c in (righe[0] if righe else {}) if c.startswith(
            ("recall@", "copertura@", "recall_token_primo@", "recall_token_ogni_span@")
        )
    ]

    def blocco(sel: list[dict]) -> dict:
        out = {"n": len(sel)}
        for c in chiavi:
            out[c] = _media(sel, c)
        return out

    out = {"budget": budget, **blocco(righe)}
    if righe:
        lo, hi = bootstrap_per_gruppo(
            [r["recall"] for r in righe], [r["doc_id"] for r in righe], n=n_boot
        )
        out["recall_ic95_documenti"] = [lo, hi]
    out["per_tipo"] = {
        t: blocco([r for r in righe if r["type"] == t]) for t in sorted({r["type"] for r in righe})
    }
    out["per_lingua"] = {
        lg: blocco([r for r in righe if r["lingua"] == lg])
        for lg in sorted({str(r["lingua"]) for r in righe})
    }
    lat = [r["latenza_ms"] for r in righe if "latenza_ms" in r]
    if lat:
        out["latenza_ms_p50"] = float(np.percentile(lat, 50))
        out["latenza_ms_p95"] = float(np.percentile(lat, 95))
    return out


def confronta(
    righe_a: list[dict],
    righe_b: list[dict],
    *,
    margine: float = MARGINE,
    n: int = 10_000,
    seed: int = 0,
    chiavi: tuple[str, ...] = ("recall", "copertura"),
) -> dict:
    """Bootstrap appaiato ``a - b`` sulle stesse domande (docs/04); ``decide`` col ``margine``."""
    from ar.eval.bootstrap import decide, paired_bootstrap

    pa = {r["qid"]: r for r in righe_a}
    pb = {r["qid"]: r for r in righe_b}
    qids = sorted(set(pa) & set(pb))
    if set(pa) != set(pb):
        raise ValueError("i due sistemi non hanno le stesse domande")
    out = {"n": len(qids), "margine": margine}
    for c in chiavi:
        res = paired_bootstrap(
            np.array([pa[q][c] for q in qids]), np.array([pb[q][c] for q in qids]), n, seed
        )
        out[c] = {
            "differenza": res.mean,
            "ic95": [res.lo, res.hi],
            "verdetto": decide(res, margine),
        }
    return out


def _git_commit() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
            ).stdout.strip()
            or "no-git"
        )
    except OSError:
        return "no-git"


def scrivi_run(
    nome: str,
    righe_per_sistema: dict[str, list[dict]],
    riepilogo: dict,
    config: dict,
    *,
    runs_dir: str | Path | None = None,
    giorno: str | None = None,
    meta: dict | None = None,
) -> Path:
    """``runs/<YYYY-MM-DD>-<nome>/``: config.yaml, meta.json, per_question.jsonl, summary.json."""
    import yaml

    if runs_dir is None:
        from ar.paths import cartella_runs

        runs_dir = cartella_runs()
    cartella = Path(runs_dir) / f"{giorno or date.today().isoformat()}-{nome}"
    cartella.mkdir(parents=True, exist_ok=True)
    (cartella / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), "utf-8"
    )
    info = {"nome": nome, "commit": _git_commit(), **(meta or {})}
    (cartella / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
    with (cartella / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for righe in righe_per_sistema.values():
            for r in righe:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (cartella / "summary.json").write_text(
        json.dumps(riepilogo, ensure_ascii=False, indent=1), "utf-8"
    )
    return cartella


def valuta_checkpoint(
    head,
    hidden_dir: str | Path,
    domande_dev: list[dict],
    nome: str,
    *,
    hidden_domande: dict | None = None,
    backbone=None,
    tokenizer=None,
    estrazioni: str | Path | None = None,
    con_bm25: bool = True,
    con_casuale: bool = True,
    head_casuale=None,
    seed_casuale: int = SEME_CASUALE,
    budget: int = BUDGET,
    smoothing: int = SMOOTHING,
    finestra: int = FINESTRA,
    margine: float = MARGINE,
    runs_dir: str | Path | None = None,
    device: str | None = None,
    righe_riuso: dict[str, list[dict]] | None = None,
    scrivi: bool = True,
    giorno: str | None = None,
) -> dict:
    """Head (+ BM25 + head casuale) -> ``per_question.jsonl`` e ``summary.json`` del run.

    ``righe_riuso``: righe gia' calcolate dei sistemi che non cambiano tra checkpoint
    (``bm25_blocchi``, ``casuale``): si passano per non rifare BM25 a ogni checkpoint.
    Restituisce ``{"righe": {...}, "riepilogo": {...}, "cartella": Path | None}``.
    """
    t0 = time.perf_counter()
    doc_ids = sorted({q["doc_id"] for q in domande_dev})
    corpus = CorpusDev.carica(hidden_dir, doc_ids, estrazioni)
    comuni = dict(
        hidden_domande=hidden_domande,
        backbone=backbone,
        tokenizer=tokenizer,
        budget=budget,
        smoothing=smoothing,
        finestra=finestra,
        device=device,
        corpus=corpus,
        estrazioni=estrazioni,
    )
    righe: dict[str, list[dict]] = {
        "head": valuta(head, hidden_dir, domande_dev, sistema="head", **comuni)
    }
    riuso = righe_riuso or {}
    if con_casuale:
        righe["casuale"] = riuso.get("casuale") or valuta(
            head_casuale if head_casuale is not None else testa_casuale(head, seed_casuale),
            hidden_dir,
            domande_dev,
            sistema="casuale",
            **comuni,
        )
    if con_bm25:
        righe["bm25_blocchi"] = riuso.get("bm25_blocchi") or valuta_bm25(
            corpus, domande_dev, estrazioni=estrazioni, budget=budget
        )
    riepilogo = {
        "budget": budget,
        "smoothing": smoothing,
        "finestra": finestra,
        "n_domande": len(domande_dev),
        "n_documenti": len(doc_ids),
        "n_token_corpus": corpus.n_token,
        "sistemi": {k: riepilogo_sistema(v, budget) for k, v in righe.items()},
        "confronti": {
            f"head_vs_{k}": confronta(righe["head"], v, margine=margine)
            for k, v in righe.items()
            if k != "head"
        },
        "margine": margine,
        "secondi": round(time.perf_counter() - t0, 1),
    }
    cartella = None
    if scrivi:
        cartella = scrivi_run(
            nome,
            righe,
            riepilogo,
            {
                "eval_rapida": {
                    "budget": budget,
                    "smoothing": smoothing,
                    "finestra": finestra,
                    "soglia_copertura": SOGLIA_COPERTURA,
                    "margine": margine,
                    "hidden_dir": str(hidden_dir),
                }
            },
            runs_dir=runs_dir,
            giorno=giorno,
            meta={"seed_casuale": seed_casuale, "device": str(device)},
        )
    return {"righe": righe, "riepilogo": riepilogo, "cartella": cartella}


# ---------------------------------------------------------------------------
# riga di comando: ``python -m ar.train.eval_rapida --nome ... [--checkpoint ...]``
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Valuta un checkpoint (o la head appena inizializzata) sul dev sintetico.

    Senza ``--checkpoint`` usa la head con pesi iniziali (seed ``--seed``). Il checkpoint e'
    un file ``torch`` con lo ``state_dict`` della head, nudo o sotto la chiave ``head``
    (formato di ``ar.train.loop``: DA VERIFICARE quando il loop sara' scritto).
    """
    import argparse

    import torch

    import ar
    from ar.paths import RADICE

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--nome", required=True, help="runs/<data>-<nome>/")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--hidden-dir", default=str(RADICE / "data" / "hidden" / "qwen3.5-0.8b-L12"))
    p.add_argument(
        "--domande",
        default=str(RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"),
    )
    p.add_argument("--budget", type=int, default=BUDGET)
    p.add_argument("--seed", type=int, default=SEME_CASUALE)
    p.add_argument("--senza-bm25", action="store_true")
    p.add_argument("--senza-casuale", action="store_true")
    p.add_argument("--copia", default=None, help="copia troncata del backbone (domande)")
    a = p.parse_args(argv)

    from transformers import AutoTokenizer

    from ar.gpu_guard import rifiuta_se_strata
    from ar.indexer.head import IndexerHead
    from ar.model.backbone import Backbone

    rifiuta_se_strata("eval_rapida")
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    domande = D.leggi_jsonl(a.domande)
    tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
    cache_domande = Path(a.hidden_dir) / "domande.pt"
    hq = domande_in_cache(cache_domande, domande)
    if hq is None:
        copia = a.copia or str(
            RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
        )
        bb = Backbone.da_copia(copia, device="cuda", attn_impl="sdpa")
        hq = codifica_domande_dev(bb, tok, domande, cache=cache_domande)
        del bb
        torch.cuda.empty_cache()
    torch.manual_seed(a.seed)
    head = IndexerHead.from_config(cfg).to("cuda")
    if a.checkpoint:
        st = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
        head.load_state_dict(st.get("head", st) if isinstance(st, dict) else st)
    out = valuta_checkpoint(
        head,
        a.hidden_dir,
        domande,
        a.nome,
        hidden_domande=hq,
        backbone=None,
        tokenizer=tok,
        con_bm25=not a.senza_bm25,
        con_casuale=not a.senza_casuale,
        seed_casuale=a.seed,
        budget=a.budget,
        device="cuda",
    )
    print(json.dumps(out["riepilogo"]["sistemi"], ensure_ascii=False, indent=1))
    print(json.dumps(out["riepilogo"]["confronti"], ensure_ascii=False, indent=1))
    print("record:", out["cartella"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
