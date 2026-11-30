"""Ciclo di training dell'indexer e checkpoint (M3-S10-T3/T4).

Contratto: docs/01-architettura-e-repository.md (``ar.train``), docs/fasi/M3-training-indexer.md
(S10-T3, S10-T4) e data/jobs/piano-addestramento-indexer.md.

Un PASSO = un batch di ``B`` contesti (``DatasetTrain.batches``), un aggiornamento
dell'ottimizzatore:

1. il backbone congelato (``torch.no_grad``, bf16) codifica ogni contesto UNA volta (hidden a L)
   e ogni domanda DA SOLA col template ``"Query: {q}"`` (stessa cosa per tutte le epoche: cache
   in RAM);
2. la head calcola le key del contesto (con grad) e ``q, w`` della domanda; entrano nel
   punteggio solo i token della domanda (``q[inizio:]``), non quelli del template;
3. per ogni coppia (domanda, contesto del batch) il punteggio ``head.score`` -> smoothing a box
   con la maschera dei token esclusi (``smooth_scores``) -> ``infonce_span``: positivo = span di
   risposta (``answer_char_spans[0]``; l'intestazione delle tabelle NON e' un positivo),
   negativi = picchi dello stesso contesto fuori dallo span + picco di ogni ALTRO contesto del
   batch;
4. loss = InfoNCE + ``lambda_kl`` * KL. Primo modello: ``lambda_kl = 0`` (nessuna etichetta del
   teacher; con ``lambda_kl > 0`` serve il callback ``etichette``, altrimenti ``ValueError``).

Scelte (provvisorie, da annotare nel piano)

* Precisione: head in fp32, nessun autocast (``IndexerHead._prep`` porta l'hidden bf16 a fp32;
  il punteggio e' una somma di ~480 termini relu e la loss lavora su differenze piccole). Il
  backbone resta bf16 senza grad.
* Memoria: ogni coppia (domanda, contesto) passa per ``torch.utils.checkpoint`` (solo
  ``head.score``): di una coppia si tiene [S] (il punteggio smussato) invece di [Tq*H_I, S]
  (30-65 MB); nel backward si ricalcola UNA coppia per volta. Esatto (nessuna approssimazione).
  Si spegne con ``checkpoint_gradiente=False``.
* Negativi cross-contesto: mai da un contesto dello stesso documento (un altro ritaglio dello
  stesso documento puo' contenere la risposta: falso negativo); ``DatasetTrain.batches`` lo
  evita se puo', ma il ripiego ripete.
* Scheduler: warmup lineare su ``warmup_frac`` dei passi totali, poi coseno fino a
  ``lr_min_frac * lr``. I passi totali si calcolano dall'epoca 0
  (``epoche * ceil(n_contesti / B)``) e si salvano nel checkpoint.
* Ripresa: il checkpoint ha head + ottimizzatore + (epoca, batch nell'epoca) + hash dei dati;
  l'ordine dei batch e' deterministico in (seed, epoca), quindi si salta ``batch_in_epoca``
  batch della stessa epoca.
* ``max_contesti``: si fermano le epoche dopo N contesti dell'ordine mescolato dell'epoca
  (sottoinsieme diverso per epoca: per un sottoinsieme FISSO limitare le domande a monte,
  ``make_dataset(limite_domande=...)``).
* ``hidden_train_dir`` (opzionale): gli hidden dei CONTESTI vengono dalla cache su disco
  (``HiddenContesti``: fetta del documento intero, calcolato a finestre da 32K con sovrapposizione
  come in produzione) invece di ``backbone.encode(ritaglio)``. Il backbone resta per le domande.
  Differenza: il contesto vede tutto il documento a sinistra, non solo il ritaglio.
* Valutazione: ``migliore.pt`` (metrica ``metrica_eval``: totale, blocco A, B o media) e regola
  di plateau opzionale (``stop_plateau``, ``decide_plateau``); il log ha recall@2K per blocco
  e per lingua.

"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ar.train import data as D
from ar.train import hidden as H
from ar.train import losses as L

FORMATO_CHECKPOINT = 1
METRICHE_EVAL = ("totale", "A", "B", "media")  # metrica di plateau e di migliore.pt

# ---------------------------------------------------------------------------------------------
# opzioni
# ---------------------------------------------------------------------------------------------


@dataclass
class OpzioniTrain:
    """Iperparametri del ciclo. ``None`` = valore di ``cfg.train`` (epoche, lr, wd, seed)."""

    epoche: int | None = None
    batch_contesti: int = 4  # provvisorio: da misurare sulla 3090 (M3-S10-T3)
    max_contesti: int | None = None
    max_passi: int | None = None  # si ferma dopo N passi complessivi (e salva): test, prove
    lr: float | None = None
    weight_decay: float | None = None
    seed: int | None = None
    tau: float = 1.0  # PROVVISORIO: la scala dei punteggi con w non vincolato va ricontrollata
    lambda_kl: float = 0.0  # primo modello: solo InfoNCE (NON cfg.train.lambda_kl)
    lambda_tok: float = 1.0  # CE listwise sui token (vedi calcola_loss); 0 = spenta
    tau_tok: float = 0.2  # temperatura della CE listwise (punteggi medi O(1))
    tok_cross: bool = False  # CE listwise: il denominatore include anche gli altri contesti del batch
    warmup_frac: float = 0.05
    lr_min_frac: float = 0.1
    clip_norm: float = 1.0
    smoothing: int | None = None  # default cfg.search.stage1.smoothing_width (15)
    n_hard_same: int = 4
    n_cross_topk: int = 1
    chunk_score: int = 4096
    checkpoint_gradiente: bool = True
    checkpoint_ogni: int = 200
    eval_ogni: int = 0  # 0 = nessuna valutazione rapida (tranne alla fine se ``eval_finale``)
    eval_finale: bool = True
    log_ogni: int = 1
    cache_query_max: int = 30000
    # hidden dei contesti da cache su disco (cartella ``<doc_id>.npy``, vedi HiddenContesti);
    # None = il backbone ricalcola i contesti a ogni passo (comportamento storico)
    hidden_train_dir: str | None = None
    # regola di plateau: 0 = spenta; N = fermarsi se l'ultima valutazione non supera di almeno
    # ``plateau_delta`` punti il migliore delle N precedenti (vedi decide_plateau)
    stop_plateau: int = 0
    plateau_delta: float = 0.5  # punti percentuali (recall in [0, 100])
    metrica_eval: str = "totale"  # totale | A | B | media: per plateau e migliore.pt

    def risolvi(self, cfg: Any) -> OpzioniTrain:
        t = getattr(cfg, "train", None)
        s1 = getattr(getattr(cfg, "search", None), "stage1", None)
        o = dataclasses.replace(self)
        if o.epoche is None:
            o.epoche = int(getattr(t, "epochs", 1))
        if o.lr is None:
            o.lr = float(getattr(t, "lr", 3e-4))
        if o.weight_decay is None:
            o.weight_decay = float(getattr(t, "weight_decay", 0.01))
        if o.seed is None:
            o.seed = int(getattr(t, "seed", 0))
        if o.smoothing is None:
            o.smoothing = int(getattr(s1, "smoothing_width", 15))
        if o.batch_contesti < 1 or o.epoche < 1 or o.tau <= 0:
            raise ValueError("batch_contesti, epoche >= 1 e tau > 0")
        if o.hidden_train_dir is not None:
            o.hidden_train_dir = str(o.hidden_train_dir)
        if o.metrica_eval not in METRICHE_EVAL:
            raise ValueError(f"metrica_eval {o.metrica_eval!r} non in {METRICHE_EVAL}")
        if o.stop_plateau < 0 or o.plateau_delta < 0:
            raise ValueError("stop_plateau e plateau_delta >= 0")
        if o.stop_plateau and o.eval_ogni <= 0:
            raise ValueError("la regola di plateau richiede eval_ogni > 0 (valutazioni in corso)")
        return o


@dataclass
class ValutazioneRapida:
    """Cosa serve a ``eval_rapida.valuta_checkpoint`` (se i 51 hidden dev esistono)."""

    hidden_dir: str | Path
    domande_dev: list[dict]
    hidden_domande: dict
    tokenizer: Any = None
    estrazioni: str | Path | None = None

    def disponibile(self) -> tuple[bool, str]:
        m = H.leggi_manifest(self.hidden_dir)
        docs = {q["doc_id"] for q in self.domande_dev}
        fatti = set(m.get("documenti", {}))
        if not m:
            return False, f"nessun manifest in {self.hidden_dir}"
        if not docs <= fatti:
            return False, f"mancano gli hidden di {len(docs - fatti)}/{len(docs)} documenti dev"
        return True, ""


@dataclass
class RisultatoTrain:
    cartella: Path
    passi: int
    epoca: int
    n_domande: int
    n_contesti: int
    n_token: int
    secondi: float
    esempi_s: float
    vram_picco_mib: float | None
    ultimo_checkpoint: Path | None
    loss_finale: float | None
    n_saltati: int = 0
    valutazioni: list[dict] = field(default_factory=list)
    motivo_stop: str = "completato"  # completato | max_passi | plateau


# ---------------------------------------------------------------------------------------------
# utilita'
# ---------------------------------------------------------------------------------------------


def hash_dati(dataset) -> str:
    """Impronta dei dati: qid delle domande, lunghezza del contesto, seed, template."""
    h = hashlib.sha256()
    for q in sorted(d["qid"] for d in dataset.domande):
        h.update(q.encode("utf-8"))
        h.update(b"\0")
    h.update(
        f"{dataset.token_contesto}|{dataset.seed}|{dataset.template}|{dataset.max_token_domanda}".encode()
    )
    return h.hexdigest()


def lr_al_passo(passo: int, totale: int, base: float, warmup_frac: float, min_frac: float) -> float:
    """Warmup lineare (``passo`` 0-based) e poi coseno fino a ``min_frac * base``."""
    warm = max(1, int(round(totale * warmup_frac))) if warmup_frac > 0 else 0
    if warm and passo < warm:
        return base * (passo + 1) / warm
    prog = min(1.0, (passo - warm) / max(1, totale - warm))
    return base * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _git_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        return r.stdout.strip() or "no-git"
    except OSError:
        return "no-git"


def _num(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _sync(device) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _h2(x: torch.Tensor) -> torch.Tensor:
    """``Backbone.encode`` restituisce [1, T, H] (l'hook cattura l'ingresso della norma finale)."""
    return x[0] if x.dim() == 3 else x


def blocco_documenti(doc_ids) -> dict[str, str]:
    """Blocco ``"A"``/``"B"`` di ogni documento: ``doc_id`` ordinati, indice pari = A, dispari = B.

    Stessa regola di ``scripts/analisi_dump.py``: il checkpoint si sceglie su un blocco e si
    riporta sull'altro.
    """
    return {d: "AB"[i % 2] for i, d in enumerate(sorted(set(doc_ids)))}


def _media_recall(righe: list[dict]) -> tuple[float | None, int]:
    v = [float(r["recall"]) for r in righe if r.get("recall") is not None]
    return (float(np.mean(v)) if v else None), len(v)


def riepilogo_blocchi(righe: list[dict], doc_ids) -> dict:
    """recall@2K (campo ``recall`` delle righe di una testa) per blocco A/B e per lingua.

    ``recall_2K``: totale, A, B e media dei due blocchi (``None`` se un blocco non ha domande).
    ``per_blocco`` e ``per_lingua``: ``{chiave: {"n": ..., "recall_2K": ...}}``.
    """
    blocchi = blocco_documenti(doc_ids)
    tot, _ = _media_recall(righe)
    a, n_a = _media_recall([r for r in righe if blocchi.get(r["doc_id"]) == "A"])
    b, n_b = _media_recall([r for r in righe if blocchi.get(r["doc_id"]) == "B"])
    per_lingua = {}
    for lg in sorted({str(r.get("lingua")) for r in righe}):
        v, n = _media_recall([r for r in righe if str(r.get("lingua")) == lg])
        per_lingua[lg] = {"n": n, "recall_2K": v}
    return {
        "recall_2K": {
            "totale": tot,
            "A": a,
            "B": b,
            "media": (a + b) / 2 if a is not None and b is not None else None,
        },
        "per_blocco": {"A": {"n": n_a, "recall_2K": a}, "B": {"n": n_b, "recall_2K": b}},
        "per_lingua": per_lingua,
    }


def decide_plateau(storia: list[float], n: int, delta_punti: float) -> bool:
    """Regola di plateau: True se l'ULTIMA valutazione non supera di almeno ``delta_punti`` punti
    (la metrica e' una frazione: ``delta_punti / 100``) il migliore delle ``n`` precedenti.

    ``storia``: la metrica di ogni valutazione in ordine, l'ultima e' quella appena fatta.
    Finche' non ci sono ``n + 1`` valutazioni la regola non decide (False). Lettura letterale
    del compito: si ferma alla prima valutazione senza miglioramento sufficiente.
    """
    if n <= 0 or len(storia) < n + 1:
        return False
    migliore_prec = max(storia[-n - 1 : -1])
    return storia[-1] < migliore_prec + delta_punti / 100.0


def _eval_del_log(percorso: Path) -> list[dict]:
    """Le valutazioni gia' registrate in ``train_log.jsonl`` (anche prima di una ripresa)."""
    if not percorso.is_file():
        return []
    righe = [json.loads(r) for r in percorso.read_text("utf-8").splitlines() if r.strip()]
    return [r for r in righe if r.get("tipo") == "eval"]


def _migliore(storia: list[dict]) -> dict | None:
    """Valutazione con la metrica piu' alta (la prima in caso di parita')."""
    v = [r for r in storia if r.get("metrica") is not None]
    if not v:
        return None
    b = max(v, key=lambda r: r["metrica"])
    return {"passo": b["passo"], "metrica": b["metrica"], "metrica_nome": b.get("metrica_nome")}


def n_batch_epoca(n_contesti: int, batch_contesti: int, max_contesti: int | None) -> int:
    n = min(n_contesti, max_contesti) if max_contesti else n_contesti
    return math.ceil(n / batch_contesti)


def _batch_epoca(dataset, epoca: int, op: OpzioniTrain):
    """I batch dell'epoca, tagliati a ``max_contesti`` contesti."""
    visti = 0
    for b in dataset.batches(epoca, op.batch_contesti):
        if op.max_contesti:
            resto = op.max_contesti - visti
            if resto <= 0:
                return
            if len(b.contesti) > resto:
                b = D.Batch(b.contesti[:resto])
        visti += len(b.contesti)
        yield b


# ---------------------------------------------------------------------------------------------
# un passo
# ---------------------------------------------------------------------------------------------


class HiddenContesti:
    """Hidden dei CONTESTI letti dalla cache su disco (``hidden_train_dir``), a fette.

    Sostituisce ``backbone.encode(ctx.ids)``: il contesto e' la fetta ``[inizio, inizio+T)`` degli
    hidden del documento INTERO, calcolati a finestre da 32K con sovrapposizione (come in
    produzione; ``ar.train.hidden``). Differenza rispetto al forward del solo ritaglio: ogni token
    vede tutto il documento a sinistra, non solo il ritaglio; il ritaglio casuale non e' piu' un
    forward isolato. Il backbone non serve piu' per i contesti, solo per le domande
    (``HiddenDomande``).

    Coerenza, controllata UNA volta per documento prima dell'uso: voce nel manifest, ``n_token``
    del manifest == token del documento nel dataset == righe dell'hidden == righe degli offset,
    forma [N, 1024] uint16, ``sha256_testo`` del manifest == ``text.txt`` attuale. Errore con il
    ``doc_id``. Per la lettura: memory-map, con un LRU di ``max_documenti`` documenti aperti
    (la RAM non cresce con la cache).
    """

    def __init__(self, cartella: str | Path, dataset, device, max_documenti: int = 2):
        self.cartella = Path(cartella)
        self.dataset = dataset
        self.device = device
        self.max_documenti = max_documenti
        self._manifest = H.leggi_manifest(self.cartella).get("documenti", {})
        if not self._manifest:
            raise ValueError(f"nessun manifest con documenti in {self.cartella}")
        self._mm: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ok: set[str] = set()

    def verifica(self, doc_ids) -> None:
        """Controlla tutti i documenti indicati (prima del training: errori subito)."""
        for d in sorted(set(doc_ids)):
            self._apri(d)

    def _controlla(self, doc_id: str) -> None:
        voce = self._manifest.get(doc_id)
        if voce is None:
            raise ValueError(f"{doc_id}: nessuna voce nel manifest di {self.cartella}")
        if not (
            (self.cartella / f"{doc_id}.npy").is_file()
            and (self.cartella / f"{doc_id}.offsets.npy").is_file()
        ):
            raise ValueError(f"{doc_id}: hidden o offsets mancanti in {self.cartella}")
        mm = H.leggi_hidden(self.cartella, doc_id)
        off = H.leggi_offsets(self.cartella, doc_id)
        n_ds = len(self.dataset.cache.get(doc_id).ids)
        n_man = voce.get("n_token")
        if not (n_man == n_ds == mm.shape[0] == off.shape[0]):
            raise ValueError(
                f"{doc_id}: token incoerenti: manifest {n_man}, dataset {n_ds}, "
                f"hidden {mm.shape[0]}, offsets {off.shape[0]}"
            )
        if mm.ndim != 2 or mm.shape[1] != H.HIDDEN or mm.dtype != np.uint16:
            raise ValueError(f"{doc_id}: hidden di forma/dtype inattesi {mm.shape} {mm.dtype}")
        if voce.get("sha256_testo") != D.sha256_testo(self.dataset.cache.testo(doc_id)):
            raise ValueError(f"{doc_id}: text.txt cambiato dopo il calcolo degli hidden (sha256)")

    def _apri(self, doc_id: str) -> np.ndarray:
        if doc_id in self._mm:
            self._mm.move_to_end(doc_id)
            return self._mm[doc_id]
        if doc_id not in self._ok:
            self._controlla(doc_id)
            self._ok.add(doc_id)
        mm = H.leggi_hidden(self.cartella, doc_id)  # memory-map: nessuna copia in RAM
        self._mm[doc_id] = mm
        while len(self._mm) > self.max_documenti:
            self._mm.popitem(last=False)
        return mm

    def __call__(self, ctx) -> torch.Tensor:
        """bf16 [T, 1024] sul device: gli hidden del contesto ``ctx`` (``ContestoTrain``)."""
        mm = self._apri(ctx.doc_id)
        a, T = int(ctx.inizio_token), len(ctx)
        if a + T > mm.shape[0]:
            raise ValueError(
                f"{ctx.doc_id}: contesto [{a}, {a + T}) oltre i {mm.shape[0]} token dell'hidden"
            )
        return H.a_torch_bf16(mm[a : a + T], self.device)  # la fetta viene copiata


class HiddenDomande:
    """Hidden delle domande (codificate da sole), con cache in RAM: non dipendono dalla head.

    Chiave ``(qid, testo)``: con ``frazione_alt`` la stessa domanda puo' arrivare col testo
    originale in un'epoca e con ``question_alt`` in un'altra (scelta per epoca); con alt spento
    ogni ``qid`` ha un solo testo e la cache si comporta come prima. Le varianti occupano voci
    diverse: sopra ``massimo`` le voci in piu' si ricalcolano ogni volta (corretto, piu' lento).
    """

    def __init__(self, backbone, dataset, device, massimo: int = 30000):
        self.backbone, self.dataset, self.device, self.massimo = backbone, dataset, device, massimo
        self._c: dict[tuple[str, str], tuple[torch.Tensor, int]] = {}

    def __call__(self, d: D.DomandaTrain) -> tuple[torch.Tensor, int]:
        chiave = (d.qid, d.testo)
        voce = self._c.get(chiave)
        if voce is None:
            ids, inizio = self.dataset.codifica(d.testo)
            x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                hq = _h2(self.backbone.encode(x)).detach().to(torch.bfloat16).cpu().clone()
            voce = (hq, inizio)
            if len(self._c) < self.massimo:
                self._c[chiave] = voce
        return voce[0].to(self.device), voce[1]


def calcola_loss(
    head,
    backbone,
    batch: D.Batch,
    hq_cache: HiddenDomande,
    op: OpzioniTrain,
    device,
    etichette: Callable | None = None,
    hidden_contesti: Callable | None = None,
) -> tuple[torch.Tensor, dict]:
    """Loss di un batch (con grad sulla sola head) e diagnostica (float).

    ``hidden_contesti(ctx)``: se dato (``HiddenContesti``), gli hidden del contesto vengono dalla
    cache su disco invece del backbone; ``None`` = ``backbone.encode(ctx.ids)`` come sempre.
    """
    from torch.utils.checkpoint import checkpoint

    ctxs = batch.contesti
    chiavi, esclusi = [], []
    for ctx in ctxs:
        if hidden_contesti is not None:
            h = hidden_contesti(ctx).detach()
        else:
            x = torch.from_numpy(ctx.ids.astype(np.int64)).unsqueeze(0).to(device)
            with torch.no_grad():
                h = _h2(backbone.encode(x)).detach()
            del x
        chiavi.append(head.keys(h))  # con grad: i parametri della head, mai l'hidden
        esclusi.append(torch.from_numpy(ctx.esclusi).to(device))
        del h

    domande, home = [], []
    for c, ctx in enumerate(ctxs):
        for d in ctx.domande:
            domande.append((c, d))
            home.append(c)
    hq_l, ini_l = zip(*[hq_cache(d) for _, d in domande], strict=True)
    lung = [h.shape[0] for h in hq_l]
    q_all, w_all = head.queries(torch.cat(hq_l))
    q_i = [t[ini:] for t, ini in zip(torch.split(q_all, lung), ini_l, strict=True)]
    w_i = [t[ini:] for t, ini in zip(torch.split(w_all, lung), ini_l, strict=True)]

    def punteggio(q, w, k):
        # Media (non somma) sui token della domanda: la scala dei punteggi non dipende dalla
        # lunghezza della domanda e resta O(1) all'inizio (con la somma, smoke 2026-11-25: punteggi
        # ~50, gradienti ~3000, poi ReLU tutte morte e loss ferma a ln(8)). Per ogni domanda e'
        # una costante: non cambia la graduatoria dei token, quindi vale anche all'indicizzazione.
        return head.score(q, w, k, chunk=op.chunk_score) / q.shape[0]

    n_q, n_c = len(domande), len(ctxs)
    smussati: list[list[torch.Tensor | None]] = [[None] * n_c for _ in range(n_q)]
    grezzi_home: list[torch.Tensor | None] = [None] * n_q
    con_kl = op.lambda_kl > 0
    for i, (c0, _d) in enumerate(domande):
        for c in range(n_c):
            if c != c0 and (op.n_cross_topk == 0 or ctxs[c].doc_id == ctxs[c0].doc_id):
                continue
            if op.checkpoint_gradiente and torch.is_grad_enabled():
                s = checkpoint(punteggio, q_i[i], w_i[i], chiavi[c], use_reentrant=False)
            else:
                s = punteggio(q_i[i], w_i[i], chiavi[c])
            if c == c0 and con_kl:
                grezzi_home[i] = s
            smussati[i][c] = L.smooth_scores(s, exclude=esclusi[c], width=op.smoothing)

    spans = [[d.span] for _, d in domande]
    loss, diag = L.infonce_span(
        smussati,
        home,
        spans,
        tau=op.tau,
        n_hard_same=op.n_hard_same,
        n_cross_topk=op.n_cross_topk,
    )
    diag = dict(diag)
    diag["loss_infonce"] = float(loss.detach())
    kl_tot = loss.new_zeros(())
    diag["loss_kl"] = 0.0
    if con_kl:
        if etichette is None:
            raise ValueError("lambda_kl > 0 richiede etichette del teacher (callback 'etichette')")
        kls = []
        for i, (c0, d) in enumerate(domande):
            lab = etichette(d, ctxs[c0])
            if lab is not None:
                kls.append(L.kl_document(grezzi_home[i], lab, exclude=esclusi[c0]))
        if kls:
            kl_tot = torch.stack(kls).mean()
        diag["loss_kl"] = float(kl_tot.detach())
    total = loss + op.lambda_kl * kl_tot if con_kl else loss
    diag["loss_tok"] = 0.0
    if op.lambda_tok > 0:
        # CE listwise sui token del contesto di casa: -log(massa softmax dello span di risposta).
        # Segnale DENSO (ogni token riceve gradiente) che affianca l'InfoNCE sui soli picchi:
        # nelle prove del 2026-11-25 la sola InfoNCE con negativi difficili collassava a punteggi
        # ~0 per tutti (nessun gradiente discriminante). Non e' nel piano: da registrare.
        tok = []
        for i, (c0, d) in enumerate(domande):
            s_i = smussati[i][c0]
            a_, b_ = d.span
            if s_i is None or b_ <= a_:
                continue
            z = s_i / op.tau_tok
            den = z
            if op.tok_cross:
                # La softmax sul solo contesto di casa e' invariante alle traslazioni: non insegna
                # i livelli assoluti tra documenti. Con gli altri contesti (gia' calcolati, con grad)
                # al denominatore, il segnale denso confronta anche tra documenti diversi.
                altri = [
                    smussati[i][c] / op.tau_tok
                    for c in range(n_c)
                    if c != c0 and smussati[i][c] is not None
                ]
                if altri:
                    den = torch.cat([z, *altri])
            tok.append(torch.logsumexp(den, 0) - torch.logsumexp(z[a_:b_], 0))
        if tok:
            lt = torch.stack(tok).mean()
            diag["loss_tok"] = float(lt.detach())
            total = total + op.lambda_tok * lt
    diag["n_domande"] = float(n_q)
    diag["n_contesti"] = float(n_c)
    diag["n_token"] = float(sum(len(c) for c in ctxs))
    return total, diag


# ---------------------------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------------------------


def _head_config(head) -> dict:
    return {
        k: getattr(head, k)
        for k in ("hidden", "n_heads", "dim", "key_norm", "activation", "key_mlp")
        if hasattr(head, k)
    }


def salva_checkpoint(
    cartella: Path,
    nome_file: str,
    head,
    opt,
    stato: dict,
    dati: dict,
    cfg_dict: dict | None,
    *,
    aggiorna_ultimo: bool = True,
) -> Path:
    oggetto = {
        "formato": FORMATO_CHECKPOINT,
        "head": head.state_dict(),
        "opt": opt.state_dict(),
        "head_config": _head_config(head),
        "cfg": cfg_dict,
        "rng": torch.get_rng_state(),
        **stato,
        **dati,
    }
    dest = cartella / nome_file
    tmp = dest.with_suffix(".tmp")
    torch.save(oggetto, tmp)
    os.replace(tmp, dest)
    if not aggiorna_ultimo:  # es. migliore.pt: ultimo.pt resta l'ultimo stato del training
        return dest
    ultimo = cartella / "ultimo.pt"
    tmp2 = ultimo.with_suffix(".tmp")
    shutil.copyfile(dest, tmp2)
    os.replace(tmp2, ultimo)
    return dest


def carica_checkpoint(percorso: str | Path, map_location="cpu") -> dict:
    p = Path(percorso)
    if p.is_dir():
        p = p / "ultimo.pt"
    return torch.load(p, map_location=map_location, weights_only=False)


# ---------------------------------------------------------------------------------------------
# il ciclo
# ---------------------------------------------------------------------------------------------


def _cartella_run(runs_dir: Path, nome: str, giorno: str) -> Path:
    base = runs_dir / f"{giorno}-{nome}"
    c, k = base, 1
    while c.exists() and any(c.iterdir()):
        k += 1
        c = runs_dir / f"{giorno}-{nome}-{k}"
    c.mkdir(parents=True, exist_ok=True)
    return c


def _scrivi_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), "utf-8")


def _valuta(
    head, ev: ValutazioneRapida, passo: int, cartella: Path, stato_ev: dict, device
) -> dict:
    from ar.train import eval_rapida as E

    head.eval()
    try:
        out = E.valuta_checkpoint(
            head,
            ev.hidden_dir,
            ev.domande_dev,
            f"passo{passo:06d}",
            hidden_domande=ev.hidden_domande,
            tokenizer=ev.tokenizer,
            estrazioni=ev.estrazioni,
            runs_dir=cartella / "eval",
            device=str(device),
            righe_riuso=stato_ev.get("riuso"),
            giorno="eval",
        )
    finally:
        head.train()
    if "riuso" not in stato_ev:
        stato_ev["riuso"] = {
            k: v for k, v in out["righe"].items() if k in ("bm25_blocchi", "casuale")
        }
    sis = out["riepilogo"]["sistemi"]
    return {
        "recall": {k: v.get("recall") for k, v in sis.items()},
        "copertura": {k: v.get("copertura") for k, v in sis.items()},
        "per_tipo_head": {t: b.get("recall") for t, b in sis["head"].get("per_tipo", {}).items()},
        "confronti": {
            k: {c: v[c]["verdetto"] for c in ("recall", "copertura")}
            for k, v in out["riepilogo"]["confronti"].items()
        },
        # recall@2K della sola testa: totale, blocco A, blocco B, media; per blocco e per lingua
        **riepilogo_blocchi(out["righe"]["head"], [q["doc_id"] for q in ev.domande_dev]),
        "secondi": out["riepilogo"]["secondi"],
    }


def train(
    cfg,
    dataset,
    head,
    *,
    backbone,
    opzioni: OpzioniTrain | None = None,
    nome: str = "indexer",
    runs_dir: str | Path | None = None,
    riprendi: str | Path | None = None,
    valutazione: ValutazioneRapida | None = None,
    etichette: Callable | None = None,
    giorno: str | None = None,
    device=None,
    stampa: Callable[[str], None] | None = print,
    meta_extra: dict | None = None,
) -> RisultatoTrain:
    """Addestra ``head`` (solo la head: il backbone e' congelato). Ritorna un ``RisultatoTrain``.

    ``dataset``: ``DatasetTrain``. ``riprendi``: ``ultimo.pt`` (o la cartella del run) da cui
    continuare: si scrive nella STESSA cartella. ``etichette(domanda, contesto)``
    (-> TeacherLabel o None) solo per ``lambda_kl > 0``.

    ``opzioni.hidden_train_dir``: hidden dei contesti dalla cache (``HiddenContesti``), e il
    backbone serve solo per le domande (differenza sul forward del ritaglio: vedi la classe).
    ``meta_extra``: statistiche aggiuntive del run, scritte in ``meta.json`` (``statistiche_run``).
    Valutazioni (``valutazione``): ``migliore.pt`` per la metrica ``opzioni.metrica_eval``; con
    ``opzioni.stop_plateau = N`` il training si ferma pulito quando la regola di plateau scatta
    (``decide_plateau``); la storia delle valutazioni si legge dal log anche in ripresa.
    """
    op = (opzioni or OpzioniTrain()).risolvi(cfg)
    if op.lambda_kl > 0 and etichette is None:
        raise ValueError("lambda_kl > 0 richiede il callback 'etichette' (la KL non e' attiva)")
    log = stampa or (lambda _s: None)
    device = torch.device(device) if device is not None else next(head.parameters()).device
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=op.lr, weight_decay=op.weight_decay)

    cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else None
    impronta = hash_dati(dataset)
    n_ctx0 = len(dataset.contesti(0))
    if n_ctx0 == 0:
        raise ValueError("nessun contesto di training")
    hidden_ctx = None
    if op.hidden_train_dir:
        hidden_ctx = HiddenContesti(op.hidden_train_dir, dataset, device)
        hidden_ctx.verifica(c.doc_id for c in dataset.contesti(0))  # errori prima di tutto
    per_epoca0 = n_batch_epoca(n_ctx0, op.batch_contesti, op.max_contesti)
    totale = op.epoche * per_epoca0

    passo = epoca = batch0 = 0
    n_saltati = 0
    if riprendi is not None:
        ck = carica_checkpoint(riprendi, map_location="cpu")
        for k, atteso in (
            ("hash_dati", impronta),
            ("batch_contesti", op.batch_contesti),
            ("max_contesti", op.max_contesti),
            ("totale_passi", totale),
        ):
            if ck.get(k) != atteso:
                raise ValueError(f"ripresa impossibile: {k} {ck.get(k)!r} != {atteso!r}")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        passo, epoca, batch0 = int(ck["passo"]), int(ck["epoca"]), int(ck["batch_in_epoca"])
        torch.set_rng_state(ck["rng"])
        rp = Path(riprendi)
        cartella = rp if rp.is_dir() else rp.parent
        log(f"[train] ripresa da {cartella} al passo {passo} (epoca {epoca}, batch {batch0})")
    else:
        torch.manual_seed(op.seed)
        base = Path(runs_dir) if runs_dir is not None else _runs_default()
        cartella = _cartella_run(base, nome, giorno or date.today().isoformat())
        (cartella / "config.yaml").write_text(
            _yaml({"opzioni": dataclasses.asdict(op), "head": _head_config(head), "cfg": cfg_dict}),
            "utf-8",
        )

    meta_f = cartella / "meta.json"
    meta = json.loads(meta_f.read_text("utf-8")) if meta_f.is_file() else {}
    meta.setdefault("nome", nome)
    meta.setdefault("commit", _git_commit())
    meta["seed"] = op.seed
    meta["hash_dati"] = impronta
    meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    meta["torch"] = torch.__version__
    meta["python"] = sys.version.split()[0]
    meta["parametri_head"] = sum(p.numel() for p in head.parameters())
    meta["totale_passi"] = totale
    meta["n_contesti_epoca0"] = n_ctx0
    meta["dataset"] = dataset.statistiche(0)
    meta["hidden_train_dir"] = op.hidden_train_dir
    if meta_extra:
        meta["statistiche_run"] = meta_extra
    meta.setdefault("riprese", [])
    if riprendi is not None:
        meta["riprese"].append({"passo": passo, "ora": time.strftime("%Y-%m-%d %H:%M:%S")})
    meta["inizio"] = meta.get("inizio") or time.strftime("%Y-%m-%d %H:%M:%S")
    _scrivi_json(meta_f, meta)

    ev_attiva = False
    if valutazione is not None and (op.eval_ogni > 0 or op.eval_finale):
        ok, perche = valutazione.disponibile()
        ev_attiva = ok
        if not ok:
            log(f"[train] ATTENZIONE: valutazione rapida saltata ({perche})")
    stato_ev: dict = {}
    valutazioni: list[dict] = []
    storia_ev: list[dict] = _eval_del_log(cartella / "train_log.jsonl")  # plateau anche in ripresa
    esito_plateau: dict = {}

    hq_cache = HiddenDomande(backbone, dataset, device, op.cache_query_max)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t_inizio = time.perf_counter()
    tot_dom = tot_ctx = tot_tok = 0
    t_calc = 0.0
    ultima_loss = None
    ultimo_ck: Path | None = None
    fermato = False
    motivo = "completato"

    dati_ck = {
        "hash_dati": impronta,
        "seed": op.seed,
        "batch_contesti": op.batch_contesti,
        "max_contesti": op.max_contesti,
        "totale_passi": totale,
        "opzioni": dataclasses.asdict(op),
    }
    log_f = (cartella / "train_log.jsonl").open("a", encoding="utf-8")

    def salva(passo_: int, ep: int, b: int) -> Path:
        st = {"passo": passo_, "epoca": ep, "batch_in_epoca": b}
        return salva_checkpoint(
            cartella, f"ckpt-passo{passo_:06d}.pt", head, opt, st, dati_ck, cfg_dict
        )

    def valuta_ora(passo_: int, ep_: int, b_: int) -> bool:
        """Valutazione rapida; ``migliore.pt`` se la metrica migliora; True se il plateau ferma."""
        r = _valuta(head, valutazione, passo_, cartella, stato_ev, device)
        metrica = r["recall_2K"][op.metrica_eval]
        r.update(
            {"tipo": "eval", "passo": passo_, "metrica": metrica, "metrica_nome": op.metrica_eval}
        )
        precedenti = [x["metrica"] for x in storia_ev if x.get("metrica") is not None]
        if metrica is not None and (not precedenti or metrica > max(precedenti)):
            stato_m = {"passo": passo_, "epoca": ep_, "batch_in_epoca": b_}
            stato_m.update({"metrica": metrica, "metrica_nome": op.metrica_eval})
            salva_checkpoint(
                cartella,
                "migliore.pt",
                head,
                opt,
                stato_m,
                dati_ck,
                cfg_dict,
                aggiorna_ultimo=False,
            )
            r["migliore"] = True
        storia_ev.append(r)
        valutazioni.append(r)
        log_f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log_f.flush()
        log(
            f"[eval] passo {passo_}: recall {r['recall']} | 2K A {r['recall_2K']['A']} "
            f"B {r['recall_2K']['B']} tot {r['recall_2K']['totale']}"
        )
        if metrica is None or op.stop_plateau <= 0:
            return False
        serie = [x["metrica"] for x in storia_ev if x.get("metrica") is not None]
        if not decide_plateau(serie, op.stop_plateau, op.plateau_delta):
            return False
        esito_plateau.update(
            {
                "passo": passo_,
                "n": op.stop_plateau,
                "delta_punti": op.plateau_delta,
                "metrica_nome": op.metrica_eval,
                "serie": serie,
            }
        )
        log(f"[train] plateau: nessun miglioramento >= {op.plateau_delta} punti; si ferma")
        return True

    try:
        for ep in range(epoca, op.epoche):
            salta = batch0 if ep == epoca else 0
            b_idx = salta
            for batch in islice(_batch_epoca(dataset, ep, op), salta, None):
                t0 = time.perf_counter()
                lr = lr_al_passo(passo, totale, op.lr, op.warmup_frac, op.lr_min_frac)
                for g in opt.param_groups:
                    g["lr"] = lr
                loss, diag = calcola_loss(
                    head,
                    backbone,
                    batch,
                    hq_cache,
                    op,
                    device,
                    etichette,
                    hidden_contesti=hidden_ctx,
                )
                opt.zero_grad(set_to_none=True)
                ok = bool(torch.isfinite(loss))
                gnorm = float("nan")
                if ok:
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), op.clip_norm))
                    ok = math.isfinite(gnorm)
                if ok:
                    opt.step()
                else:
                    n_saltati += 1
                    opt.zero_grad(set_to_none=True)
                    log(f"[train] passo {passo}: loss/gradiente non finiti, passo saltato")
                _sync(device)
                dt = time.perf_counter() - t0
                t_calc += dt
                passo += 1
                b_idx += 1
                tot_dom += int(diag["n_domande"])
                tot_ctx += int(diag["n_contesti"])
                tot_tok += int(diag["n_token"])
                ultima_loss = _num(loss.detach())
                if op.log_ogni and passo % op.log_ogni == 0:
                    rec = {
                        "tipo": "train",
                        "passo": passo,
                        "epoca": ep,
                        "loss": ultima_loss,
                        "loss_infonce": _num(diag["loss_infonce"]),
                        "loss_kl": _num(diag["loss_kl"]),
                        "loss_tok": _num(diag["loss_tok"]),
                        "acc_top1": _num(diag["acc_top1"]),
                        "margin_mean": _num(diag["margin_mean"]),
                        "pos_mean": _num(diag["pos_mean"]),
                        "neg_mean": _num(diag["neg_mean"]),
                        "n_queries": diag["n_queries"],
                        "n_skipped": diag["n_skipped"],
                        "lr": lr,
                        "grad_norm": _num(gnorm),
                        "saltato": not ok,
                        "n_domande": int(diag["n_domande"]),
                        "n_contesti": int(diag["n_contesti"]),
                        "esempi_s": diag["n_domande"] / dt,
                        "secondi_passo": dt,
                    }
                    if str(device).startswith("cuda"):
                        rec["vram_picco_mib"] = torch.cuda.max_memory_allocated() / 2**20
                    log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    log_f.flush()
                    log(
                        f"[train] passo {passo}/{totale} loss {ultima_loss} acc {rec['acc_top1']} "
                        f"margin {rec['margin_mean']} lr {lr:.2e} {rec['esempi_s']:.1f} es/s"
                    )
                if op.checkpoint_ogni and passo % op.checkpoint_ogni == 0:
                    ultimo_ck = salva(passo, ep, b_idx)
                if (
                    ev_attiva
                    and op.eval_ogni
                    and passo % op.eval_ogni == 0
                    and valuta_ora(passo, ep, b_idx)
                ):
                    fermato, motivo = True, "plateau"
                    break
                if op.max_passi is not None and passo >= op.max_passi:
                    fermato, motivo = True, "max_passi"
                    break
            if fermato:
                break
            batch0 = 0
        # stato "prossimo da eseguire": (epoca, batch). Un batch_in_epoca pari alla lunghezza
        # dell'epoca e' valido: in ripresa si saltano tutti e si passa all'epoca dopo.
        ep_s, b_s = (ep, b_idx) if fermato else (op.epoche, 0)
        ultimo_ck = salva(passo, ep_s, b_s)
        if ev_attiva and op.eval_finale and not (op.eval_ogni and passo % op.eval_ogni == 0):
            valuta_ora(passo, ep_s, b_s)
    finally:
        log_f.close()

    secondi = time.perf_counter() - t_inizio
    picco = torch.cuda.max_memory_allocated() / 2**20 if str(device).startswith("cuda") else None
    meta = json.loads(meta_f.read_text("utf-8"))
    meta.update(
        {
            "fine": time.strftime("%Y-%m-%d %H:%M:%S"),
            "durata_s": meta.get("durata_s", 0.0) + secondi,
            "passi": passo,
            "n_saltati": n_saltati,
            "esempi_s": tot_dom / max(t_calc, 1e-9),
            "vram_picco_mib": picco,
            "ultimo_checkpoint": str(ultimo_ck),
            "fermato_a_max_passi": motivo == "max_passi",
            "motivo_stop": motivo,
            "fermato_plateau": esito_plateau or None,
            "migliore": _migliore(storia_ev),
        }
    )
    _scrivi_json(meta_f, meta)
    return RisultatoTrain(
        cartella=cartella,
        passi=passo,
        epoca=ep_s,
        n_domande=tot_dom,
        n_contesti=tot_ctx,
        n_token=tot_tok,
        secondi=secondi,
        esempi_s=tot_dom / max(t_calc, 1e-9),
        vram_picco_mib=picco,
        ultimo_checkpoint=ultimo_ck,
        loss_finale=ultima_loss,
        n_saltati=n_saltati,
        valutazioni=valutazioni,
        motivo_stop=motivo,
    )


def _runs_default() -> Path:
    from ar.paths import cartella_runs

    return cartella_runs()


def _yaml(obj) -> str:
    import yaml

    return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
