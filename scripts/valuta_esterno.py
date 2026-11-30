#!/usr/bin/env python
"""Valutazione esterna (LegalBench-RAG) del nostro sistema e delle baseline a chunk e BM25.

Legge la cartella prodotta da ``prepara_esterno.py`` (``estratti/``, ``domande.jsonl``) e usa il corpus
COMPLETO della sorgente, anche i documenti senza domande (sono distrattori). Sistemi:

* ``nostro``: head 32K a finestre (chiavi da ``chiavi_con_ripiego`` di ``elaborazione_produzione``), prior
  di documento BM25 (``DocBM25`` come in ``sistema_finale``), picchi a finestre di 96 token e RRF con il BM25
  a blocchi (400). Righe ``head_prior`` e ``rrf_prior``.
* ``chunk_ibrido``: ``chunk_rag`` con chunk da 512 token e sovrapposizione 64, denso piu' BM25, RRF e reranker
  Qwen3 (formato ufficiale). Riga ``chunk_rag_ibrido``.
* ``bm25_blocchi``: BM25 sui blocchi di layout (pezzi di ~96 token), stesso budget e stessa metrica.

Metrica: come ``eval_rapida`` (recall@K = copertura dello span oro ``answer_char_spans[0]`` >= 50% entro
il budget K in token Qwen3.5). Il campo storico ``recall_tutti_span@K`` applica la soglia
alla copertura aggregata in caratteri. ``recall_token_ogni_span@K`` richiede il 50% dei token
di ciascuno span. ``recall_token_primo@K`` usa i token del primo span.

Scrive ``runs/2026-11-26-<nome>/``: ``per_question.jsonl`` (una riga per domanda e sistema, campo
``sistema``) e ``summary.json`` (medie per sistema, per tipo e lingua, tempi per fase, errori). I file
sono riscritti dopo ogni sistema. Se un sistema GPU fallisce (OOM o documento non elaborabile) l'errore
va in ``summary.json`` e il run continua con gli altri sistemi.

Con ``--prior-oracolo`` il prior di documento del sistema nostro e' sostituito dal documento oro
(0 per il doc oro, -50 per gli altri): le righe diventano ``head_prior_oracolo`` e ``rrf_prior_oracolo``
e il summary riporta ``prior_oracolo: true``. Misura il tetto del sistema con prior perfetto.

Con ``--g1`` il sistema nostro produce anche un secondo set di picchi sugli STESSI punteggi (nessun nuovo
forward, nessun nuovo calcolo delle chiavi): ``scegli_finestre_raggio`` di ``dump_candidati`` con raggio di
soppressione 48 token e 300 picchi. Righe ``head_prior_g1`` e ``rrf_prior_g1`` (con ``--prior-oracolo``:
``head_prior_oracolo_g1`` e ``rrf_prior_oracolo_g1``), con gli stessi campi delle altre tranne ``latenza_ms``
(la latenza resta quella del sistema base). Il summary riporta ``g1: true``.

Uso (GPU libera, niente Strata, priorita' alta):
    .venv/Scripts/python.exe -X utf8 scripts/valuta_esterno.py \
        --preparato data/esterno-preparato/privacy_qa --nome esterno-privacy-p2r1 \
        [--sistemi nostro chunk_ibrido bm25_blocchi] [--max-domande 0] [--riscalda] \
        [--prior-oracolo] [--g1]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from sistema_finale import _priorita_processo  # noqa: E402  (stessa funzione di sistema_finale)

BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET = 2048
SISTEMI = ("nostro", "chunk_ibrido", "bm25_blocchi")
FRAZIONE_MEMORIA = 0.9  # come elaborazione_produzione: senza tetto WDDM riversa la VRAM in RAM
FINESTRA_PICCO = 96  # come sistema_finale
PICCHI_MAX = 150
RAGGIO_G1 = 48  # --g1: raggio di soppressione dopo ogni picco (token), finestre di FINESTRA_PICCO
PICCHI_G1 = 300  # --g1: picchi della lista head del sistema g1
BM25_FINESTRE = 400
SMOOTHING = 15
RISCALDAMENTO_TOKEN = 8192
CHECKPOINT_DEFAULT = RADICE / "runs" / "2026-11-25-indexer-32k" / "ultimo.pt"
COPIA_L12 = RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
CACHE_DEFAULT = RADICE / "data" / "baselines_cache" / "esterno"
NOTA = (
    "Token Qwen3.5 (backbone L=12). nostro: query troncata a MAX_TOKEN_DOMANDA=64 token come in "
    "addestramento (il conteggio dei troncati e' in troncatura_domande); chunk_rag: query intera "
    "(fino a 8192 token). Tempi a muro con torch.cuda.synchronize prima di ogni lettura. "
    "Gli span del benchmark sono in caratteri del testo con newline universali (prepara_esterno)."
)


class SistemaFallito(RuntimeError):
    """Un sistema non si puo' completare (per esempio un documento che non entra in memoria)."""


# ---------------------------------------------------------------------------
# metriche (funzioni di riga: stesse convenzioni di eval_rapida)
# ---------------------------------------------------------------------------


def metriche_tutti_span(finestre, corpus, q: dict, budgets) -> dict:
    """Campi storici che misurano la copertura aggregata in caratteri."""
    from ar.train import eval_rapida as E

    doc_oro = corpus.doc_ids.index(q["doc_id"])
    spans = [tuple(s) for s in q["answer_char_spans"]]
    r: dict = {}
    for b in budgets:
        nome = E._nome_budget(b)
        cov = E.copertura_oro(E.applica_budget(finestre, b), corpus, doc_oro, spans)
        r[f"copertura_tutti_span@{nome}"] = cov
        r[f"recall_tutti_span@{nome}"] = float(cov >= E.SOGLIA_COPERTURA)
    return r


def campi_documento(r: dict, q: dict, corpus) -> None:
    di = corpus.doc_ids.index(q["doc_id"])
    r["lung_doc"] = int(corpus.limiti[di + 1] - corpus.limiti[di])
    r["pos_relativa"] = q["answer_char_spans"][0][0] / max(1, len(corpus.testi[q["doc_id"]]))


def verifica_riga(r: dict) -> None:
    """Controllo di coerenza: a 2K la copertura di tutti gli span e' quella con l'intestazione."""
    if abs(r["copertura_tutti_span@2K"] - r["copertura_con_header"]) > 1e-9:
        raise RuntimeError(f"{r['sistema']} {r['qid']}: copertura tutti span != copertura_con_header")


def quota_doc_oro(finestre, corpus, di_oro: int, budget: int) -> float:
    """Frazione dei token restituiti entro ``budget`` (``applica_budget``) che cadono nel documento oro."""
    from ar.train import eval_rapida as E

    iv = E.applica_budget(finestre, budget)
    tot = sum(y - x for _, x, y in iv)
    if tot == 0:
        return 0.0
    return float(sum(y - x for d, x, y in iv if d == di_oro) / tot)


def diagnosi_top1(fh, fr, corpus, di_oro: int) -> dict:
    """Campi per domanda del sistema nostro: prima finestra della head e della rrf, quota nel doc oro.

    Le finestre sono ``(doc, a, b, v)`` con ``doc`` indice del corpus: anche il confronto con il doc
    oro (``di_oro``, indice del corpus) avviene sull'indice, non sul nome. Lista vuota: ``None``/falso.
    """
    d_h = int(fh[0][0]) if len(fh) else None
    d_r = int(fr[0][0]) if len(fr) else None
    return {
        "doc_top1_head": corpus.doc_ids[d_h] if d_h is not None else None,
        "doc_top1_ok_head": d_h == di_oro,
        "doc_top1_ok_rrf": d_r == di_oro,
        "quota_budget_2K_doc_oro": quota_doc_oro(fr, corpus, di_oro, 2048),
        "quota_budget_12K_doc_oro": quota_doc_oro(fr, corpus, di_oro, 12288),
    }


def riepilogo_sistema(righe: list[dict]) -> dict:
    from ar.train import eval_rapida as E

    out = E.riepilogo_sistema(righe)
    for b in BUDGETS:
        nome = E._nome_budget(b)
        for chiave in (f"recall_tutti_span@{nome}", f"copertura_tutti_span@{nome}"):
            out[chiave] = float(np.mean([r[chiave] for r in righe]))
    out["n_documenti"] = len({r["doc_id"] for r in righe})
    return out


# ---------------------------------------------------------------------------
# sistemi
# ---------------------------------------------------------------------------


def righe_nostro(
    *, torch, D, E, cfg, tok, corpus, ids_doc, domande, indice, bmdoc, checkpoint, lam,
    finestra, sovrapposizione, riscalda, dev, tempi, prior_oracolo: bool = False, g1: bool = False,
    semantico: bool = False,
) -> dict[str, list[dict]]:
    """Sistema nostro: head a finestre, prior di documento, picchi, RRF con il BM25 a blocchi.

    Con ``prior_oracolo`` il vettore ``lp`` (ordine di ``bmdoc``) vale 0 per il doc oro e -50 per gli
    altri; il prior reale resta misurato in ``prior_top1_ok`` prima della sostituzione.
    Con ``g1`` si aggiungono le righe ``*_g1`` (secondo set di picchi, vedi il modulo).
    """
    from ar.indexer.head import IndexerHead
    from ar.model.backbone import Backbone
    from diagnosi_indexer import rrf
    from elaborazione_produzione import chiavi_con_ripiego
    from sistema_finale import log_softmax_prior

    if g1:
        from dump_candidati import scegli_finestre_raggio

    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    del st
    dt = E._param_dtype(head)
    t0 = time.perf_counter()
    bb = Backbone.da_copia(str(COPIA_L12), device=dev, attn_impl="sdpa")
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != "sdpa":
        raise SistemaFallito(f"attn_implementation={impl}, attesa sdpa")
    tempi["caricamento_modelli_head_backbone_s"] = round(time.perf_counter() - t0, 2)
    if riscalda:
        with torch.no_grad():
            x = torch.randint(0, bb.embed_tokens.num_embeddings, (1, RISCALDAMENTO_TOKEN), device=dev)
            head.keys(bb.encode(x)[0].to(dt))  # scartato: scalda backbone e head
        bb._catturato.pop("h", None)
        torch.cuda.synchronize()

    # chiavi di tutto il corpus, fp16, su GPU; preallocate per non raddoppiare il picco su maud
    lim = corpus.limiti
    n_tok = int(lim[-1])
    keys = torch.empty((n_tok, head.dim), dtype=torch.float16, device=dev)
    t_bb = t_ch = t_sprecato = 0.0
    n_ripiego = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i, d in enumerate(corpus.doc_ids):
            if len(ids_doc[i]) == 0:
                continue
            r = chiavi_con_ripiego(bb, head, dt, ids_doc[i], finestra, sovrapposizione)
            t_sprecato += r["sprecato_s"]
            if r["chiavi"] is None:
                raise SistemaFallito(f"{d} ({len(ids_doc[i])} token) non elaborato: {r['errore']}")
            n_ripiego += int(r["ripiego"])
            keys[int(lim[i]) : int(lim[i + 1])] = r["chiavi"]
            t_bb += r["t"]["backbone"]
            t_ch += r["t"]["chiavi"]
            del r
    torch.cuda.synchronize()
    tempi["backbone_s"] = round(t_bb, 3)
    tempi["chiavi_head_s"] = round(t_ch, 3)
    tempi["oom_sprecato_s"] = round(t_sprecato, 3)
    tempi["n_documenti_ripiego_oom"] = n_ripiego
    tempi["backbone_chiavi_muro_s"] = round(time.perf_counter() - t0, 3)

    validi = torch.from_numpy(~corpus.esclusi).to(dev)
    lo, hi = E.indici_smoothing(lim, SMOOTHING, dev)
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)
    pos_dev = np.array([bmdoc.pos[d] for d in corpus.doc_ids])
    sfx = "_oracolo" if prior_oracolo else ""
    nome_head, nome_rrf = f"head_prior{sfx}", f"rrf_prior{sfx}"
    nome_head_g1, nome_rrf_g1 = f"head_prior{sfx}_g1", f"rrf_prior{sfx}_g1"
    righe: dict[str, list[dict]] = {nome_head: [], nome_rrf: []}
    if g1:
        righe[nome_head_g1], righe[nome_rrf_g1] = [], []
    if semantico:
        from ar.search.picchi import finestre_picchi
        from ar.search.semantico import Encoder, Indice, alterna

        t0 = time.perf_counter()
        encoder_sem = Encoder()
        indice_sem = Indice(corpus, encoder_sem)
        torch.cuda.synchronize()
        tempi["indice_semantico_s"] = round(time.perf_counter() - t0, 3)
        tempi["vettori_semantici_byte"] = indice_sem.vec.nbytes
        tempi["picchi_topk_equivalenti"] = False
        righe["semantico"], righe["mix_semantico_g1"] = [], []
    latenze: list[float] = []
    latenze_g1, latenze_mix = [], []
    with torch.no_grad():
        for i, q in enumerate(domande):
            t1 = time.perf_counter()
            ids_q, ini = D.codifica_domanda(tok, q["question"], D.TEMPLATE_DOMANDA, D.MAX_TOKEN_DOMANDA)
            x = torch.from_numpy(ids_q.astype(np.int64)).unsqueeze(0).to(dev)
            h = bb.encode(x)[0]
            qq, ww = head.queries(h.to(dt))
            bb._catturato.pop("h", None)
            qq, ww = qq[ini:].float(), ww[ini:].float()
            sm = E.smussa(E.punteggi_token(head, qq, ww, keys), validi, lo, hi)
            sig = float(sm[validi].std())
            lp = log_softmax_prior(bmdoc.punteggi(q["question"]))
            # lp e' nell'ordine di bmdoc (pos_dev lo riporta al corpus): l'indice del doc oro e' bmdoc.pos
            i_oro_lp = bmdoc.pos[q["doc_id"]]
            # prior reale, misurato PRIMA dell'oracolo: il doc col log-prior massimo deve essere unico
            massimo = lp.max()
            prior_top1_ok = bool(lp[i_oro_lp] == massimo and np.count_nonzero(lp == massimo) == 1)
            if prior_oracolo:
                lp = np.full_like(lp, -50.0)
                lp[i_oro_lp] = 0.0
            pr = torch.tensor(lp[pos_dev], dtype=torch.float32, device=dev)[dtok]
            smp = torch.where(torch.isinf(sm), sm, sm + lam * sig * pr)
            if semantico:
                torch.cuda.synchronize()
                t_score = time.perf_counter() - t1
                fh = finestre_picchi(smp, lim, FINESTRA_PICCO, FINESTRA_PICCO, PICCHI_MAX)
            else:
                fh = E.scegli_finestre(smp, lim, FINESTRA_PICCO, PICCHI_MAX)
            t_bm25 = time.perf_counter()
            fb = indice.finestre(q["question"], q["lingua"], BM25_FINESTRE)
            durata_bm25 = time.perf_counter() - t_bm25
            fr = rrf([fh, fb])
            latenze.append((time.perf_counter() - t1) * 1000)
            di_oro = corpus.doc_ids.index(q["doc_id"])
            campi = {"prior_top1_ok": prior_top1_ok, **diagnosi_top1(fh, fr, corpus, di_oro)}
            for nome, f in ((nome_head, fh), (nome_rrf, fr)):
                r = E._base(q, nome)
                r.update(E._riga_metriche(f, corpus, q, list(BUDGETS), BUDGET))
                r.update(metriche_tutti_span(f, corpus, q, BUDGETS))
                campi_documento(r, q, corpus)
                r.update(campi)
                r["latenza_ms"] = round(latenze[-1], 1)
                verifica_riga(r)
                righe[nome].append(r)
            if g1:
                # stessi smp (E.scegli_finestre non lo modifica) e stessa fb: cambia solo il raggio.
                # Dopo latenze.append: la latenza misurata e' quella del solo sistema base.
                if semantico:
                    t_g1 = time.perf_counter()
                    fh_g1 = finestre_picchi(smp, lim, FINESTRA_PICCO, RAGGIO_G1, PICCHI_G1)
                    if i == 0:
                        if fh != E.scegli_finestre(smp, lim, FINESTRA_PICCO, PICCHI_MAX):
                            raise RuntimeError("Top-k non equivalente alla selezione storica")
                        if fh_g1 != scegli_finestre_raggio(
                            smp, lim, FINESTRA_PICCO, RAGGIO_G1, PICCHI_G1
                        ):
                            raise RuntimeError("Top-k non equivalente alla selezione storica G1")
                        tempi["picchi_topk_equivalenti"] = True
                else:
                    fh_g1 = scegli_finestre_raggio(smp, lim, FINESTRA_PICCO, RAGGIO_G1, PICCHI_G1)
                fr_g1 = rrf([fh_g1, fb])
                if semantico:
                    durata_g1 = t_score + durata_bm25 + time.perf_counter() - t_g1
                    latenze_g1.append(1000 * durata_g1)
                campi_g1 = {"prior_top1_ok": prior_top1_ok, **diagnosi_top1(fh_g1, fr_g1, corpus, di_oro)}
                ordini = [(nome_head_g1, fh_g1), (nome_rrf_g1, fr_g1)]
                if semantico:
                    t_sem = time.perf_counter()
                    sem = indice_sem.cerca(encoder_sem.query(q["question"]), lp[pos_dev])
                    mix = alterna(fr_g1, sem)
                    latenze_mix.append(1000 * (durata_g1 + time.perf_counter() - t_sem))
                    ordini.extend([("semantico", sem), ("mix_semantico_g1", mix)])
                for nome, f in ordini:
                    r = E._base(q, nome)
                    r.update(E._riga_metriche(f, corpus, q, list(BUDGETS), BUDGET))
                    r.update(metriche_tutti_span(f, corpus, q, BUDGETS))
                    campi_documento(r, q, corpus)
                    if nome in (nome_head_g1, nome_rrf_g1):
                        r.update(campi_g1)
                    if semantico:
                        spans = q["answer_char_spans"][:1]
                        cov = E.coperture_span_token([w[:3] for w in f[:128]], corpus, di_oro, spans)
                        r["pool128_token_primo"] = float(cov[0] >= E.SOGLIA_COPERTURA)
                    verifica_riga(r)
                    righe[nome].append(r)
                if semantico and (i + 1) % 200 == 0:
                    print(f"{i+1}/{len(domande)} domande valutate", flush=True)
    tempi["query_latenza_ms_p50_nostro"] = round(float(np.median(latenze)), 1)
    if semantico:
        for nome, misure in (("g1", latenze_g1), ("mix", latenze_mix)):
            campione = misure[10:] or misure
            tempi[f"latenza_{nome}_ms_p50_p95"] = np.percentile(campione, [50, 95]).tolist()
    return righe


def righe_chunk(*, dev, corpus, domande, cache_dir: Path, tempi) -> dict[str, list[dict]]:
    """Baseline chunk_rag ibrida (512/64, denso + BM25, RRF, reranker), con ``valuta_chunk_rag``."""
    from ar.eval.baselines import chunk_rag as C

    t0 = time.perf_counter()
    chunks = C.costruisci_chunk(corpus, 512, 64)
    emb = C.embedda_chunk_con_cache(corpus, chunks, cache_dir=cache_dir, device=dev)
    sis = C.ChunkRAG(corpus, chunks, emb, device=dev)
    tempi["embedding_chunk_s"] = round(time.perf_counter() - t0, 2)
    tempi["n_chunk"] = len(chunks)
    # valuta_chunk_rag non restituisce gli intervalli: si registrano le finestre di ogni classifica
    # (riscalda non chiama classifica, quindi la i-esima registrazione e' la i-esima riga)
    registrate: list[list] = []
    classifica_originale = sis.classifica

    def classifica_registrando(domanda, lingua, **kw):
        out = classifica_originale(domanda, lingua, **kw)
        registrate.append(out)
        return out

    sis.classifica = classifica_registrando
    righe = C.valuta_chunk_rag(
        corpus, domande, sis, nome="chunk_rag_ibrido", ibrido=True, rerank=True, formato_rerank="ufficiale"
    )
    if len(righe) != len(domande) or len(registrate) != len(domande):
        raise RuntimeError("valuta_chunk_rag: numero di righe o di classifiche diverso dalle domande")
    for r, fin, q in zip(righe, registrate, domande):
        if r["qid"] != q["qid"]:
            raise RuntimeError("valuta_chunk_rag: ordine delle righe diverso dalle domande")
        r.update(metriche_tutti_span(fin, corpus, q, BUDGETS))
        verifica_riga(r)
    return {"chunk_rag_ibrido": righe}


def righe_bm25(*, corpus, domande, indice) -> dict[str, list[dict]]:
    """BM25 sui blocchi: come ``E.valuta_bm25``, ma con gli intervalli per lo span di tutti gli span."""
    from ar.train import eval_rapida as E

    righe = []
    latenze = []
    for q in domande:
        t1 = time.perf_counter()
        fin = indice.finestre(q["question"], q["lingua"], max(BUDGETS) + 5)
        latenze.append((time.perf_counter() - t1) * 1000)
        r = E._base(q, "bm25_blocchi")
        r.update(E._riga_metriche(fin, corpus, q, list(BUDGETS), BUDGET))
        r.update(metriche_tutti_span(fin, corpus, q, BUDGETS))
        campi_documento(r, q, corpus)
        r["latenza_ms"] = round(latenze[-1], 1)
        verifica_riga(r)
        righe.append(r)
    return {"bm25_blocchi": righe}


def libera_gpu(torch) -> None:
    """Modelli di ``chunk_rag`` tenuti dalle cache ``lru_cache``: senza ``cache_clear`` restano in VRAM."""
    gc.collect()
    try:
        from ar.eval.baselines import chunk_rag as C

        C._modello.cache_clear()
        C._tokenizer.cache_clear()
    except ImportError:
        pass
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# uscita
# ---------------------------------------------------------------------------


def scrivi(cartella: Path, righe_per: dict[str, list[dict]], summary: dict) -> None:
    cartella.mkdir(parents=True, exist_ok=True)
    with (cartella / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for righe in righe_per.values():
            for r in righe:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (cartella / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), "utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--preparato", required=True, help="cartella di prepara_esterno.py")
    p.add_argument("--nome", required=True, help="output: runs/2026-11-26-<nome>/")
    p.add_argument("--out", type=Path, help="cartella di output esplicita")
    p.add_argument("--semantico", action="store_true", help="aggiunge ricerca per token ModernColBERT e mix 1:1")
    p.add_argument("--sistemi", nargs="*", choices=SISTEMI, default=list(SISTEMI))
    p.add_argument("--checkpoint", default=str(CHECKPOINT_DEFAULT))
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--finestra", type=int, default=32768)
    p.add_argument("--sovrapposizione", type=int, default=4096)
    p.add_argument("--max-domande", type=int, default=0, help="0 = tutte (le prime N in ordine)")
    p.add_argument("--cache-dir", default=str(CACHE_DEFAULT))
    p.add_argument("--riscalda", action="store_true", help="un forward scartato su 8192 token casuali")
    p.add_argument(
        "--prior-oracolo",
        action="store_true",
        help="sistema nostro: prior di documento oracolo (doc oro 0, altri -50); righe *_prior_oracolo",
    )
    p.add_argument(
        "--g1",
        action="store_true",
        help="sistema nostro: secondo set di picchi (raggio 48, 300 picchi) sugli stessi punteggi; righe *_g1",
    )
    a = p.parse_args(argv)
    if a.semantico and (not a.g1 or a.prior_oracolo or "nostro" not in a.sistemi):
        p.error("--semantico richiede --g1, il sistema nostro e il prior reale")
    if a.finestra <= a.sovrapposizione:
        p.error("--finestra deve superare --sovrapposizione")

    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print("ATTENZIONE: tempi a priorita' normale. PRIORITA' LETTA: " + priorita.upper(), flush=True)

    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.gpu_guard import rifiuta_se_strata
    from ar.train import data as D
    from ar.train import eval_rapida as E
    from sistema_finale import DocBM25

    if a.semantico:
        from ar.gpu_guard import GpuOccupata, SOGLIA_MIB_LIBERA, stato

        uso = stato()
        memoria = uso["gpu_usata_mib"]
        if memoria is None or memoria > SOGLIA_MIB_LIBERA or uso["processi_di_calcolo"]:
            raise GpuOccupata(f"Indice semantico: GPU occupata o memoria non rilevabile: {uso}")
    else:
        rifiuta_se_strata("valuta_esterno")
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)

    prep = Path(a.preparato).resolve()
    est = prep / "estratti"
    domande = D.leggi_jsonl(prep / "domande.jsonl")
    if a.max_domande:
        domande = domande[: a.max_domande]
    if not domande:
        raise SystemExit(f"nessuna domanda in {prep / 'domande.jsonl'}")
    doc_ids = sorted(d for d in os.listdir(est) if (est / d / "text.txt").is_file())
    mancanti = {q["doc_id"] for q in domande} - set(doc_ids)
    if mancanti:
        raise SystemExit(f"documenti delle domande assenti da estratti/: {sorted(mancanti)[:3]}")
    lingue = tuple(sorted({q["lingua"] for q in domande}))
    sorgente = None
    if (prep / "riepilogo_preparazione.json").is_file():
        sorgente = json.loads((prep / "riepilogo_preparazione.json").read_text("utf-8")).get("sorgente")

    cfg = ar.config.load(RADICE / "configs", verbose=False)
    bcfg = cfg.backbone
    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    troncatura = D.conta_troncate(tok, domande)
    tempi: dict = {}

    # ---- corpus: tokenizzazione di tutti i documenti (anche i distrattori) -----------------------
    cache_doc = D.CacheDocumenti(tok, estrazioni=est, max_in_memoria=1)
    ids_doc, offsets, esclusi, testi = [], [], [], {}
    t_tok = 0.0
    for d in doc_ids:
        t0 = time.perf_counter()
        doc = cache_doc.get(d)
        t_tok += time.perf_counter() - t0
        testi[d] = D.leggi_testo(d, est)
        ids_doc.append(doc.ids)
        offsets.append(doc.offsets)
        esclusi.append(doc.esclusi)
    lim = np.zeros(len(doc_ids) + 1, dtype=np.int64)
    lim[1:] = np.cumsum([len(x) for x in ids_doc], dtype=np.int64)
    corpus = E.CorpusDev(
        est, doc_ids, lim, offsets, np.concatenate(esclusi) if esclusi else np.zeros(0, bool), testi
    )
    tempi["tokenizzazione_s"] = round(t_tok, 3)
    n_tok = int(lim[-1])

    # ---- indici BM25 (CPU), condivisi fra i sistemi --------------------------------------------
    t0 = time.perf_counter()
    pezzi = E.pezzi_dei_blocchi(corpus, est)
    indice = E.IndiceBM25(corpus, pezzi, lingue=lingue)
    tempi["indice_bm25_blocchi_s"] = round(time.perf_counter() - t0, 3)
    bmdoc = None
    if "nostro" in a.sistemi:
        t0 = time.perf_counter()
        bmdoc = DocBM25(est)
        tempi["indice_bm25_documenti_s"] = round(time.perf_counter() - t0, 3)

    ordine = [s for s in SISTEMI if s in a.sistemi]
    righe_per: dict[str, list[dict]] = {}
    riepiloghi: dict[str, dict] = {}
    errori: dict[str, dict] = {}
    cartella = a.out or RADICE / "runs" / f"2026-11-26-{a.nome}"

    def riassunto() -> dict:
        return {
            "nome": a.nome,
            "sorgente": sorgente,
            "versione_metriche": "unione-caratteri-v2+token-per-span-v1",
            "preparato": str(prep),
            "sistemi_richiesti": ordine,
            "checkpoint": str(a.checkpoint),
            "lam": a.lam,
            "prior_oracolo": bool(a.prior_oracolo),
            "semantico": bool(a.semantico),
            **({"g1": True} if a.g1 else {}),  # chiave solo con --g1: col flag spento il summary non cambia
            "finestra": a.finestra,
            "sovrapposizione": a.sovrapposizione,
            "n_domande": len(domande),
            "n_documenti": len(doc_ids),
            "n_token_corpus": n_tok,
            "n_pezzi_blocchi": len(pezzi),
            "troncatura_domande": troncatura,
            "tempi_s": tempi,
            "priorita_processo": priorita,
            "sistemi": riepiloghi,
            "errori": errori,
            "nota": NOTA,
        }

    for s in ordine:
        gruppi = None
        try:
            if s == "nostro":
                gruppi = righe_nostro(
                    torch=torch, D=D, E=E, cfg=cfg, tok=tok, corpus=corpus, ids_doc=ids_doc,
                    domande=domande, indice=indice, bmdoc=bmdoc, checkpoint=a.checkpoint, lam=a.lam,
                    finestra=a.finestra, sovrapposizione=a.sovrapposizione, riscalda=a.riscalda,
                    dev=dev, tempi=tempi, prior_oracolo=a.prior_oracolo, g1=a.g1, semantico=a.semantico,
                )
            elif s == "chunk_ibrido":
                gruppi = righe_chunk(
                    dev=dev, corpus=corpus, domande=domande, cache_dir=Path(a.cache_dir), tempi=tempi
                )
            else:
                gruppi = righe_bm25(corpus=corpus, domande=domande, indice=indice)
        except Exception as e:  # OOM o altro: si registra, si libera la memoria, si va avanti
            errori[s] = {"tipo": type(e).__name__, "messaggio": str(e)[:500]}
            print(f"sistema {s} FALLITO: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr, flush=True)
            traceback.print_exc()
        # il traceback tiene vivi i tensori: si libera solo dopo l'except
        if s != "bm25_blocchi":
            libera_gpu(torch)
        if gruppi:
            for nome, righe in gruppi.items():
                righe_per[nome] = righe
                riepiloghi[nome] = riepilogo_sistema(righe)
                print(
                    nome,
                    {
                        f"recall@{E._nome_budget(b)}": round(riepiloghi[nome][f"recall@{E._nome_budget(b)}"], 4)
                        for b in BUDGETS
                    },
                    {
                        f"ogni_span_token@{E._nome_budget(b)}": round(riepiloghi[nome][f"recall_token_ogni_span@{E._nome_budget(b)}"], 4)
                        for b in BUDGETS
                    },
                    flush=True,
                )
        scrivi(cartella, righe_per, riassunto())
        del gruppi

    scrivi(cartella, righe_per, riassunto())
    print(json.dumps({k: v for k, v in riassunto().items() if k != "sistemi"}, ensure_ascii=False, indent=1))
    print("record:", cartella, flush=True)
    return 1 if errori else 0


if __name__ == "__main__":
    raise SystemExit(main())
