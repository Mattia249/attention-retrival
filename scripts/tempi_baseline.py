"""Tempi delle baseline sul dev: elaborazione una tantum e latenza di query (p50/p95).

Sistemi: ``chunk_denso`` (Qwen3-Embedding, senza reranker), ``chunk_rag`` (+ reranker formato
ufficiale sui primi 50), ``chunk_rag_ibrido`` (denso U BM25 sui chunk, RRF, reranker),
``late_chunking`` (jina-v3, classifica su tutti i pezzi), ``bm25_blocchi`` (solo ricerca).

Stesse domande di ``sistema_finale``: ``domande[::max(1, len//latenza_n)][:latenza_n]``. Come in
docs/04, le prime ``--riscaldamento`` servono da riscaldamento e NON si misurano: le domande
misurate sono ``latenza_n - riscaldamento``.

Elaborazione (una tantum, tempo a muro con sincronizzazione CUDA):
  ``chunk_embedding``     chunk + embedding, cache in una cartella temporanea NUOVA e vuota
                          (si misura il calcolo, non la cache)
  ``indice_bm25_chunk``   indice BM25 sui chunk (quello dell'ibrido)
  ``indice_bm25_blocchi`` pezzi di layout + indice BM25 (il sistema ``bm25_blocchi``)
  ``late_chunking_indice`` pezzi di layout + ``index_document`` di jina su tutti i documenti,
                          cache nuova
Il caricamento dei modelli (Qwen embedder, Qwen reranker, jina) va in ``caricamento_s`` e non
entra nei tempi di elaborazione. ``token_per_s`` = token del corpus / secondi.

Memoria video: ``torch.cuda.max_memory_allocated`` (solo la memoria allocata da PyTorch, non
quella di nvidia-smi), per blocco; ``base`` e' la memoria gia' allocata prima del blocco (i
modelli caricati restano in memoria), ``picco`` il massimo durante il blocco. Su cpu, ``null``.

Uso (GPU libera, niente Strata; priorita' alta):
  .venv/Scripts/python.exe -X utf8 scripts/tempi_baseline.py --nome tempi-baseline-p2r1 \
      [--domande <jsonl>] [--hidden-dir <dir>] [--latenza-n 220] [--riscaldamento 20] \
      [--device cuda]

Scrive ``runs/2026-11-26-<nome>/tempi.json``.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import statistics as stt
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

FORMATO = "ufficiale"  # formato del reranker (ChunkRAG, default di ar.eval.baselines.chunk_rag)


def _sync(dev: str) -> None:
    if dev.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def _cronometra(fn, dev: str):
    """``(risultato, secondi)`` con sincronizzazione prima e dopo ``fn``."""
    _sync(dev)
    t0 = time.perf_counter()
    out = fn()
    _sync(dev)
    return out, time.perf_counter() - t0


def _in_memoria(fn, dev: str, memoria: dict, nome: str):
    """Esegue ``fn`` e registra in ``memoria[nome]`` base e picco della memoria video (MiB)."""
    if not dev.startswith("cuda"):
        memoria[nome] = {"base": None, "picco": None}
        return fn()
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    memoria[nome] = {
        "base": round(base / 2**20, 1),
        "picco": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    return out


def _riassumi(righe: list[dict]) -> dict:
    """Per ogni fase: p50 e p95 in ms (p95 come in ``sistema_finale``)."""
    if not righe:
        return {}
    out = {}
    for chiave in righe[0]:
        v = sorted(r[chiave] for r in righe)
        out[chiave] = {
            "p50": round(float(stt.median(v)), 1),
            "p95": round(float(v[max(0, int(0.95 * len(v)) - 1)]), 1),
        }
    return out


def _interroga(campione: list[dict], una, riscaldamento: int) -> dict:
    """Le prime ``riscaldamento`` domande scaldano il sistema e non si misurano."""
    for q in campione[:riscaldamento]:
        una(q)
    return _riassumi([una(q) for q in campione[riscaldamento:]])


def _blocco(nome: str, una, campione, riscaldamento: int, dev: str, memoria: dict) -> dict:
    return _in_memoria(
        functools.partial(_interroga, campione, una, riscaldamento), dev, memoria, nome
    )


def _cartella_temporanea(prefisso: str, elenco: list[Path]) -> Path:
    """Cartella nuova e vuota, da cancellare alla fine."""
    d = Path(tempfile.mkdtemp(prefix=prefisso))
    elenco.append(d)
    return d


def _priorita_processo() -> str:
    """Alza la priorita' del PROPRIO processo a ALTA (Windows) e riporta quella LETTA.

    ``SetPriorityClass`` puo' fallire senza privilegi: si rilegge sempre con ``GetPriorityClass``,
    e nei tempi va il valore letto, non quello richiesto.
    """
    if os.name != "nt":
        return "non misurata (non Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        # handle come HANDLE: senza restype/argtypes ctypes tronca la pseudo-handle (-1) a int
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00000080)  # HIGH_PRIORITY_CLASS
        letta = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"non misurata ({type(e).__name__})"
    if letta == 0:
        return "non letta"
    if letta == 0x00000080:
        return "alta"
    if letta == 0x00000020:  # NORMAL_PRIORITY_CLASS
        return "normale"
    return f"altra ({letta:#x})"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nome", required=True)
    p.add_argument(
        "--domande", default=str(RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    p.add_argument("--hidden-dir", default=str(RADICE / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument("--latenza-n", type=int, default=220)
    p.add_argument("--riscaldamento", type=int, default=20)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if a.latenza_n <= a.riscaldamento:
        p.error("--latenza-n deve superare --riscaldamento")
    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print(
            "ATTENZIONE: tempi a priorita' normale. PRIORITA' LETTA: " + priorita.upper(),
            flush=True,
        )

    from ar.eval.baselines import chunk_rag as C
    from ar.eval.baselines import late_chunking as LC
    from ar.gpu_guard import rifiuta_se_strata
    from ar.train import data as D
    from ar.train import eval_rapida as E

    dev = a.device
    if dev.startswith("cuda"):
        rifiuta_se_strata("tempi_baseline")
    domande = D.leggi_jsonl(a.domande)
    doc_ids = sorted({q["doc_id"] for q in domande})
    corpus = E.CorpusDev.carica(a.hidden_dir, doc_ids)
    n_tok = corpus.n_token
    campione = domande[:: max(1, len(domande) // a.latenza_n)][: a.latenza_n]
    print(f"{len(domande)} domande, {len(doc_ids)} documenti, {n_tok} token", flush=True)

    caricamento: dict[str, float] = {}
    elaborazione: dict[str, float] = {}
    memoria: dict[str, dict] = {}
    query: dict[str, dict] = {}
    cartelle_temp: list[Path] = []
    try:
        # ---- caricamento (fuori dai tempi di elaborazione) -------------------------------------
        s = _cronometra(functools.partial(C.embedda_chunk, ["riscaldamento"], device=dev), dev)[1]
        caricamento["caricamento_qwen_embedder"] = round(s, 2)
        s = _cronometra(
            functools.partial(
                C.rerank, "riscaldamento", ["riscaldamento"], device=dev, formato_rerank=FORMATO
            ),
            dev,
        )[1]
        caricamento["caricamento_qwen_reranker"] = round(s, 2)

        # ---- elaborazione chunk: chunk + embedding (cache nuova), poi indice BM25 -----------------
        cache_chunk = _cartella_temporanea("tempi-cache-chunk-", cartelle_temp)

        def elabora_chunk():
            ch = C.costruisci_chunk(corpus, C.TOKEN_CHUNK, C.SOVRAPPOSIZIONE)
            em = C.embedda_chunk_con_cache(corpus, ch, cache_dir=cache_chunk, device=dev)
            return ch, em

        (chunks, emb), s = _in_memoria(
            functools.partial(_cronometra, elabora_chunk, dev), dev, memoria, "elaborazione_chunk"
        )
        elaborazione["chunk_embedding"] = round(s, 2)
        print(f"chunk_embedding: {len(chunks)} chunk, {s:.1f} s", flush=True)

        temp: dict[str, list[float]] = {"emb": [], "rer": []}

        def emb_domanda(domanda: str):
            t0 = time.perf_counter()
            v = C.embedda_query([domanda], device=dev)[0]
            _sync(dev)
            temp["emb"].append(time.perf_counter() - t0)
            return v

        def rerank_passaggi(domanda: str, testi: list[str], formato_rerank: str = FORMATO):
            t0 = time.perf_counter()
            r = C.rerank(domanda, testi, device=dev, formato_rerank=formato_rerank)
            _sync(dev)
            temp["rer"].append(time.perf_counter() - t0)
            return r

        sis = C.ChunkRAG(
            corpus,
            chunks,
            emb,
            embedda_query_fn=emb_domanda,
            rerank_fn=rerank_passaggi,
            device=dev,
        )
        _, s = _cronometra(lambda: sis.bm25, dev)
        elaborazione["indice_bm25_chunk"] = round(s, 2)
        print(f"indice_bm25_chunk: {s:.1f} s", flush=True)

        # ---- query chunk: denso, RAG con rerank, ibrido con rerank --------------------------------
        def misura_chunk(ibrido: bool, rerank: bool):
            def una(q: dict) -> dict:
                temp["emb"].clear()
                temp["rer"].clear()
                t0 = time.perf_counter()
                sis.classifica(
                    q["question"],
                    q["lingua"],
                    ibrido=ibrido,
                    rerank=rerank,
                    formato_rerank=FORMATO,
                )
                _sync(dev)
                tot = (time.perf_counter() - t0) * 1e3
                emb_ms = sum(temp["emb"]) * 1e3
                rer_ms = sum(temp["rer"]) * 1e3
                out = {"TOTALE": tot, "embedding della domanda": emb_ms}
                if rerank:
                    out["rerank (primi 50)"] = rer_ms
                nome_ricerca = "ricerca (denso + BM25 + RRF)" if ibrido else "ricerca (coseno)"
                out[nome_ricerca] = tot - emb_ms - rer_ms
                return out

            sis.riscalda(ibrido=ibrido, rerank=rerank, formato_rerank=FORMATO)
            return una

        query["chunk_denso"] = _blocco(
            "chunk_denso", misura_chunk(False, False), campione, a.riscaldamento, dev, memoria
        )
        query["chunk_rag"] = _blocco(
            "chunk_rag", misura_chunk(False, True), campione, a.riscaldamento, dev, memoria
        )
        query["chunk_rag_ibrido"] = _blocco(
            "chunk_rag_ibrido", misura_chunk(True, True), campione, a.riscaldamento, dev, memoria
        )
        print("query chunk misurate", flush=True)

        # ---- elaborazione BM25 sui blocchi (CPU) e query ------------------------------------------
        def elabora_bm25_blocchi():
            pz = E.pezzi_dei_blocchi(corpus)
            return pz, E.IndiceBM25(corpus, pz)

        (pezzi_bl, indice_bl), s = _cronometra(elabora_bm25_blocchi, dev)
        elaborazione["indice_bm25_blocchi"] = round(s, 2)
        n_max = max({E.BUDGET, *E.BUDGET_EXTRA}) + 5  # come E.valuta_bm25

        def una_bm25(q: dict) -> dict:
            t0 = time.perf_counter()
            indice_bl.finestre(q["question"], q["lingua"], n_max)
            ms = (time.perf_counter() - t0) * 1e3
            return {"TOTALE": ms, "ricerca (BM25 sui blocchi)": ms}

        query["bm25_blocchi"] = _blocco(
            "bm25_blocchi", una_bm25, campione, a.riscaldamento, dev, memoria
        )

        # ---- late chunking: caricamento jina (a parte), indice su tutto il corpus, query ---------
        cache_lc = _cartella_temporanea("tempi-cache-lc-", cartelle_temp)
        ((jm, tok_jina), s) = _cronometra(lambda: LC.carica_jina(dev), dev)
        caricamento["caricamento_jina"] = round(s, 2)

        def elabora_lc():
            pz = E.pezzi_dei_blocchi(corpus)
            mats, tutti = [], []
            for di in range(len(corpus.doc_ids)):
                m, pz_doc = LC.index_document(
                    di, corpus, jm, tok_jina, pezzi=pz, cache_dir=cache_lc
                )
                mats.append(m)
                tutti.extend(pz_doc)
            return np.concatenate(mats), tutti

        (matrice, pezzi_lc), s = _in_memoria(
            functools.partial(_cronometra, elabora_lc, dev),
            dev,
            memoria,
            "elaborazione_late_chunking",
        )
        elaborazione["late_chunking_indice"] = round(s, 2)
        print(f"late_chunking_indice: {len(pezzi_lc)} pezzi, {s:.1f} s", flush=True)
        valido = np.linalg.norm(matrice, axis=1) > 0

        def una_lc(q: dict) -> dict:
            t0 = time.perf_counter()
            qv = LC.embedda_query([q["question"]], jm, tok_jina)[0]
            t1 = time.perf_counter()
            LC.classifica(qv, matrice, pezzi_lc, top_k=LC.TOP_K, valido=valido)
            t2 = time.perf_counter()
            return {
                "TOTALE": (t2 - t0) * 1e3,
                "embedding della domanda (jina)": (t1 - t0) * 1e3,
                "classifica (coseno su tutti i pezzi)": (t2 - t1) * 1e3,
            }

        query["late_chunking"] = _blocco(
            "late_chunking", una_lc, campione, a.riscaldamento, dev, memoria
        )
        print("query late_chunking e bm25_blocchi misurate", flush=True)

        # ---- record -------------------------------------------------------------------------------
        tempi = {
            "nome": a.nome,
            "device": dev,
            "priorita_processo": priorita,
            "formato_rerank": FORMATO,
            "token_corpus": n_tok,
            "n_documenti": len(doc_ids),
            "n_domande": len(domande),
            "n_domande_misurate": len(campione) - a.riscaldamento,
            "riscaldamento_scartate": a.riscaldamento,
            "n_chunk": len(chunks),
            "n_pezzi_blocchi": len(pezzi_bl),
            "caricamento_s": caricamento,
            "elaborazione_s": elaborazione,
            "token_per_s": {k: round(n_tok / v, 1) for k, v in elaborazione.items() if v > 0},
            "query_ms": query,
            "memoria_video_mib": memoria,
            "nota": (
                "tempo a muro con sincronizzazione CUDA; cache di elaborazione in cartelle "
                "temporanee nuove e vuote (calcolo vero); caricamento escluso dall'elaborazione; "
                "memoria = torch.cuda.max_memory_allocated (solo PyTorch, non nvidia-smi)"
            ),
        }
        out = RADICE / "runs" / f"2026-11-26-{a.nome}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "tempi.json").write_text(json.dumps(tempi, ensure_ascii=False, indent=1), "utf-8")
        print(json.dumps(tempi, ensure_ascii=False, indent=1))
        print("record:", out / "tempi.json")
    finally:
        for c in cartelle_temp:
            shutil.rmtree(c, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
