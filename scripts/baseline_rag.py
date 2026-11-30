"""Baseline G3 sul dev: RAG a chunk (+ reranker, + variante ibrida) e late chunking (jina-v3).

Stessa metrica e stesso conteggio dei token di ``diagnosi_indexer`` (copertura dello span oro >= 50%
entro il budget, token Qwen3.5), cosi' ``per_question.jsonl`` si confronta domanda per domanda con
head, RRF e prior (bootstrap appaiato, docs/04).

Uso (GPU libera, niente Strata; priorita' alta):
  .venv/Scripts/python.exe -X utf8 scripts/baseline_rag.py --nome baseline-p2r1 \
      [--domande <jsonl>] [--sistemi chunk_denso chunk_rag chunk_rag_ibrido late_chunking] \
      [--max-domande 50] [--formato-rerank ufficiale|v12]

Sistemi: ``chunk_denso`` (Qwen3-Embedding, senza reranker), ``chunk_rag`` (+ Qwen3-Reranker sui primi 50),
``chunk_rag_ibrido`` (pool = denso U BM25 sui chunk, RRF, poi reranker), ``late_chunking`` (jina-v3,
pooling per blocco di layout). Cerca su TUTTO il corpus dev, senza routing per documento.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

SISTEMI = ("chunk_denso", "chunk_rag", "chunk_rag_ibrido", "late_chunking")
BUDGETS = (1024, 2048, 4096, 8192, 12288)


def riepilogo(righe: list[dict]) -> dict:
    from ar.train import eval_rapida as E

    chiavi = [f"recall@{E._nome_budget(b)}" for b in BUDGETS]
    out = {"n": len(righe), **{c: float(np.mean([r[c] for r in righe])) for c in chiavi}}
    for tipo in sorted({r["type"] for r in righe}):
        sel = [r for r in righe if r["type"] == tipo]
        out[f"tipo={tipo}"] = {
            "n": len(sel),
            "recall@2K": float(np.mean([r["recall@2K"] for r in sel])),
            "recall@12K": float(np.mean([r["recall@12K"] for r in sel])),
        }
    out["latenza_ms_p50"] = float(np.median([r["latenza_ms"] for r in righe]))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nome", required=True)
    p.add_argument("--hidden-dir", default=str(RADICE / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument(
        "--domande", default=str(RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    p.add_argument("--sistemi", nargs="*", default=list(SISTEMI), choices=SISTEMI)
    p.add_argument("--cache-dir", default=str(RADICE / "data/baselines_cache"))
    p.add_argument("--max-domande", type=int, default=0, help="solo le prime N (prova)")
    p.add_argument("--formato-rerank", default="ufficiale", choices=("ufficiale", "v12"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    import torch

    from ar.eval.baselines import chunk_rag as C
    from ar.eval.baselines import late_chunking as LC
    from ar.gpu_guard import rifiuta_se_strata
    from ar.train import data as D
    from ar.train import eval_rapida as E

    if a.device.startswith("cuda"):
        rifiuta_se_strata("baseline_rag")
    domande = D.leggi_jsonl(a.domande)
    if a.max_domande:
        domande = domande[: a.max_domande]
    doc_ids = sorted({q["doc_id"] for q in domande})
    corpus = E.CorpusDev.carica(a.hidden_dir, doc_ids)
    out_dir = RADICE / "runs" / f"2026-11-26-{a.nome}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache_dir)
    print(f"{len(domande)} domande, {len(doc_ids)} documenti, {corpus.n_token} token", flush=True)

    tutte: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    if any(s.startswith("chunk") for s in a.sistemi):
        chunks = C.costruisci_chunk(corpus, 512, 64)
        emb = C.embedda_chunk_con_cache(corpus, chunks, cache_dir=cache, device=a.device)
        print(f"chunk: {len(chunks)}, embedding pronti ({time.perf_counter() - t0:.0f} s)", flush=True)
        sis = C.ChunkRAG(corpus, chunks, emb, device=a.device)
        cfg = {
            "chunk_denso": dict(ibrido=False, rerank=False),
            "chunk_rag": dict(ibrido=False, rerank=True),
            "chunk_rag_ibrido": dict(ibrido=True, rerank=True),
        }
        for nome in a.sistemi:
            if nome not in cfg:
                continue
            r = C.valuta_chunk_rag(
                corpus, domande, sis, nome=nome, formato_rerank=a.formato_rerank, **cfg[nome]
            )
            tutte[nome] = r
            print(nome, {k: round(v, 3) for k, v in riepilogo(r).items() if k.startswith("recall@")}, flush=True)
        del sis
        torch.cuda.empty_cache()
    if "late_chunking" in a.sistemi:
        modello, tok = LC.carica_jina(a.device)
        r = LC.valuta_late_chunking(
            corpus, domande, "late_chunking", modello=modello, tokenizer=tok, cache_dir=cache
        )
        tutte["late_chunking"] = r
        print(
            "late_chunking",
            {k: round(v, 3) for k, v in riepilogo(r).items() if k.startswith("recall@")},
            "indice", r[0].get("secondi_indice_corpus") if r else None, "s",
            flush=True,
        )
        del modello
        torch.cuda.empty_cache()

    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for righe in tutte.values():
            for r in righe:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {
        "n_domande": len(domande),
        "domande": str(a.domande),
        "formato_rerank": a.formato_rerank,
        "sistemi": {k: riepilogo(v) for k, v in tutte.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), "utf-8")
    print("record:", out_dir, f"({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
