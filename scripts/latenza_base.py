"""Latenza end-to-end di query della PRODUZIONE a corpus di dimensioni diverse (GPU libera, priorita' alta).

Stesso codice di ``scripts/sistema_finale.py`` (tokenizzazione, forward della domanda nel backbone a 12
layer, head.queries + prior BM25 di documento, punteggi su tutto il corpus + smoothing + picchi NMS,
BM25 a blocchi + RRF): qui cambia solo il SOTTOINSIEME di documenti dev (cache hidden w32k). Le funzioni
(``DocBM25``, ``log_softmax_prior``, ``_priorita_processo``) sono importate da ``sistema_finale``, che
non si modifica.

Per ogni dimensione: 20 domande di riscaldamento (non misurate) + 220 misurate; p50/p95/p99/media per
fase. Una seconda passata (stesse domande) scompone la fase 4 in punteggio / smoothing / picchi, solo
per capire come scala (non entra nei totali).

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/latenza_base.py [--obiettivi 0.25,0.5,1,2,3.2,0]
(obiettivo 0 = corpus intero da 5,44M token). Scrive runs/2026-11-27-latenza-base/tempi.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import statistics as stt
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from sistema_finale import DocBM25, _priorita_processo, log_softmax_prior  # noqa: E402


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    # percentile con interpolazione lineare (numpy); p95/p99 su 220 punti
    return float(np.percentile(np.asarray(s), p))


def riassunto(v: list[float]) -> dict:
    return {
        "p50": round(pct(v, 50), 2),
        "p95": round(pct(v, 95), 2),
        "p99": round(pct(v, 99), 2),
        "media": round(float(np.mean(v)), 2),
        "max": round(max(v), 2),
        "n": len(v),
    }


def scegli_documenti(manifest_docs: dict, obiettivo: int, seed: int) -> list[str]:
    """Sottoinsieme deterministico: ordine casuale a seme fisso, si aggiunge se si resta <= 1,1 x obiettivo."""
    ids = sorted(manifest_docs)
    if obiettivo <= 0:
        return ids
    rng = random.Random(seed)
    rng.shuffle(ids)
    tot, out = 0, []
    for d in ids:
        n = manifest_docs[d]["n_token"]
        if tot + n <= obiettivo * 1.1:
            out.append(d)
            tot += n
        if tot >= obiettivo * 0.97:
            break
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(RADICE / "runs/2026-11-27-latenza-base"))
    p.add_argument("--checkpoint", default=str(RADICE / "runs/2026-11-25-indexer-32k/ultimo.pt"))
    p.add_argument("--hidden-dir", default=str(RADICE / "data/hidden/qwen3.5-0.8b-L12-w32k"))
    p.add_argument("--domande", default=str(RADICE / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl"))
    p.add_argument("--cache-domande", default=str(RADICE / "data/hidden/domande-p4-dev1.pt"))
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--n", type=int, default=220)
    p.add_argument("--riscaldamento", type=int, default=20)
    p.add_argument("--obiettivi", default="0.25,0.5,1,2,3.2,0", help="milioni di token; 0 = tutto il corpus")
    p.add_argument("--seed", type=int, default=20261127)
    a = p.parse_args(argv)

    priorita = _priorita_processo()
    print("priorita' processo (letta):", priorita, flush=True)

    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.gpu_guard import rifiuta_se_strata
    from ar.indexer.head import IndexerHead
    from ar.model.backbone import Backbone
    from ar.train import data as D
    from ar.train import eval_rapida as E
    from ar.train import hidden as H
    from diagnosi_indexer import rrf

    rifiuta_se_strata("latenza_base")
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def sync():
        torch.cuda.synchronize()

    domande_tutte = D.leggi_jsonl(a.domande)
    hq_all = E.domande_in_cache(a.cache_domande, domande_tutte)
    if hq_all is None:
        raise SystemExit("cache delle domande mancante")
    passo = max(1, len(domande_tutte) // (a.n + a.riscaldamento))
    campione = domande_tutte[::passo][: a.n + a.riscaldamento]
    print("domande nel campione:", len(campione), "(riscaldamento", a.riscaldamento, ")", flush=True)

    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    tok_ = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.da_copia(
        str(RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"), device=dev, attn_impl="sdpa"
    )
    t = time.perf_counter()
    bmdoc = DocBM25(RADICE / "data" / "extracted")
    print(f"indice BM25 documenti ({len(bmdoc.docs)} doc): {time.perf_counter() - t:.1f}s", flush=True)

    manifest_docs = H.leggi_manifest(a.hidden_dir)["documenti"]
    risultati: dict = {
        "priorita_processo": priorita,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint": str(Path(a.checkpoint).relative_to(RADICE)),
        "lam": a.lam,
        "hidden_dir": str(Path(a.hidden_dir).relative_to(RADICE)),
        "n_domande_misurate": a.n,
        "n_riscaldamento": a.riscaldamento,
        "configurazioni": [],
    }

    for ob in [float(x) for x in a.obiettivi.split(",")]:
        doc_ids = scegli_documenti(manifest_docs, int(ob * 1e6), a.seed)
        corpus = E.CorpusDev.carica(a.hidden_dir, doc_ids)
        lim = corpus.limiti
        n_tok = int(lim[-1])
        print(f"\n=== obiettivo {ob}M: {len(doc_ids)} documenti, {n_tok} token ===", flush=True)
        sync()
        t0 = time.perf_counter()
        keys = E.calcola_keys(head, corpus, dev)
        sync()
        t_keys = time.perf_counter() - t0
        validi = torch.from_numpy(~corpus.esclusi).to(dev)
        lo, hi = E.indici_smoothing(lim, 15, dev)
        t0 = time.perf_counter()
        indice = E.IndiceBM25(corpus, E.pezzi_dei_blocchi(corpus))
        t_bm = time.perf_counter() - t0
        pos_dev = np.array([bmdoc.pos[d] for d in doc_ids])
        dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)

        def prior_per_token(domanda: str):
            lp = log_softmax_prior(bmdoc.punteggi(domanda))
            return torch.tensor(lp[pos_dev], dtype=torch.float32, device=dev)[dtok]

        def punteggio_head(qq, ww):
            sc = E.punteggi_token(head, qq, ww, keys)
            return E.smussa(sc, validi, lo, hi)

        T: dict[str, list[float]] = collections.defaultdict(list)
        S: dict[str, list[float]] = collections.defaultdict(list)

        def una(q, registra: bool):
            t0 = time.perf_counter()
            ids, ini = D.codifica_domanda(tok_, q["question"], D.TEMPLATE_DOMANDA, D.MAX_TOKEN_DOMANDA)
            t1 = time.perf_counter()
            x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(dev)
            h = bb.encode(x)[0]
            sync()
            t2 = time.perf_counter()
            qq, ww = head.queries(h.to(dt))
            qq, ww = qq[ini:].float(), ww[ini:].float()
            pr = prior_per_token(q["question"])
            sync()
            t3 = time.perf_counter()
            sm = punteggio_head(qq, ww)
            sig = float(sm[validi].std())
            smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * pr)
            fh = E.scegli_finestre(smp, lim, 96, 150)
            sync()
            t4 = time.perf_counter()
            fb = indice.finestre(q["question"], q["lingua"], 400)
            rrf([fh, fb])
            t5 = time.perf_counter()
            if registra:
                for k, v in (
                    ("1 tokenizzazione della domanda", t1 - t0),
                    ("2 forward della domanda nel backbone (12 layer)", t2 - t1),
                    ("3 head.queries + BM25 sui documenti + prior", t3 - t2),
                    ("4 punteggi su tutto il corpus + smoothing + picchi", t4 - t3),
                    ("5 BM25 a blocchi + RRF", t5 - t4),
                    ("TOTALE end-to-end", t5 - t0),
                ):
                    T[k].append(v * 1e3)

        def sotto_fase4(q):
            """Scomposizione della fase 4 (solo diagnostica di scala)."""
            h = hq_all[q["qid"]]
            qq, ww = head.queries(h[0].to(dev).to(dt))
            qq, ww = qq[h[1] :].float(), ww[h[1] :].float()
            pr = prior_per_token(q["question"])
            sync()
            t0 = time.perf_counter()
            sc = E.punteggi_token(head, qq, ww, keys)
            sync()
            t1 = time.perf_counter()
            sm = E.smussa(sc, validi, lo, hi)
            sig = float(sm[validi].std())
            smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * pr)
            sync()
            t2 = time.perf_counter()
            E.scegli_finestre(smp, lim, 96, 150)
            sync()
            t3 = time.perf_counter()
            for k, v in (
                ("4a punteggi head.score su tutti i token", t1 - t0),
                ("4b smoothing + prior + sigma", t2 - t1),
                ("4c picchi NMS (150)", t3 - t2),
            ):
                S[k].append(v * 1e3)

        with torch.no_grad():
            for q in campione[: a.riscaldamento]:
                una(q, False)
            for q in campione[a.riscaldamento :]:
                una(q, True)
            for q in campione[: a.riscaldamento]:
                sotto_fase4(q)
            for q in campione[a.riscaldamento :]:
                sotto_fase4(q)
        picco = torch.cuda.max_memory_allocated() / 2**20
        rec = {
            "obiettivo_Mtoken": ob,
            "n_documenti": len(doc_ids),
            "token_corpus": n_tok,
            "documenti": doc_ids,
            "elaborazione_s": {"chiavi_head_da_hidden": round(t_keys, 2), "indice_bm25_blocchi": round(t_bm, 2)},
            "query_ms": {k: riassunto(v) for k, v in T.items()},
            "fase4_sotto_ms": {k: riassunto(v[a.riscaldamento :]) for k, v in S.items()},
            "picco_vram_MiB": round(picco, 0),
            "priorita_processo_a_fine": _priorita_processo(),
        }
        risultati["configurazioni"].append(rec)
        tot = rec["query_ms"]["TOTALE end-to-end"]
        print(f"  TOTALE p50/p95/p99 = {tot['p50']}/{tot['p95']}/{tot['p99']} ms", flush=True)
        for k, v in rec["query_ms"].items():
            print(f"    {k:55s} p50 {v['p50']:7.2f}  p95 {v['p95']:7.2f}  p99 {v['p99']:7.2f}", flush=True)
        for k, v in rec["fase4_sotto_ms"].items():
            print(f"      {k:53s} p50 {v['p50']:7.2f}  p95 {v['p95']:7.2f}", flush=True)
        del keys, indice, corpus
        torch.cuda.empty_cache()
        (out / "tempi.json").write_text(json.dumps(risultati, ensure_ascii=False, indent=1), "utf-8")

    print("\nscritto", out / "tempi.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
