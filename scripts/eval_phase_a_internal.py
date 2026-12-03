"""Leak-free internal Phase A calibration & validation harness on dev1 (open + anchored).

Zero peeking at external benchmarks; zero access to sealed internal test split.
Uses data/slice-interna/split.json (25 sviluppo docs vs 26 conferma docs) across two regimes:
  1. dev1_open: original 499 IT+EN PDF queries (no document title in query).
  2. dev1_anchored: same 499 queries prefixed with the document's real cover/header excerpt
     (reproducing enterprise entity-anchored long-doc retrieval / Entity-Drowning / near-duplicate
     issuer routing directly on our 5.4M-token internal PDF corpus!).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

_PAGE_MARK_RE = re.compile(r"\[\[pagina\s+\d+\]\]", re.I)

WINNER_CKPT = ROOT / "runs" / "2026-11-29-train-definitivo" / "winner_ckpt"
DEFAULT_CACHE = ROOT / "runs" / "2026-11-30-phase-a" / "dev1_cache"


def _clean_cover_header(text: str, issuer: str = "", max_chars: int = 160) -> str:
    head = _PAGE_MARK_RE.sub(" ", text[:1200])
    head = " ".join(head.split()).strip()
    if len(head) > max_chars:
        cut = head.rfind(" ", 0, max_chars)
        head = head[: cut if cut > max_chars // 2 else max_chars]
    issuer_c = (issuer or "").strip()
    if issuer_c and issuer_c.lower() not in head.lower():
        head = f"{issuer_c} — {head}" if head else issuer_c
    return head


def build_dev1_panels() -> tuple[Any, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Load dev1 corpus, layouts, open items, anchored items, and sviluppo/conferma split map."""
    import baseline_colbert as BC
    from cr.search import colbert_long as CL
    from cr.train.colbert_distill import load_split_registry
    from final_system import DocBM25, log_softmax_prior

    dev_corpus, dev_items = BC._load_dev1()
    est = ROOT / "data" / "extracted"
    dev_layouts = CL.load_doc_layouts(dev_corpus, est)
    reg = load_split_registry(ROOT / "data" / "splits" / "documents.csv")
    split_data = json.loads((ROOT / "data" / "slice-interna" / "split.json").read_text("utf-8"))
    split_map: dict[str, str] = split_data["documenti"]

    bmdoc = DocBM25(est, doc_ids=dev_corpus.doc_ids)
    pos_c = np.asarray([bmdoc.pos[d] for d in dev_corpus.doc_ids], dtype=np.int64)

    open_items: list[dict[str, Any]] = []
    anchored_items: list[dict[str, Any]] = []
    for it in dev_items:
        did = it["doc_id"]
        sub = split_map.get(did, "unknown")
        it_open = dict(it)
        it_open["subsplit"] = sub
        open_items.append(it_open)

        issuer = str(reg.get(did, {}).get("emittente", "") or "")
        hdr = _clean_cover_header(dev_corpus.texts[did], issuer=issuer, max_chars=160)
        if it["lingua"] == "it":
            q_anc = f"Considera il documento '{hdr}'; {it['question']}"
        else:
            q_anc = f"Consider the document '{hdr}'; {it['question']}"
        lp_anc = log_softmax_prior(bmdoc.scores(q_anc)[pos_c])
        it_anc = dict(it)
        it_anc["subsplit"] = sub
        it_anc["question"] = q_anc
        it_anc["lp_clean"] = lp_anc
        anchored_items.append(it_anc)

    return dev_corpus, dev_layouts, open_items, anchored_items, split_map


def ensure_cache(
    cache_dir: Path,
    dev_corpus: Any,
    dev_layouts: dict[str, Any],
    open_items: list[dict[str, Any]],
    anchored_items: list[dict[str, Any]],
    *,
    ckpt_dir: Path = WINNER_CKPT,
    rebuild: bool = False,
) -> Path:
    """Build or reuse compact 2-bit FastPlaid index + ONNX INT8 query embeddings for dev1."""
    from cr.search import colbert_long as CL

    cmp_dir = cache_dir / "plaid_compact"
    q_open_p = cache_dir / "q_open_onnx.npz"
    q_anc_p = cache_dir / "q_anchored_onnx.npz"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if rebuild or not (cmp_dir / "ar_bucket_meta.npz").is_file():
        print(f"[cache] Encoding dev1 (51 docs) with {ckpt_dir} on CUDA...", flush=True)
        enc = CL.ColBERTLongEncoder(str(ckpt_dir), device="cuda", local_files_only=True)
        store = CL.TokenDocStore.encode_corpus(
            dev_corpus, enc, window_tokens=4096, margin_tokens=256, prefix_tokens=128, layouts=dev_layouts
        )
        del enc
        gc.collect()
        torch.cuda.empty_cache()

        tmp_raw = Path(tempfile.mkdtemp(prefix="ar_dev1_raw_"))
        try:
            raw_plaid = CL.PlaidChunkFreeIndex.build(
                store,
                tmp_raw / "raw",
                bucket_tokens=192,
                nbits=2,
                kmeans_niters=4,
                build_device="cuda",
                query_device="cpu",
                low_memory=False,
            )
            raw_plaid.export_compact_serving(cmp_dir)
            raw_plaid.close()
        finally:
            del store
            gc.collect()
            shutil.rmtree(tmp_raw, ignore_errors=True)
        print(f"[cache] Saved compact FastPlaid index to {cmp_dir}", flush=True)

    if rebuild or not q_open_p.is_file() or not q_anc_p.is_file():
        print("[cache] Encoding dev1_open and dev1_anchored queries with ONNX INT8 CPU...", flush=True)
        q_enc = CL.OnnxColBERTQueryEncoder(
            str(ckpt_dir), onnx_filename="model_int8.onnx", n_threads=8, local_files_only=True
        )
        _ = q_enc.encode_query(open_items[0]["question"])
        open_map: dict[str, np.ndarray] = {}
        open_lat: list[float] = []
        for i, it in enumerate(open_items):
            t0 = time.perf_counter()
            v = q_enc.encode_query(it["question"]).numpy().astype(np.float32)
            open_lat.append((time.perf_counter() - t0) * 1000.0)
            open_map[f"q_{i}"] = v
        np.savez(q_open_p, **open_map, enc_ms=np.asarray(open_lat, dtype=np.float64))

        anc_map: dict[str, np.ndarray] = {}
        anc_lat: list[float] = []
        for i, it in enumerate(anchored_items):
            t0 = time.perf_counter()
            v = q_enc.encode_query(it["question"]).numpy().astype(np.float32)
            anc_lat.append((time.perf_counter() - t0) * 1000.0)
            anc_map[f"q_{i}"] = v
        np.savez(q_anc_p, **anc_map, enc_ms=np.asarray(anc_lat, dtype=np.float64))
        print(
            f"[cache] Cached ONNX INT8 queries: open p50={np.median(open_lat):.1f}ms, "
            f"anchored p50={np.median(anc_lat):.1f}ms",
            flush=True,
        )

    return cmp_dir


def _eval_panel(
    name: str,
    plaid: Any,
    dev_corpus: Any,
    dev_layouts: dict[str, Any],
    items: list[dict[str, Any]],
    q_embs: list[torch.Tensor],
    enc_ms: np.ndarray,
    *,
    lp_list: list[np.ndarray],
    search_kwargs: dict[str, Any],
    lexical_index: Any = None,
    subsplit_filter: str | None = None,
) -> dict[str, Any]:
    import baseline_colbert as BC
    from cr.search import colbert_long as CL

    doc_lens = np.diff(dev_corpus.bounds)
    idxs = [
        i
        for i, it in enumerate(items)
        if subsplit_filter is None or it["subsplit"] == subsplit_filter
    ]

    # Warmup
    w_kw = dict(search_kwargs)
    if lexical_index is not None:
        w_kw["lexical_hits"] = lexical_index.search(items[idxs[0]]["question"], top_k=64)
    _ = plaid.search(q_embs[idxs[0]], lp=lp_list[idxs[0]], layouts=dev_layouts, attach_table_headers=False, **w_kw)

    recs: list[dict[str, Any]] = []
    search_ms: list[float] = []
    total_ms: list[float] = []
    miss_first5_r1 = 0
    miss_after5_total = 0
    doc_at_1 = 0

    for i in idxs:
        it = items[i]
        t0 = time.perf_counter()
        kw = dict(search_kwargs)
        if lexical_index is not None:
            kw["lexical_hits"] = lexical_index.search(it["question"], top_k=64)
        wins_raw = plaid.search(
            q_embs[i],
            lp=lp_list[i],
            layouts=dev_layouts,
            attach_table_headers=False,
            **kw,
        )
        wins = CL._attach_table_headers(wins_raw, dev_corpus, dev_layouts)
        dt = (time.perf_counter() - t0) * 1000.0
        search_ms.append(dt)
        total_ms.append(dt + float(enc_ms[i]))

        ev = BC._eval_window_list(wins, dev_corpus, it)
        from cr.train import fast_eval as E

        c12k = E.token_span_coverages(E.apply_budget(wins, 12288), dev_corpus, it["di"], it["spans"])
        ev["primo_12k"] = float(c12k[0] >= 0.5)
        if wins and wins[0][0] == it["di"]:
            doc_at_1 += 1
        # Track Entity-Drowning diagnostic: gold after first 5% of doc, miss at 2K, rank-1 in first 5%
        di = it["di"]
        d_s = int(dev_corpus.bounds[di])
        d_len = max(1, int(doc_lens[di]))
        gold_spans = it["spans"]
        if gold_spans:
            g_pos = (int(gold_spans[0][0]) - d_s) / d_len
            if g_pos > 0.05 and ev["primo_2k"] < 0.5:
                miss_after5_total += 1
                if wins and wins[0][0] == di and ((wins[0][1] - d_s) / d_len) <= 0.05:
                    miss_first5_r1 += 1

        recs.append(
            {
                "qid": it["qid"],
                "doc_id": it["doc_id"],
                "lingua": it["lingua"],
                "type": it["type"],
                "gruppo": it["gruppo"],
                "subsplit": it["subsplit"],
                "is_long": bool(d_len >= 50000),
                **ev,
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, float]:
        if not subset:
            return {}
        return {
            "n": len(subset),
            "2k": round(float(np.mean([r["primo_2k"] for r in subset])) * 100.0, 2),
            "4k": round(float(np.mean([r["primo_4k"] for r in subset])) * 100.0, 2),
            "12k": round(float(np.mean([r["primo_12k"] for r in subset])) * 100.0, 2),
            "p128": round(float(np.mean([r["pool128"] for r in subset])) * 100.0, 2),
        }

    out = {
        "name": name,
        "all": _agg(recs),
        "sviluppo": _agg([r for r in recs if r["subsplit"] == "sviluppo"]),
        "conferma": _agg([r for r in recs if r["subsplit"] == "conferma"]),
        "it": _agg([r for r in recs if (r.get("lang") or r["lingua"]) == "it"]),
        "en": _agg([r for r in recs if (r.get("lang") or r["lingua"]) == "en"]),
        "puntuale": _agg([r for r in recs if r["type"] == "puntuale"]),
        "tabella": _agg([r for r in recs if r["type"] == "tabella"]),
        "long50k": _agg([r for r in recs if r["is_long"]]),
        "doc_at_1": round(doc_at_1 / max(1, len(recs)) * 100.0, 2),
        "drowning_r1_first5_on_miss": round(miss_first5_r1 / max(1, miss_after5_total) * 100.0, 2),
        "miss_after5_count": miss_after5_total,
        "search_p50_ms": round(float(np.median(search_ms)), 1),
        "total_p50_ms": round(float(np.median(total_ms)), 1),
        "total_p95_ms": round(float(np.percentile(total_ms, 95)), 1),
    }
    return out


def _mode_spec(mode: str) -> tuple[bool, bool, Any]:
    """Return (use_bm25f, use_lexical, phase_a_cfg_or_None) for a named ablation mode."""
    from cr.search.submodular_decoder import PhaseAConfig

    if mode == "baseline":
        return False, False, None
    if mode == "p1":
        return (
            False,
            False,
            PhaseAConfig(
                alpha_cond=0.0,
                gamma_hdr=0.0,
                use_submodular=False,
                use_boundary_snap=False,
                w_lex=0.0,
                lex_inject_k=0,
            ),
        )
    if mode == "p1_p2":
        return (
            True,
            False,
            PhaseAConfig(
                alpha_cond=0.0,
                gamma_hdr=0.0,
                use_submodular=False,
                use_boundary_snap=False,
                w_lex=0.0,
                lex_inject_k=0,
            ),
        )
    if mode == "p1_p2_p3a":
        return (
            True,
            False,
            PhaseAConfig(
                alpha_cond=0.80,
                gamma_hdr=0.90,
                hdr_weight_floor=0.05,
                hdr_power=2.0,
                use_submodular=False,
                use_boundary_snap=False,
                w_lex=0.0,
                lex_inject_k=0,
            ),
        )
    if mode == "p1_p2_p3":
        return (
            True,
            False,
            PhaseAConfig(
                alpha_cond=0.80,
                gamma_hdr=0.90,
                hdr_weight_floor=0.05,
                hdr_power=2.0,
                use_submodular=True,
                gamma_sub=1.0,
                len_penalty=0.10,
                use_boundary_snap=False,
                w_lex=0.0,
                lex_inject_k=0,
            ),
        )
    if mode == "p1_p2_p3_p4":
        return (
            True,
            False,
            PhaseAConfig(
                alpha_cond=0.80,
                gamma_hdr=0.90,
                hdr_weight_floor=0.05,
                hdr_power=2.0,
                use_submodular=True,
                gamma_sub=1.0,
                len_penalty=0.10,
                use_boundary_snap=True,
                w_lex=0.0,
                lex_inject_k=0,
            ),
        )
    if mode == "p1_p2_p3_p4_lex":
        return (
            True,
            True,
            PhaseAConfig(
                alpha_cond=0.80,
                gamma_hdr=0.90,
                hdr_weight_floor=0.05,
                hdr_power=2.0,
                use_submodular=True,
                gamma_sub=1.0,
                len_penalty=0.10,
                use_boundary_snap=True,
                w_lex=0.30,
                lex_inject_k=32,
            ),
        )
    if mode == "lex_w000":
        return (
            True,
            True,
            PhaseAConfig(w_lex=0.0, lex_inject_k=32, fast_plaid_zgap_thr=3.0),
        )
    if mode == "lex_w025":
        return (
            True,
            True,
            PhaseAConfig(w_lex=0.25, lex_inject_k=32, fast_plaid_zgap_thr=3.0),
        )
    if mode == "lex_w040":
        return (
            True,
            True,
            PhaseAConfig(w_lex=0.40, lex_inject_k=32, fast_plaid_zgap_thr=3.0),
        )
    if mode == "lex_w025_a090":
        return (
            True,
            True,
            PhaseAConfig(alpha_cond=0.90, w_lex=0.25, lex_inject_k=32, fast_plaid_zgap_thr=3.0),
        )
    if mode == "lex_w025_g150":
        return (
            True,
            True,
            PhaseAConfig(gamma_sub=1.5, w_lex=0.25, lex_inject_k=32, fast_plaid_zgap_thr=3.0),
        )
    if mode == "lex_w025_nofast":
        return (
            True,
            True,
            PhaseAConfig(w_lex=0.25, lex_inject_k=32, fast_plaid_zgap_thr=999.0, low_entropy_thr=0.0),
        )
    if mode == "lex_w035_nofast":
        return (
            True,
            True,
            PhaseAConfig(w_lex=0.35, lex_inject_k=32, len_penalty=0.10, fast_plaid_zgap_thr=999.0, low_entropy_thr=0.0),
        )
    if mode == "lex_w035_lp025_nofast":
        return (
            True,
            True,
            PhaseAConfig(w_lex=0.35, lex_inject_k=32, len_penalty=0.25, fast_plaid_zgap_thr=999.0, low_entropy_thr=0.0),
        )
    if mode == "phase_a_locked":
        return True, True, PhaseAConfig()
    if mode == "phase_a_final":
        return (
            True,
            True,
            PhaseAConfig(
                w_lex=0.35,
                lex_inject_k=32,
                alpha_cond=0.80,
                gamma_hdr=0.90,
                hdr_weight_floor=0.05,
                hdr_power=2.0,
                gamma_sub=1.0,
                len_penalty=0.25,
                fast_plaid_zgap_thr=999.0,
                low_entropy_thr=0.0,
            ),
        )
    raise ValueError(f"Unknown mode: {mode}")


def main(argv: list[str] | None = None) -> int:
    from cr.search import colbert_long as CL
    from cr.search.doc_router import ContextualPassageBM25, DocRouterBM25F

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--modes", type=str, default="baseline", help="Comma-separated modes")
    p.add_argument("--subsplit", type=str, default=None, choices=[None, "sviluppo", "conferma"])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    torch.set_num_threads(8)
    dev_corpus, dev_layouts, open_items, anchored_items, _ = build_dev1_panels()
    cmp_dir = ensure_cache(
        args.cache_dir,
        dev_corpus,
        dev_layouts,
        open_items,
        anchored_items,
        rebuild=args.rebuild_cache,
    )

    qo_z = np.load(args.cache_dir / "q_open_onnx.npz")
    qa_z = np.load(args.cache_dir / "q_anchored_onnx.npz")
    q_open = [torch.from_numpy(qo_z[f"q_{i}"]) for i in range(len(open_items))]
    q_anc = [torch.from_numpy(qa_z[f"q_{i}"]) for i in range(len(anchored_items))]
    enc_open_ms = qo_z["enc_ms"]
    enc_anc_ms = qa_z["enc_ms"]

    need_bm25f = any(_mode_spec(m)[0] for m in modes)
    need_lex = any(_mode_spec(m)[1] for m in modes)

    lp_open_legacy = [it["lp_clean"] for it in open_items]
    lp_anc_legacy = [it["lp_clean"] for it in anchored_items]

    lp_open_bm25f = lp_open_legacy
    lp_anc_bm25f = lp_anc_legacy
    if need_bm25f:
        t0 = time.perf_counter()
        router = DocRouterBM25F.from_corpus(dev_corpus, layouts=dev_layouts)
        lp_open_bm25f = [router.log_prior(it["question"]) for it in open_items]
        lp_anc_bm25f = [router.log_prior(it["question"]) for it in anchored_items]
        print(f"[router] Built DocRouterBM25F + scored 998 queries in {time.perf_counter()-t0:.2f}s", flush=True)

    lex_idx = None
    if need_lex:
        t0 = time.perf_counter()
        lex_idx = ContextualPassageBM25(
            dev_corpus, layouts=dev_layouts, chunk_tokens=256, overlap=64, doc_ctx_chars=240
        )
        print(f"[lex] Built ContextualPassageBM25 ({len(lex_idx.chunks)} chunks) in {time.perf_counter()-t0:.2f}s", flush=True)

    plaid = CL.PlaidChunkFreeIndex.load(cmp_dir, dev_corpus, device="cpu", low_memory=False)
    all_reports: dict[str, Any] = {}
    try:
        for mode in modes:
            use_bm25f, use_lex, pa_cfg = _mode_spec(mode)
            kw = dict(
                lam=0.5,
                multiscale=True,
                refine_sliding=True,
                refine_buckets=80,
                expand_margin=96,
                n_full_scores=1024,
                prior_probe_docs=8,
                prior_probe_k=24,
                phase_a_cfg=pa_cfg,
            )
            res_open = _eval_panel(
                f"{mode}_open",
                plaid,
                dev_corpus,
                dev_layouts,
                open_items,
                q_open,
                enc_open_ms,
                lp_list=lp_open_bm25f if use_bm25f else lp_open_legacy,
                search_kwargs=kw,
                lexical_index=lex_idx if use_lex else None,
                subsplit_filter=args.subsplit,
            )
            res_anc = _eval_panel(
                f"{mode}_anchored",
                plaid,
                dev_corpus,
                dev_layouts,
                anchored_items,
                q_anc,
                enc_anc_ms,
                lp_list=lp_anc_bm25f if use_bm25f else lp_anc_legacy,
                search_kwargs=kw,
                lexical_index=lex_idx if use_lex else None,
                subsplit_filter=args.subsplit,
            )
            all_reports[mode] = {"open": res_open, "anchored": res_anc}
            for k in ("open", "anchored"):
                r = all_reports[mode][k]
                print(
                    f"[{r['name']:24s}] 2K={r['all']['2k']:5.2f} 4K={r['all']['4k']:5.2f} 12K={r['all']['12k']:5.2f} p128={r['all']['p128']:5.2f} | "
                    f"long50k={r['long50k'].get('2k', 0):5.2f} | doc@1={r['doc_at_1']:5.1f}% drownR1={r['drowning_r1_first5_on_miss']:5.1f}% | "
                    f"p50={r['total_p50_ms']:5.1f}ms",
                    flush=True,
                )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    finally:
        plaid.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
