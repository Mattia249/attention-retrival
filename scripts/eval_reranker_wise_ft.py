"""Leak-free WiSE-FT sweep, ONNX INT8 export, and S1+S2 calibration on dev1 tuning -> confirmation splits.

Zero external peeking; zero access to sealed internal test split.
  1. Caches Phase A top-48 candidate pools for dev1 (open + anchored).
  2. Sweeps WiSE-FT alpha in {0.0, 0.25, 0.50, 0.75, 1.0} for epoch_1 and epoch_2 on:
     - dev1 tuning split [open] (249 q)
     - dev1 tuning split [anchored] (249 q)
     - ood_canary.json (mldr_it_dev, mldr_en_dev, tatqa_dev MRR@10)
  3. Exports winning checkpoint to ``winner_reranker_ckpt/`` (safetensors + model.onnx + model_int8.onnx).
  4. Calibrates RerankerFusionConfig (top_k, s1_weight) strictly on dev1 tuning split, then runs
     ONE untouched validation on dev1 confirmation split (26 unseen docs) + real ONNX INT8 CPU latency timing.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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


def _build_or_load_dev1_pools(
    cache_path: Path,
    dev_corpus: Any,
    dev_layouts: dict[str, Any],
    open_items: list[dict[str, Any]],
    anchored_items: list[dict[str, Any]],
) -> dict[str, list[list[list[int]]]]:
    if cache_path.is_file():
        return json.loads(cache_path.read_text("utf-8"))

    import eval_phase_a_internal as E_INT
    from cr.search import colbert_long as CL
    from cr.search.doc_router import ContextualPassageBM25, DocRouterBM25F
    from cr.search.submodular_decoder import PhaseAConfig

    print("[pools] Building dev1 Phase A top-64 pools (499 open + 499 anchored)...", flush=True)
    torch.set_num_threads(8)
    qo_z = np.load(E_INT.DEFAULT_CACHE / "q_open_onnx.npz")
    qa_z = np.load(E_INT.DEFAULT_CACHE / "q_anchored_onnx.npz")
    q_open = [torch.from_numpy(qo_z[f"q_{i}"]) for i in range(len(open_items))]
    q_anc = [torch.from_numpy(qa_z[f"q_{i}"]) for i in range(len(anchored_items))]

    router = DocRouterBM25F.from_corpus(dev_corpus, layouts=dev_layouts)
    lex_idx = ContextualPassageBM25(
        dev_corpus, layouts=dev_layouts, chunk_tokens=256, overlap=64, doc_ctx_chars=240
    )
    plaid = CL.PlaidChunkFreeIndex.load(
        E_INT.DEFAULT_CACHE / "plaid_compact", dev_corpus, device="cpu", low_memory=False
    )
    pa_cfg = PhaseAConfig()
    out: dict[str, list[list[list[int]]]] = {"open": [], "anchored": []}
    try:
        for panel, items, q_embs in [("open", open_items, q_open), ("anchored", anchored_items, q_anc)]:
            for i, it in enumerate(items):
                wins = plaid.search(
                    q_embs[i],
                    lp=router.log_prior(it["question"]),
                    lam=0.5,
                    multiscale=True,
                    refine_sliding=True,
                    refine_buckets=80,
                    expand_margin=96,
                    n_full_scores=1024,
                    layouts=dev_layouts,
                    attach_table_headers=False,
                    phase_a_cfg=pa_cfg,
                    lexical_hits=lex_idx.search(it["question"], top_k=64),
                )
                out[panel].append([[int(d), int(a), int(b)] for d, a, b in wins[:64]])
    finally:
        plaid.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"[pools] Cached dev1 Phase A pools to {cache_path}", flush=True)
    return out


def _eval_canary_mrr(scorer: Any, canary_data: dict[str, Any], *, max_q_per_set: int = 120) -> dict[str, float]:
    """Evaluate reranker MRR@10 on OOD canary (positives vs hard negatives, <= 16 cands/q)."""
    sets = canary_data.get("sets", {})
    res: dict[str, float] = {}
    for sname, sobj in sets.items():
        docs_map = sobj.get("docs", {})
        qs = sobj.get("queries", [])[:max_q_per_set]
        rrs: list[float] = []
        for qr in qs:
            qt = str(qr["query"])
            pos_ids = [str(x) for x in qr.get("pos_doc_ids", []) if str(x) in docs_map]
            neg_ids = [str(x) for x in qr.get("hard_neg_doc_ids", []) if str(x) in docs_map]
            if not pos_ids or not neg_ids:
                continue
            cand_ids = pos_ids[:2] + neg_ids[:14]
            pos_set = set(pos_ids)
            passages = [docs_map[cid][:1600] for cid in cand_ids]
            scs = scorer.score(qt, passages, max_length=320)
            ord_i = np.argsort(-scs, kind="stable")
            rr = 0.0
            for rk, idx in enumerate(ord_i[:10].tolist(), 1):
                if cand_ids[idx] in pos_set:
                    rr = 1.0 / rk
                    break
            rrs.append(rr)
        if rrs:
            res[sname] = round(float(np.mean(rrs)) * 100.0, 2)
    res["macro"] = round(float(np.mean(list(res.values()))), 2) if res else 0.0
    return res


def _score_panel_logits(
    scorer: Any,
    items: list[dict[str, Any]],
    pools: list[list[list[int]]],
    idxs: list[int],
    corpus: Any,
    layouts: dict[str, Any],
    doc_headers: list[str],
    *,
    top_k: int = 48,
    max_length: int = 320,
) -> list[np.ndarray]:
    from cr.search import colbert_long as CL

    all_logits: list[np.ndarray] = []
    for i in idxs:
        it = items[i]
        top_w = [tuple(w) for w in pools[i][:top_k]]
        passages = []
        for d, a, b in top_w:
            body = CL.passage_text_for_reranker(corpus, (d, a, b), layouts=layouts, include_doc_title=False)
            passages.append(f"[Document: {doc_headers[d]}]\n{body}" if doc_headers[d] else body)
        all_logits.append(scorer.score(it["question"], passages, max_length=max_length))
    return all_logits


def _eval_from_precomputed_logits(
    logits_list: list[np.ndarray],
    items: list[dict[str, Any]],
    pools: list[list[list[int]]],
    idxs: list[int],
    corpus: Any,
    layouts: dict[str, Any],
    *,
    top_k: int = 32,
    s1_weight: float = 0.50,
    s1_rank_scale: float = 10.0,
    overlap_defer_frac: float = 0.70,
    len_penalty: float = 0.05,
) -> dict[str, float]:
    import baseline_colbert as BC
    from cr.search import colbert_long as CL
    from cr.search.reranker_cpu import _overlap_aware_order_2k
    from cr.search.submodular_decoder import robust_zscore

    r2k, r4k, doc1 = [], [], []
    for pos, i in enumerate(idxs):
        it = items[i]
        cand = [tuple(w) for w in pools[i]]
        k = min(top_k, len(cand))
        top_w = cand[:k]
        rest_w = cand[k:]
        s2 = np.asarray(logits_list[pos][:k], dtype=np.float64)
        z_s2 = robust_zscore(s2)
        if s1_weight != 0.0:
            ranks = np.arange(k, dtype=np.float64)
            z_s1 = robust_zscore(1.0 / (1.0 + ranks / max(s1_rank_scale, 1.0)))
            fused = z_s2 + float(s1_weight) * z_s1
        else:
            fused = z_s2

        if overlap_defer_frac < 1.0:
            ord_top = _overlap_aware_order_2k(
                top_w,
                fused,
                budget_tokens=2048,
                overlap_defer_frac=overlap_defer_frac,
                len_penalty=len_penalty,
            )
        else:
            ord_top = [top_w[j] for j in np.argsort(-fused, kind="stable").tolist()]

        wins = CL._attach_table_headers(ord_top + rest_w, corpus, layouts)
        ev = BC._eval_window_list(wins, corpus, it)
        r2k.append(ev["primo_2k"])
        r4k.append(ev["primo_4k"])
        doc1.append(1.0 if (wins and wins[0][0] == int(it["di"])) else 0.0)
    return {
        "2k": round(float(np.mean(r2k)) * 100.0, 2),
        "4k": round(float(np.mean(r4k)) * 100.0, 2),
        "doc1": round(float(np.mean(doc1)) * 100.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    import eval_phase_a_internal as E_INT
    from cr.search.reranker_cpu import (
        OnnxCrossEncoderReranker,
        RerankerFusionConfig,
        TorchCrossEncoderReranker,
        build_doc_headers_cache,
        rerank_candidates_fused,
    )
    from cr.train.reranker_distill import export_reranker_onnx_int8, export_wise_ft_reranker

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "2026-11-30-train-reranker-cpu")
    p.add_argument("--base-model", type=str, default="Horizon-Labs/multilingual-reranker-small")
    p.add_argument("--alphas", type=str, default="0.25,0.5,0.75,1.0")
    args = p.parse_args(argv)

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    dev_corpus, dev_layouts, open_items, anchored_items, _ = E_INT.build_dev1_panels()
    doc_headers = build_doc_headers_cache(dev_corpus, max_chars=240)
    pools = _build_or_load_dev1_pools(
        args.run_dir / "dev1_phase_a_pools.json",
        dev_corpus,
        dev_layouts,
        open_items,
        anchored_items,
    )
    canary = json.loads((ROOT / "data" / "training_colbert" / "ood_canary.json").read_text("utf-8"))

    tune_idx = [i for i, it in enumerate(open_items) if it["subsplit"] == "sviluppo"]
    confirm_idx = [i for i, it in enumerate(open_items) if it["subsplit"] == "conferma"]
    all_idx = list(range(len(open_items)))

    # Evaluate base (alpha=0.0) + epoch_1 & epoch_2 WiSE-FT sweep strictly on dev1 tuning split + canary
    candidates_to_eval: list[tuple[str, Path | None, float]] = [("base_a0.0", None, 0.0)]
    for ep in (1, 2):
        ad_p = args.run_dir / f"adapter_epoch_{ep}.pt"
        if ad_p.is_file():
            for a in alphas:
                candidates_to_eval.append((f"ep{ep}_a{a:g}", ad_p, a))

    sweep_rows: list[dict[str, Any]] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="cr_rr_wise_"))
    try:
        for tag, ad_p, a_val in candidates_to_eval:
            ckpt_p = tmp_root / tag
            export_wise_ft_reranker(args.base_model, ad_p, a_val, ckpt_p, local_files_only=True)
            scorer = TorchCrossEncoderReranker(ckpt_p, device="cuda", batch_size=64, local_files_only=True)

            lg_open = _score_panel_logits(scorer, open_items, pools["open"], tune_idx, dev_corpus, dev_layouts, doc_headers, top_k=32)
            lg_anc = _score_panel_logits(scorer, anchored_items, pools["anchored"], tune_idx, dev_corpus, dev_layouts, doc_headers, top_k=32)
            can_mrr = _eval_canary_mrr(scorer, canary, max_q_per_set=120)

            ev_open_p = _eval_from_precomputed_logits(lg_open, open_items, pools["open"], tune_idx, dev_corpus, dev_layouts, top_k=32, s1_weight=0.0)
            ev_open_f = _eval_from_precomputed_logits(lg_open, open_items, pools["open"], tune_idx, dev_corpus, dev_layouts, top_k=32, s1_weight=0.5)
            ev_anc_p = _eval_from_precomputed_logits(lg_anc, anchored_items, pools["anchored"], tune_idx, dev_corpus, dev_layouts, top_k=32, s1_weight=0.0)
            ev_anc_f = _eval_from_precomputed_logits(lg_anc, anchored_items, pools["anchored"], tune_idx, dev_corpus, dev_layouts, top_k=32, s1_weight=0.5)

            # Composite selection score (strictly internal dev1 tuning split + OOD canary)
            comp = 0.40 * ev_open_f["2k"] + 0.40 * ev_anc_f["2k"] + 0.20 * can_mrr["macro"]
            row = {
                "tag": tag,
                "adapter": str(ad_p) if ad_p else None,
                "alpha": a_val,
                "tune_open_pure": ev_open_p,
                "tune_open_fused05": ev_open_f,
                "tune_anc_pure": ev_anc_p,
                "tune_anc_fused05": ev_anc_f,
                "canary_mrr10": can_mrr,
                "composite": round(comp, 3),
            }
            sweep_rows.append(row)
            print(
                f"  [{tag:10s}] tune_open: pure={ev_open_p['2k']:5.2f} f05={ev_open_f['2k']:5.2f} | "
                f"tune_anc: pure={ev_anc_p['2k']:5.2f} f05={ev_anc_f['2k']:5.2f} | "
                f"canary={can_mrr['macro']:5.2f} | comp={comp:.3f}",
                flush=True,
            )
            del scorer
            gc.collect()
            torch.cuda.empty_cache()
            shutil.rmtree(ckpt_p, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Pick winner strictly by composite score on dev1 tuning split + OOD canary
    winner = max(sweep_rows, key=lambda r: r["composite"])
    print(f"\n[WINNER] {winner['tag']} (composite={winner['composite']:.3f})", flush=True)

    # Materialize permanent winner_reranker_ckpt + ONNX fp32 & INT8
    win_dir = args.run_dir / "winner_reranker_ckpt"
    if win_dir.exists():
        shutil.rmtree(win_dir)
    export_wise_ft_reranker(
        args.base_model,
        Path(winner["adapter"]) if winner["adapter"] else None,
        float(winner["alpha"]),
        win_dir,
        local_files_only=True,
    )
    print(f"[export] Exporting winner checkpoint to ONNX fp32 + INT8 in {win_dir}...", flush=True)
    _, int8_p, onnx_check = export_reranker_onnx_int8(win_dir, per_channel=True)
    print(f"[export] ONNX check: {json.dumps(onnx_check)}", flush=True)

    # Calibrate RerankerFusionConfig (top_k, s1_weight, overlap_defer) strictly on dev1 tuning split!
    scorer = TorchCrossEncoderReranker(win_dir, device="cuda", batch_size=64, local_files_only=True)
    lg_open_all = _score_panel_logits(scorer, open_items, pools["open"], all_idx, dev_corpus, dev_layouts, doc_headers, top_k=48)
    lg_anc_all = _score_panel_logits(scorer, anchored_items, pools["anchored"], all_idx, dev_corpus, dev_layouts, doc_headers, top_k=48)
    del scorer
    gc.collect()
    torch.cuda.empty_cache()

    logits_open_tune = [lg_open_all[i] for i in tune_idx]
    logits_anc_tune = [lg_anc_all[i] for i in tune_idx]
    logits_open_confirm = [lg_open_all[i] for i in confirm_idx]
    logits_anc_confirm = [lg_anc_all[i] for i in confirm_idx]

    calib_rows: list[dict[str, Any]] = []
    for top_k in (24, 32, 48):
        for s1_w in (0.0, 0.25, 0.45, 0.65, 0.90):
            ev_o = _eval_from_precomputed_logits(
                logits_open_tune, open_items, pools["open"], tune_idx, dev_corpus, dev_layouts, top_k=top_k, s1_weight=s1_w
            )
            ev_a = _eval_from_precomputed_logits(
                logits_anc_tune, anchored_items, pools["anchored"], tune_idx, dev_corpus, dev_layouts, top_k=top_k, s1_weight=s1_w
            )
            # Prioritize zero-regression on open + strong lift on anchored (50/50 harmonic-like balance)
            score_c = 0.55 * ev_o["2k"] + 0.45 * ev_a["2k"]
            calib_rows.append({"top_k": top_k, "s1_weight": s1_w, "tune_open": ev_o, "tune_anc": ev_a, "score": round(score_c, 3)})
            print(f"  [calib k={top_k:2d} w={s1_w:.2f}] tune_open={ev_o['2k']:5.2f} (doc1={ev_o['doc1']:4.1f}) | tune_anc={ev_a['2k']:5.2f} | score={score_c:.3f}", flush=True)

    best_cal = max(calib_rows, key=lambda r: r["score"])
    locked_k = int(best_cal["top_k"])
    locked_w = float(best_cal["s1_weight"])
    print(f"\n[LOCKED FUSION] top_k={locked_k}, s1_weight={locked_w}", flush=True)

    # ONE untouched validation on dev1 confirmation split (26 unseen docs) & full dev1
    confirm_open = _eval_from_precomputed_logits(logits_open_confirm, open_items, pools["open"], confirm_idx, dev_corpus, dev_layouts, top_k=locked_k, s1_weight=locked_w)
    confirm_anc = _eval_from_precomputed_logits(logits_anc_confirm, anchored_items, pools["anchored"], confirm_idx, dev_corpus, dev_layouts, top_k=locked_k, s1_weight=locked_w)
    all_open = _eval_from_precomputed_logits(lg_open_all, open_items, pools["open"], all_idx, dev_corpus, dev_layouts, top_k=locked_k, s1_weight=locked_w)
    all_anc = _eval_from_precomputed_logits(lg_anc_all, anchored_items, pools["anchored"], all_idx, dev_corpus, dev_layouts, top_k=locked_k, s1_weight=locked_w)

    print(
        f"[CONFIRM UNTOUCHED] open={confirm_open['2k']:.2f}% (4K={confirm_open['4k']:.2f}%, doc1={confirm_open['doc1']:.1f}%) | "
        f"anchored={confirm_anc['2k']:.2f}% (4K={confirm_anc['4k']:.2f}%, doc1={confirm_anc['doc1']:.1f}%)",
        flush=True,
    )
    print(
        f"[DEV1 ALL (51 DOCS)] open={all_open['2k']:.2f}% (4K={all_open['4k']:.2f}%) | "
        f"anchored={all_anc['2k']:.2f}% (4K={all_anc['4k']:.2f}%)",
        flush=True,
    )

    # Benchmark REAL ONNX INT8 CPU latency on 30 dev1_open + 30 dev1_anchored queries!
    onnx_rr = OnnxCrossEncoderReranker(win_dir, onnx_filename="model_int8.onnx", n_threads=8, batch_size=16)
    locked_cfg = RerankerFusionConfig(top_k=locked_k, s1_weight=locked_w)
    cpu_bench: dict[str, dict[str, float]] = {}
    for pname, items, p_list in [("open", open_items, pools["open"]), ("anchored", anchored_items, pools["anchored"])]:
        _ = rerank_candidates_fused(items[0]["question"], [tuple(w) for w in p_list[0]], dev_corpus, onnx_rr, layouts=dev_layouts, doc_headers=doc_headers, cfg=locked_cfg)
        lats = []
        for idx_q in range(0, min(30, len(items))):
            t0 = time.perf_counter()
            _ = rerank_candidates_fused(
                items[idx_q]["question"],
                [tuple(w) for w in p_list[idx_q]],
                dev_corpus,
                onnx_rr,
                layouts=dev_layouts,
                doc_headers=doc_headers,
                cfg=locked_cfg,
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
        cpu_bench[pname] = {
            "p50_ms": round(float(np.median(lats)), 1),
            "p95_ms": round(float(np.percentile(lats, 95)), 1),
        }
        print(f"[ONNX INT8 CPU timing dev1_{pname}] k={locked_k}: p50={cpu_bench[pname]['p50_ms']}ms, p95={cpu_bench[pname]['p95_ms']}ms", flush=True)

    report = {
        "sweep": sweep_rows,
        "winner": winner,
        "onnx_check": onnx_check,
        "calibration_tune": calib_rows,
        "locked_config": {"top_k": locked_k, "s1_weight": locked_w, "overlap_defer_frac": 0.70},
        "confirm_untouched": {"open": confirm_open, "anchored": confirm_anc},
        "dev1_all": {"open": all_open, "anchored": all_anc},
        "onnx_int8_cpu_timing": cpu_bench,
    }
    out_json = args.run_dir / "wise_ft_and_dev1_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full WiSE-FT & dev1 calibration report to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
