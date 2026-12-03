#!/usr/bin/env python
"""Unified 5-Metric Evaluator for ``data/eval/golden_v1`` (Baseline vs ``cr.hyper``).

Computes all 5 metrics defined in ``data/eval/golden_v1/README.md``:
  1. Token-Budget Evidence Recall (@2K, @4K) overall + per all 6 categories.
  2. All-Hops Recall on ``multihop`` (overall + ``intra-doc`` vs ``cross-doc``).
  3. Visual Page & BBox Recall on ``grafico_figura``.
  4. Exact Code/Table Recall & Precision on ``codice_acronimo`` and ``tabella``.
  5. Abstention / Sufficiency F1 (Precision, Recall, F1, False Abstain Rate) on ``senza_risposta``.

Supports evaluating:
  - ``--system hyper``: ``HyperRetrievalEngine`` (with ``qwen4b`` / ``qwen06b`` / ``lexical`` verifier)
  - ``--system baseline``: Existing ``DocumentRetrievalEngine`` (Stage-1 CPU or + reranker)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _span_overlap_frac(a0: int, a1: int, b0: int, b1: int) -> float:
    if a0 < 0 or b0 < 0 or a1 <= a0 or b1 <= b0:
        return 0.0
    inter = max(0, min(a1, b1) - max(a0, b0))
    return inter / float(max(1, a1 - a0))


def _bbox_iou(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)


def _trim_to_budget(spans: Sequence[dict[str, Any]], budget_tokens: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    used = 0
    for sp in spans:
        nt = max(1, int(sp.get("n_tokens", 1)))
        if out and used + nt > budget_tokens:
            continue
        out.append(sp)
        used += nt
        if used >= budget_tokens:
            break
    return out


def _gold_hit(gold: dict[str, Any], pred_spans: Sequence[dict[str, Any]]) -> dict[str, bool]:
    """Check text-span hit, page hit, and bbox hit for a single GoldSpan."""
    g_doc = str(gold["doc_id"])
    g_cs = gold.get("char_start")
    g_ce = gold.get("char_end")
    g_pg = gold.get("page")
    g_bbox = gold.get("bbox")

    text_hit = False
    page_hit = False
    bbox_hit = False

    for sp in pred_spans:
        if str(sp.get("doc_id")) != g_doc:
            continue
        # Text-span match: >= 50% of gold char span covered (or full gold covered across union)
        if g_cs is not None and g_ce is not None and g_cs >= 0 and g_ce > g_cs:
            p_cs = int(sp.get("char_start", -1))
            p_ce = int(sp.get("char_end", -1))
            if _span_overlap_frac(int(g_cs), int(g_ce), p_cs, p_ce) >= 0.50:
                text_hit = True
        # Page match
        if g_pg is not None:
            ps = sp.get("page_start")
            pe = sp.get("page_end")
            if ps is not None and pe is not None and int(ps) <= int(g_pg) <= int(pe):
                page_hit = True
                if (
                    g_bbox is not None
                    and sp.get("bbox") is not None
                    and _bbox_iou(g_bbox, sp["bbox"]) >= 0.20
                ):
                    bbox_hit = True

    # Union-span check when a gold span is split across two adjacent retrieved units
    if not text_hit and g_cs is not None and g_ce is not None and g_cs >= 0 and g_ce > g_cs:
        ivs = sorted(
            (int(sp["char_start"]), int(sp["char_end"]))
            for sp in pred_spans
            if str(sp.get("doc_id")) == g_doc and int(sp.get("char_start", -1)) >= 0
        )
        cov = 0
        cur_s, cur_e = -1, -1
        for s, e in ivs:
            if s > cur_e:
                if cur_e > cur_s:
                    cov += max(0, min(int(g_ce), cur_e) - max(int(g_cs), cur_s))
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_e > cur_s:
            cov += max(0, min(int(g_ce), cur_e) - max(int(g_cs), cur_s))
        if cov / float(max(1, int(g_ce) - int(g_cs))) >= 0.65:
            text_hit = True

    # For purely visual gold spans (char_start is None), page match counts as evidence hit
    ev_hit = text_hit if (g_cs is not None and g_ce is not None) else page_hit
    return {"evidence": ev_hit, "text": text_hit, "page": page_hit, "bbox": bbox_hit}


def evaluate_predictions(
    questions: Sequence[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    budgets: Sequence[int] = (2048, 4096),
) -> dict[str, Any]:
    """Compute all 5 standardized metrics from per-qid predictions."""
    summary: dict[str, Any] = {"n_questions": len(questions), "by_budget": {}}

    for B in budgets:
        cat_hits: dict[str, list[float]] = defaultdict(list)
        all_ans_hits: list[float] = []
        mh_all_hops: list[float] = []
        mh_intra_hops: list[float] = []
        mh_cross_hops: list[float] = []
        vis_page_hits: list[float] = []
        vis_bbox_hits: list[float] = []
        code_top1_prec: list[float] = []
        tbl_top1_prec: list[float] = []

        # Abstention confusion matrix
        tp_abs = fp_abs = fn_abs = tn_abs = 0

        for q in questions:
            qid = str(q["qid"])
            cat = str(q.get("category", q.get("type", "unknown")))
            answerable = bool(q.get("answerable", True))
            pred = predictions.get(qid, {})
            spans = _trim_to_budget(pred.get("spans", []), int(B))
            abstained = bool(pred.get("abstain", False))

            if not answerable:
                if abstained:
                    tp_abs += 1
                else:
                    fn_abs += 1
                continue
            else:
                if abstained:
                    fp_abs += 1
                else:
                    tn_abs += 1

            golds = list(q.get("gold", ()))
            if not golds:
                continue

            # Group gold spans by hop
            by_hop: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for g in golds:
                by_hop[int(g.get("hop", 1))].append(g)

            hop_ok: list[bool] = []
            any_page_ok = False
            any_bbox_ok = False
            for _hop, g_list in sorted(by_hop.items()):
                # A hop is satisfied if ANY gold span in that hop is retrieved
                h_res = [_gold_hit(g, spans) for g in g_list]
                hop_ok.append(any(r["evidence"] for r in h_res))
                if any(r["page"] for r in h_res):
                    any_page_ok = True
                if any(r["bbox"] for r in h_res):
                    any_bbox_ok = True

            # Evidence recall = all required hops satisfied (for 1-hop, identical to span hit)
            q_hit = 1.0 if all(hop_ok) else 0.0
            cat_hits[cat].append(q_hit)
            all_ans_hits.append(q_hit)

            if cat == "multihop":
                mh_all_hops.append(q_hit)
                if q.get("requires_cross_doc"):
                    mh_cross_hops.append(q_hit)
                else:
                    mh_intra_hops.append(q_hit)

            if cat == "grafico_figura":
                vis_page_hits.append(1.0 if any_page_ok else 0.0)
                vis_bbox_hits.append(1.0 if any_bbox_ok else 0.0)

            if cat in ("codice_acronimo", "tabella"):
                top1 = spans[:1]
                t1_hit = 1.0 if any(_gold_hit(g, top1)["evidence"] for g in golds) else 0.0
                if cat == "codice_acronimo":
                    code_top1_prec.append(t1_hit)
                else:
                    tbl_top1_prec.append(t1_hit)

        def _mean(xs: list[float]) -> float:
            return round(100.0 * sum(xs) / len(xs), 2) if xs else 0.0

        prec_abs = tp_abs / max(1, tp_abs + fp_abs)
        rec_abs = tp_abs / max(1, tp_abs + fn_abs)
        f1_abs = (
            (2 * prec_abs * rec_abs / (prec_abs + rec_abs)) if (prec_abs + rec_abs) > 0 else 0.0
        )

        summary["by_budget"][f"@{B}"] = {
            "overall_answerable_recall": _mean(all_ans_hits),
            "by_category": {
                k: {"n": len(v), "recall": _mean(v)} for k, v in sorted(cat_hits.items())
            },
            "multihop_all_hops": {
                "overall": _mean(mh_all_hops),
                "intra_doc": _mean(mh_intra_hops),
                "cross_doc": _mean(mh_cross_hops),
            },
            "visual_recall": {
                "page_recall": _mean(vis_page_hits),
                "bbox_recall": _mean(vis_bbox_hits),
            },
            "top1_precision": {
                "codice_acronimo": _mean(code_top1_prec),
                "tabella": _mean(tbl_top1_prec),
            },
            "abstention": {
                "tp": tp_abs,
                "fp": fp_abs,
                "fn": fn_abs,
                "tn": tn_abs,
                "precision": round(100.0 * prec_abs, 2),
                "recall": round(100.0 * rec_abs, 2),
                "f1": round(100.0 * f1_abs, 2),
                "false_abstain_rate": round(100.0 * fp_abs / max(1, fp_abs + tn_abs), 2),
            },
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", choices=("hyper", "baseline"), required=True)
    p.add_argument("--index-dir", required=True, help="HyperIndex dir or baseline KB dir")
    p.add_argument("--questions", default="data/eval/golden_v1/questions.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--verifier",
        choices=("qwen4b", "qwen06b", "lexical", "decision", "onnx_cpu", "decision_onnx"),
        default="qwen4b",
    )
    p.add_argument(
        "--decision-model",
        default="models/built/hyper_decision_model.joblib",
        help="Path to trained HyperDecisionModel checkpoint (for decision / decision_onnx)",
    )
    p.add_argument(
        "--fast-cpu",
        action="store_true",
        help="Enable sub-second CPU profile (lean ColBERT, adaptive Hop-2, no Heron, no heavy S2 extras)",
    )
    p.add_argument(
        "--rerank-top-k",
        type=int,
        default=None,
        help="Override Stage-2B rerank pool size (e.g. 16 for sub-second onnx_cpu)",
    )
    p.add_argument(
        "--onnx-reranker-dir",
        default="models/built/reranker",
        help="Path to local INT8 ONNX cross-encoder checkpoint",
    )
    p.add_argument(
        "--no-cascade",
        action="store_true",
        help="Disable 0.6B Stage-2A fast neural screening before 4B",
    )
    p.add_argument(
        "--no-heron",
        action="store_true",
        help="Disable on-demand GPU Heron layout detection on visual queries",
    )
    p.add_argument("--use-vlm", action="store_true")
    p.add_argument("--use-qrhead-prune", action="store_true")
    p.add_argument("--use-baseline-reranker", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--priority",
        choices=("normal", "above_normal", "high"),
        default="normal",
        help="Optional OS process priority on Windows",
    )
    p.add_argument(
        "--budgets",
        nargs="+",
        type=int,
        default=[2048, 4096, 8192],
        help="Token budgets to evaluate (engine queries with max(budgets))",
    )
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    if sys.platform == "win32" and args.priority != "normal":
        import contextlib
        import ctypes

        prio_flags = {"above_normal": 0x00008000, "high": 0x00000080}
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        with contextlib.suppress(OSError):
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), prio_flags[args.priority])

    with Path(args.questions).open(encoding="utf-8") as fh:
        qs = [json.loads(line) for line in fh if line.strip()]
    if args.limit:
        qs = qs[: int(args.limit)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []

    if args.system == "hyper":
        from cr.hyper import (
            EngineConfig,
            HyperDecisionModel,
            HyperRetrievalEngine,
            LexicalHeuristicVerifier,
            OnnxCpuRerankerVerifier,
            QRHeadSaliencePruner,
            Qwen3Reranker4BVerifier,
            Qwen35LocalVLM,
        )

        fast_ver = None
        decision_mod = None
        if args.verifier in ("decision", "decision_onnx"):
            dm_path = Path(args.decision_model)
            if not dm_path.is_file():
                fallback_dm = ROOT / "models" / "adapters" / "hyper_decision_model.joblib"
                if fallback_dm.is_file():
                    dm_path = fallback_dm
            if not dm_path.is_file():
                raise FileNotFoundError(
                    f"Decision model checkpoint not found: {dm_path}. "
                    "Run scripts/train_decision_model.py first."
                )
            decision_mod = HyperDecisionModel.load(dm_path)

        if args.verifier == "qwen4b":
            ver: Any = Qwen3Reranker4BVerifier("Qwen/Qwen3-Reranker-4B", device=args.device)
            if not args.no_cascade:
                fast_ver = Qwen3Reranker4BVerifier(
                    "Qwen/Qwen3-Reranker-0.6B",
                    device=args.device,
                    batch_size=64,
                    max_batch_tokens=20480,
                )
        elif args.verifier == "qwen06b":
            ver = Qwen3Reranker4BVerifier(
                "Qwen/Qwen3-Reranker-0.6B",
                device=args.device,
                batch_size=64,
                max_batch_tokens=20480,
            )
        elif args.verifier in ("onnx_cpu", "decision_onnx"):
            ver = OnnxCpuRerankerVerifier(args.onnx_reranker_dir, n_threads=12, max_length=256)
        else:
            ver = LexicalHeuristicVerifier()

        vlm = Qwen35LocalVLM(device=args.device) if args.use_vlm else None
        pruner = QRHeadSaliencePruner(
            use_gpu_qrhead=bool(args.use_qrhead_prune), device=args.device
        )
        cfg_kwargs: dict[str, Any] = {
            "enable_on_demand_heron": (not args.no_heron) and (not args.fast_cpu),
            "fast_cpu_mode": bool(args.fast_cpu),
        }
        max_budget = max(int(b) for b in args.budgets)
        if args.rerank_top_k is not None:
            cfg_kwargs["rerank_top_k"] = int(args.rerank_top_k)
        elif args.verifier in ("onnx_cpu", "decision_onnx") and args.fast_cpu:
            cfg_kwargs["rerank_top_k"] = 16
        elif args.verifier in ("lexical", "decision") and max_budget >= 8192:
            cfg_kwargs["rerank_top_k"] = 96
        eng = HyperRetrievalEngine(
            args.index_dir,
            config=EngineConfig(**cfg_kwargs),
            verifier=ver,
            fast_verifier=fast_ver,
            decision_model=decision_mod,
            visual_backend=vlm,
            pruner=pruner,
        )
        try:
            for idx, q in enumerate(qs, start=1):
                t0 = time.perf_counter()
                res = eng.query(q["question"], budget_tokens=max_budget)
                dt = (time.perf_counter() - t0) * 1000.0
                latencies.append(dt)
                predictions[q["qid"]] = {
                    "qid": q["qid"],
                    "category": q.get("category"),
                    "abstain": res.sufficiency.abstain,
                    "confidence": res.sufficiency.confidence,
                    "missing_constraints": list(res.sufficiency.missing_constraints),
                    "hops": res.hops_executed,
                    "latency_ms": round(dt, 2),
                    "spans": res.to_eval_spans(),
                }
                if idx == 1 or idx == len(qs) or idx % 10 == 0:
                    print(
                        f"[eval-hyper] {idx}/{len(qs)} {q['qid']} "
                        f"abstain={res.sufficiency.abstain} conf={res.sufficiency.confidence:.2f} "
                        f"({dt:.0f} ms)",
                        flush=True,
                    )
        finally:
            eng.close()
    else:
        from cr.engine import DocumentRetrievalEngine

        eng_b = DocumentRetrievalEngine(args.index_dir)
        for idx, q in enumerate(qs, start=1):
            t0 = time.perf_counter()
            res = eng_b.query(
                q["question"],
                budget_tokens=4096,
                use_reranker=bool(args.use_baseline_reranker),
                reranker_device=args.device if args.use_baseline_reranker else "cpu",
            )
            dt = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt)
            predictions[q["qid"]] = {
                "qid": q["qid"],
                "category": q.get("category"),
                "abstain": False,  # Baseline has no abstention gate
                "confidence": 1.0,
                "hops": 1,
                "latency_ms": round(dt, 2),
                "spans": [
                    {
                        "rank": h.rank,
                        "doc_id": h.doc_id,
                        "char_start": h.char_start,
                        "char_end": h.char_end,
                        "page_start": h.page_start,
                        "page_end": h.page_end,
                        "bbox": None,
                        "n_tokens": h.n_tokens,
                    }
                    for h in res.passages
                ],
            }
            if idx == 1 or idx == len(qs) or idx % 10 == 0:
                print(f"[eval-baseline] {idx}/{len(qs)} {q['qid']} ({dt:.0f} ms)", flush=True)

    summary = evaluate_predictions(qs, predictions, budgets=tuple(args.budgets))
    summary["system"] = args.system
    summary["verifier"] = args.verifier if args.system == "hyper" else "baseline"
    summary["fast_cpu"] = bool(args.fast_cpu)
    s_lat = sorted(latencies)
    summary["mean_latency_ms"] = round(sum(s_lat) / max(1, len(s_lat)), 2)
    if s_lat:
        summary["p50_latency_ms"] = round(s_lat[len(s_lat) // 2], 2)
        summary["p95_latency_ms"] = round(s_lat[min(len(s_lat) - 1, int(0.95 * len(s_lat)))], 2)

    (out_dir / "per_question.jsonl").write_text(
        "\n".join(json.dumps(predictions[q["qid"]], ensure_ascii=False) for q in qs) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
