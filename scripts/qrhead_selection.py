"""Gate B of QRHead PREREG: head selection (ICR) on TRAINING questions.

Examples: one valid question per training document (``data/synth-v2/train-v2-valide.jsonl`` joined by qid
to ``train-p4t-luna-full-*``), ~8K-token crop containing the gold span (fixed seed). Never dev1, never
internal slice, never external benchmarks. Free choices in ``runs/2026-11-27-qrhead/costanti_congelate.json``.

Writes to ``runs/2026-11-27-qrhead/``:
  head_examples.jsonl   list of examples (qid, doc, crop, span in crop, half)
  qrheads.parquet       ranking of the 48 heads (mean ICR mass, standard error, layer, rank, top16)
  per_example.npy       matrix [n_examples, 48] of ICR masses
  head_results.json     split-half Jaccard, head layers, bytes/token, timings, warnings

Usage (free GPU):
  .venv/Scripts/python.exe -X utf8 scripts/qrhead_selection.py [--n 200]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

OUT = ROOT / "runs" / "2026-11-27-qrhead"
CONSTANTS = json.loads((OUT / "costanti_congelate.json").read_text(encoding="utf-8"))
SEED = CONSTANTS["cancello_B"]["seme"]
N_EXAMPLES = CONSTANTS["cancello_B"]["n_esempi"]
CONTEXT_TOKENS = CONSTANTS["cancello_B"]["token_contesto"]
K = CONSTANTS["cancello_B"]["k"]
JACCARD_THRESHOLD = CONSTANTS["cancello_B"]["soglia_jaccard"]
MAX_SPAN_TOKENS = 4096  # longer answer spans cannot fit (none exist, declared upfront)


def eligible_questions():
    """``{doc_id: [records with span]}``: valid, puntuale/tabella, training documents."""
    from cr.train import data as D

    judgments = {r["qid"]: r for r in D.read_jsonl(ROOT / "data/synth-v2/train-v2-valide.jsonl")}
    split = D.document_splits()
    per_doc: dict[str, list[dict]] = {}
    seen = set()
    for t in D.ALLOWED_TYPES:
        p = ROOT / f"data/synth-v2/train-p4t-luna-full-{t}/train-p4t-luna-full-{t}.jsonl"
        for r in D.read_jsonl(p):
            q = (judgments.get(r["qid"]) or {}).get("qualita")
            if not isinstance(q, dict) or q.get("risponde") != "si" or q.get("ambigua") == "si":
                continue
            if split.get(r["doc_id"]) != "train" or r["qid"] in seen or not r.get("answer_char_spans"):
                continue
            seen.add(r["qid"])
            per_doc.setdefault(r["doc_id"], []).append(r)
    return per_doc


def build_examples(tok, per_doc, n_max: int, dropped: dict):
    """Deterministic ordered list of examples, one per document, up to ``n_max`` (or all docs)."""
    from cr.train import data as D

    docs = sorted(per_doc)
    random.Random(SEED).shuffle(docs)
    out = []
    for doc in docs:
        if len(out) >= n_max:
            break
        text = D.read_text(doc)
        ids, off = D.tokenize_document(tok, text)
        qs = sorted(per_doc[doc], key=lambda r: r["qid"])
        random.Random(f"{SEED}:{doc}").shuffle(qs)
        chosen = None
        for r in qs:
            cs, ce = r["answer_char_spans"][0]
            sp = D.span_to_tokens(off, int(cs), int(ce))
            if sp is None:
                dropped["no_token_span"] = dropped.get("no_token_span", 0) + 1
                continue
            if not D.matches(text, off, sp, r["answer_texts"][0]):
                dropped["span_mismatch"] = dropped.get("span_mismatch", 0) + 1
                continue
            if sp[1] - sp[0] > MAX_SPAN_TOKENS:
                dropped["span_too_long"] = dropped.get("span_too_long", 0) + 1
                continue
            chosen = (r, sp)
            break
        if chosen is None:
            dropped["doc_without_example"] = dropped.get("doc_without_example", 0) + 1
            continue
        r, (a, b) = chosen
        n = len(ids)
        if n <= CONTEXT_TOKENS:
            c0, c1 = 0, n
        else:
            lo, hi = max(0, b - CONTEXT_TOKENS), min(a, n - CONTEXT_TOKENS)
            c0 = random.Random(f"{SEED}:crop:{r['qid']}").randint(lo, hi)
            c1 = c0 + CONTEXT_TOKENS
        out.append(
            {
                "order": len(out),
                "qid": r["qid"],
                "doc_id": doc,
                "type": r["type"],
                "lang": r.get("lang") or r.get("lingua"),
                "question": r["question"],
                "doc_tokens": n,
                "crop_tokens": [c0, c1],
                "span_in_crop": [a - c0, b - c0],
                "char_span": [int(r["answer_char_spans"][0][0]), int(r["answer_char_spans"][0][1])],
                "_ids": ids[c0:c1].copy(),
            }
        )
    return out


def half_jaccard(masses: np.ndarray, heads, k: int):
    from cr.teacher.qrhead import heads_table, jaccard, select_heads

    n = masses.shape[0]
    h = n // 2
    a = select_heads(heads_table(masses[:h], heads), k)
    b = select_heads(heads_table(masses[h:], heads), k)
    return jaccard(a, b), a, b


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=N_EXAMPLES)
    p.add_argument("--n-extension", type=int, default=400)
    p.add_argument("--examples-only", action="store_true", help="build and save example list, no GPU")
    a = p.parse_args(argv)

    from final_system import _process_priority

    priority = _process_priority()
    print("process priority (observed):", priority, flush=True)

    import dataclasses

    from transformers import AutoTokenizer

    import cr
    from cr.train import data as D

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    per_doc = eligible_questions()
    print(f"training documents with valid questions: {len(per_doc)}", flush=True)

    # ---- disjointness checks -----------------------------------------------------------------------
    split = D.document_splits()
    dev1 = {r["doc_id"] for r in D.read_jsonl(ROOT / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl")}
    slice_obj = json.loads((ROOT / "data/slice-interna/split.json").read_text(encoding="utf-8"))
    slice_docs = set()

    def collect(x):
        if isinstance(x, str) and len(x) == 16:
            slice_docs.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                collect(v)
        elif isinstance(x, list):
            for v in x:
                collect(v)

    collect(slice_obj)
    assert all(split[d] == "train" for d in per_doc)
    assert not (set(per_doc) & dev1), "dev1 documents found in examples"
    assert not (set(per_doc) & slice_docs), "internal slice documents found in examples"

    dropped: dict = {}
    t0 = time.perf_counter()

    def save_list(items):
        assert len({e["doc_id"] for e in items}) == len(items)
        with (OUT / "head_examples.jsonl").open("w", encoding="utf-8") as f:
            for e in items:
                f.write(json.dumps({k: v for k, v in e.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")

    examples = build_examples(tok, per_doc, a.n, dropped)
    print(f"examples built: {len(examples)} (dropped {dropped}) in {time.perf_counter() - t0:.0f} s", flush=True)
    save_list(examples)
    if a.examples_only:
        return 0

    from cr.model.backbone import Backbone
    from cr.teacher.qrhead import (
        ALL_HEADS,
        example_from_text,
        heads_table,
        jaccard,
        select_heads,
    )

    bcfg = dataclasses.replace(cfg.backbone, layer=24)
    bb = Backbone(bcfg, device="cuda", attn_impl="sdpa")

    def run_batch(batch):
        from cr.teacher.qrhead import score_heads

        ex = [
            example_from_text(tok, e["_ids"], e["question"], e["span_in_crop"], meta={"qid": e["qid"]})
            for e in batch
        ]
        t = time.perf_counter()
        df = score_heads(
            bb,
            ex,
            progress=lambda i, n: print(f"  example {i}/{n} ({time.perf_counter() - t:.0f} s)", flush=True)
            if i % 20 == 0
            else None,
        )
        return df.attrs["per_example"], df.attrs["timings"], df["n_discarded"].sort_index().to_numpy()

    # df is sorted by rank: reconstruct columns in ALL_HEADS order via per_example (already in ALL_HEADS order)
    results: dict = {"process_priority": priority, "constants": CONSTANTS, "build_drops": dropped}
    t_tot = time.perf_counter()
    first = examples[: a.n]
    masses1, timings1, _ = run_batch(first)
    j1, top_a, top_b = half_jaccard(masses1, ALL_HEADS, K)
    results["phase1"] = {
        "n_examples": len(first),
        "split_half_jaccard": j1,
        "top16_first_half": top_a,
        "top16_second_half": top_b,
        "timings": timings1,
    }
    print(f"phase 1: {len(first)} examples, split-half top-{K} Jaccard: {j1:.3f}", flush=True)
    masses = masses1
    timings = timings1
    if j1 < JACCARD_THRESHOLD:
        dropped2: dict = {}
        all_ex = build_examples(tok, per_doc, a.n_extension, dropped2)
        assert [e["qid"] for e in all_ex[: len(first)]] == [e["qid"] for e in first]
        examples = all_ex
        save_list(examples)
        results["extension_build_drops"] = dropped2
        rest = examples[len(first) :]
        masses2, timings2, _ = run_batch(rest)
        masses = np.vstack([masses1, masses2])
        timings = {k: timings1[k] + timings2[k] for k in timings1}
        j2, top_a, top_b = half_jaccard(masses, ALL_HEADS, K)
        results["phase2_extension"] = {
            "n_examples": len(masses),
            "split_half_jaccard": j2,
            "top16_first_half": top_a,
            "top16_second_half": top_b,
        }
        print(f"phase 2 (extension): {len(masses)} examples, Jaccard: {j2:.3f}", flush=True)
        j_final = j2
    else:
        j_final = j1

    n_ex = masses.shape[0]
    df = heads_table(masses, ALL_HEADS)
    top = select_heads(df, K)
    stable = sorted(set(top_a) & set(top_b))
    used = top if j_final >= JACCARD_THRESHOLD else stable
    df["top16"] = [(int(l), int(h)) in set(top) for l, h in zip(df["layer"], df["head"], strict=True)]
    df["top16_first_half"] = [(int(l), int(h)) in set(top_a) for l, h in zip(df["layer"], df["head"], strict=True)]
    df["top16_second_half"] = [(int(l), int(h)) in set(top_b) for l, h in zip(df["layer"], df["head"], strict=True)]
    df["stable"] = [(int(l), int(h)) in set(stable) for l, h in zip(df["layer"], df["head"], strict=True)]
    try:
        df.to_parquet(OUT / "qrheads.parquet", index=False)
        fmt_out = "parquet"
    except Exception as e:  # pragma: no cover
        df.to_csv(OUT / "qrheads.csv", index=False)
        fmt_out = f"csv ({type(e).__name__})"
    np.save(OUT / "per_example.npy", masses)

    # Mean Jaccard over 200 random splits (descriptive)
    rng = np.random.default_rng(0)
    js = []
    for _ in range(200):
        perm = rng.permutation(n_ex)
        h = n_ex // 2
        ja = select_heads(heads_table(masses[perm[:h]], ALL_HEADS), K)
        jb = select_heads(heads_table(masses[perm[h:]], ALL_HEADS), K)
        js.append(jaccard(ja, jb))

    layer_top = {}
    for l, _h in top:
        layer_top[l] = layer_top.get(l, 0) + 1
    layer_used = {}
    for l, _h in used:
        layer_used[l] = layer_used.get(l, 0) + 1
    kv_layers = sorted({l for l, _ in used})
    bytes_per_token_per_layer = 2 * 256 * 2  # 2 KV heads x head_dim 256 x 2 bytes (fp16)
    results.update(
        {
            "n_final_examples": n_ex,
            "n_documents": len({e["doc_id"] for e in examples[:n_ex]}),
            "final_jaccard": j_final,
            "mean_jaccard_200_random_splits": float(np.mean(js)),
            "jaccard_ci95_random_splits": [float(np.percentile(js, 2.5)), float(np.percentile(js, 97.5))],
            "threshold": JACCARD_THRESHOLD,
            "gate_B": "PASS" if j_final >= JACCARD_THRESHOLD else "FAIL (using stable set)",
            "top16": [list(t) for t in top],
            "selected_set": [list(t) for t in used],
            "selected_set_mode": "top-16" if j_final >= JACCARD_THRESHOLD else "stable set (in top-16 of both halves)",
            "top16_layers": layer_top,
            "selected_set_layers": layer_used,
            "required_kv_layers": kv_layers,
            "max_layer": max(l for l, _ in used) if used else None,
            "bytes_per_token_per_layer_fp16": bytes_per_token_per_layer,
            "bytes_per_token_K_selected_set": bytes_per_token_per_layer * len(kv_layers),
            "bytes_per_token_K_top16": bytes_per_token_per_layer * len({l for l, _ in top}),
            "total_timings": timings,
            "tokens_per_s_prefill_8K_24_layers": timings["n_prefill_tokens"] / timings["prefill_s"],
            "ms_per_query_continuation_48_heads": 1e3 * timings["continuations_s"] / timings["n_continuations"],
            "total_seconds": time.perf_counter() - t_tot,
            "ranking_format": fmt_out,
            "mean_random_expected_mass": float(
                np.mean([(e["span_in_crop"][1] - e["span_in_crop"][0]) / (e["crop_tokens"][1] - e["crop_tokens"][0]) for e in examples[:n_ex]])
            ),
        }
    )
    (OUT / "head_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(df.head(20).to_string())
    print(
        json.dumps(
            {
                k: results[k]
                for k in (
                    "n_final_examples",
                    "final_jaccard",
                    "gate_B",
                    "top16_layers",
                    "bytes_per_token_K_selected_set",
                    "tokens_per_s_prefill_8K_24_layers",
                    "ms_per_query_continuation_48_heads",
                )
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
