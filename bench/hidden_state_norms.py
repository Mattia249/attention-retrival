"""Hidden-state norms on the corpus: M0-S1-T4 decision benchmark.

docs/fasi/M0-fondamenta.md, T4: *"Hidden-state norms on a ~1M-token sample: distribution
with the fraction of tokens below 0.5 * median and a table of norms for L in {8, 12, 16}
(with memory and encoding time per 1M tokens). This number determines the default behavior
of ``index.exclude`` in M2 (docs/05 §Norm Arbitration)."* Acceptance also requires
**50th/99th/99.9th percentiles per token category** (first token of the document, ``.``,
``\\n``, punctuation, stopwords, other) and the share of tokens above the 99.9th
percentile, written to ``norms.md``.

Arbitration rule (docs/01 §Norm Arbitration)::

    score(t) = max(0, ||h_t|| - 0.5 * median(||h||))

Usage::

    python bench/hidden_state_norms.py
    python bench/hidden_state_norms.py --tokens 200000 --layers 12 --chunk 1024

Writes ``runs/<date>-hidden-state-norms/`` containing ``REPORT.md``, ``norms.md``,
``norms.json``, ``norms_L*.npy``, ``config.yaml``, and ``meta.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import cr  # noqa: E402
from cr.model.backbone import Backbone  # noqa: E402

NEWLINE = "\n"
CATEGORY_NAMES = ("first", "period", "newline", "punctuation", "stopword", "other")
PUNCTUATION = set(".,;:!?\"'()[]{}<>-–—/\\|@#&*`~")


def tokenize_corpus(
    corpus: list[tuple[str, str]], model_name: str, limit: int
) -> list[tuple[str, np.ndarray]]:
    """Tokenize documents once up to ``limit`` total tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    out: list[tuple[str, np.ndarray]] = []
    total = 0
    for doc_id, text in corpus:
        ids = np.asarray(tok(text, add_special_tokens=False).input_ids, dtype=np.int32)
        if limit and total + ids.size > limit:
            ids = ids[: max(0, limit - total)]
        if ids.size:
            out.append((doc_id, ids))
            total += int(ids.size)
        if limit and total >= limit:
            break
    return out


def token_categories(
    ids: np.ndarray, tokenizer, doc_starts: set[int], stopwords: set[str]
) -> np.ndarray:
    """Category code per token: first, period, newline, punctuation, stopword, other.

    The model has no BOS token: category ``first`` covers the first token of each
    document (which plays that role in the Qwen3.5 sequence).
    """
    codes = np.zeros(ids.size, dtype=np.uint8)
    cache: dict[int, str] = {}

    def token_text(tok_id: int) -> str:
        if tok_id not in cache:
            cache[tok_id] = tokenizer.convert_ids_to_tokens([tok_id])[0]
        return cache[tok_id]

    for i, tok_id in enumerate(ids.tolist()):
        if i in doc_starts:
            codes[i] = 0
            continue
        s = token_text(int(tok_id)).replace("Ġ", " ").strip()
        if s == ".":
            codes[i] = 1
        elif NEWLINE in s or s == "âĊ":
            codes[i] = 2
        elif s and all(ch in PUNCTUATION for ch in s):
            codes[i] = 3
        elif s.lower() in stopwords:
            codes[i] = 4
        else:
            codes[i] = 5
    return codes


def italian_stopwords() -> set[str]:
    try:
        import bm25s

        return set(bm25s.tokenization.STOPWORDS_ITALIAN)
    except Exception:
        return set()


def compute_stats(norms: np.ndarray, elapsed_s: float, n_tokens: int) -> dict:
    """Overall distribution statistics used to decide token exclusion."""
    median = float(np.median(norms))
    return {
        "tokens": n_tokens,
        "encode_seconds": round(elapsed_s, 1),
        "tokens_per_s": round(n_tokens / max(1e-9, elapsed_s)),
        "mean": round(float(norms.mean()), 3),
        "median": round(median, 3),
        "min": round(float(norms.min()), 3),
        "max": round(float(norms.max()), 3),
        "std": round(float(norms.std()), 3),
        "p05": round(float(np.percentile(norms, 5)), 3),
        "p25": round(float(np.percentile(norms, 25)), 3),
        "p50": round(median, 3),
        "p75": round(float(np.percentile(norms, 75)), 3),
        "p95": round(float(np.percentile(norms, 95)), 3),
        "p99": round(float(np.percentile(norms, 99)), 3),
        "p99_9": round(float(np.percentile(norms, 99.9)), 3),
        "below_half_median": round(float(np.mean(norms < 0.5 * median)), 5),
        "below_median": round(float(np.mean(norms < median)), 4),
        "tokens_surviving_arbitration": int(np.sum(norms >= 0.5 * median)),
    }


def stats_by_category(norms: np.ndarray, codes: np.ndarray) -> dict:
    """50/99/99.9 percentiles per category plus share above the global 99.9th percentile."""
    threshold = float(np.percentile(norms, 99.9))
    above = norms >= threshold
    out = {
        "threshold_99_9": round(threshold, 3),
        "above_99_9_percentile": round(float(np.mean(above)), 5),
        "by_category": {},
    }
    for i, name in enumerate(CATEGORY_NAMES):
        sel = norms[codes == i]
        if sel.size == 0:
            continue
        out["by_category"][name] = {
            "tokens": int(sel.size),
            "share": round(float(sel.size) / max(1, norms.size), 4),
            "p50": round(float(np.percentile(sel, 50)), 3),
            "p99": round(float(np.percentile(sel, 99)), 3),
            "p99_9": round(float(np.percentile(sel, 99.9)), 3),
            "above_global_99_9": int(np.sum(sel >= threshold)),
        }
    return out


def norms_for_layer(
    backbone_cfg, pieces: list[tuple[str, np.ndarray]], layer: int, chunk: int, device: str
) -> tuple[np.ndarray, float]:
    """L2 norm of every token encoded by the backbone truncated at ``layer``."""
    import torch

    target_device = None if device == "cpu" else device
    backbone = Backbone(dataclasses.replace(backbone_cfg, layer=layer), device=target_device)
    norms: list[np.ndarray] = []
    t0 = time.perf_counter()
    no_grad = getattr(torch, "inference_mode", torch.no_grad)
    for _doc_id, ids in pieces:
        for i in range(0, ids.size, chunk):
            x = torch.as_tensor(ids[i : i + chunk][None, :], dtype=torch.long, device=device)
            with no_grad():
                h = backbone.encode(x)  # [1, T, hidden]
            norms.append(h[0].float().norm(dim=-1).cpu().numpy().astype(np.float32))
    seconds = time.perf_counter() - t0
    print(f"  L={layer}: {sum(v.size for v in norms):,} tokens in {seconds:.1f} s")
    backbone.model.to("meta")
    del backbone
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(norms), seconds


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--extracted",
        default=str(ROOT / "data" / "extracted"),
        help="directory containing <doc_id>/text.txt",
    )
    p.add_argument("--tokens", type=int, default=1_000_000, help="sample token cap (0 = all)")
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--layers", default="8,12,16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("hidden_state_norms.py")  # Strata: no parallel GPU jobs

    extracted_dir = Path(a.extracted)
    texts = [
        (sub.name, (sub / "text.txt").read_text("utf-8"))
        for sub in sorted(extracted_dir.iterdir())
        if (sub / "text.txt").is_file()
    ]
    if not texts:
        print(
            f"no text.txt in {extracted_dir}: run scripts/extract_corpus.py first",
            file=sys.stderr,
        )
        return 2

    import torch

    device = a.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    backbone_cfg = dataclasses.replace(cfg.backbone, dtype=a.dtype)

    sys.path.insert(0, str(ROOT / "scripts"))
    import new_run

    run_dir = new_run.create_run(
        "hidden-state-norms", config_dir=ROOT / "configs", runs_dir=a.runs_dir
    )

    t0 = time.perf_counter()
    pieces = tokenize_corpus(texts, cfg.backbone.model, a.tokens)
    n_tokens = sum(int(ids.size) for _d, ids in pieces)
    print(
        f"sample: {len(pieces)} documents, {n_tokens:,} tokens in "
        f"{time.perf_counter() - t0:.1f} s"
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone.model)
    aligned_ids = np.concatenate([ids for _d, ids in pieces]).astype(np.int32)
    doc_starts: set[int] = set()
    offset = 0
    for _d, ids in pieces:
        doc_starts.add(offset)
        offset += int(ids.size)
    codes = token_categories(aligned_ids, tokenizer, doc_starts, italian_stopwords())

    layer_list = [int(x) for x in a.layers.split(",")]
    results: dict[str, dict] = {}
    for layer in layer_list:
        norms, seconds = norms_for_layer(backbone_cfg, pieces, layer, a.chunk, device)
        r = compute_stats(norms, seconds, int(norms.size))
        r["categories"] = stats_by_category(norms, codes)
        results[f"L{layer}"] = r
        np.save(run_dir / f"norms_L{layer}.npy", norms)

    timings = {}
    for layer in layer_list:
        bb = Backbone(
            dataclasses.replace(backbone_cfg, layer=layer),
            device=None if device == "cpu" else device,
        )
        ck = {n: bb.throughput(n, device=device, reps=2) for n in sorted({a.chunk, 8192})}
        timings[f"L{layer}"] = {
            str(n): {
                "tokens_per_s": r["tokens_per_s"],
                "seconds_per_1m_tokens": round(1_000_000 / max(1.0, r["tokens_per_s"]), 1),
                "peak_gib": round(r.get("peak_MiB", 0) / 1024, 2),
            }
            for n, r in ck.items()
        }
        bb.model.to("meta")
        del bb
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    (run_dir / "norms.json").write_text(
        json.dumps(
            {
                "sample_tokens": n_tokens,
                "documents": len(pieces),
                "by_layer": results,
                "throughput": timings,
            },
            indent=2,
            ensure_ascii=False,
        )
        + NEWLINE,
        encoding="utf-8",
    )

    chosen_layer = f"L{cfg.backbone.layer}"
    below = results.get(chosen_layer, {}).get("below_half_median", 0.0)
    decision = (
        "exclusion only pays off for queries (< 10% of corpus tokens fall below half median)"
        if below < 0.10
        else "exclusion also benefits the corpus: exclude tokens below 0.5 * median"
    )

    table = [
        "| L | median | mean | p5 | p25 | p75 | p95 | min | max | < half med | < med |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, r in results.items():
        table.append(
            f"| {key} | {r['median']} | {r['mean']} | {r['p05']} | {r['p25']} "
            f"| {r['p75']} | {r['p95']} | {r['min']} | {r['max']} "
            f"| **{r['below_half_median'] * 100:.1f}%** | {r['below_median'] * 100:.1f}% |"
        )

    timing_rows = [
        f"| {key} | {n} | {r['tokens_per_s']} | {r['seconds_per_1m_tokens']} "
        f"| {r['peak_gib']} |"
        for key, v in timings.items()
        for n, r in v.items()
    ]

    (run_dir / "REPORT.md").write_text(
        NEWLINE.join(
            [
                "# Hidden-state norms (M0-S1-T4)",
                "",
                f"- command: `python bench/hidden_state_norms.py --tokens {a.tokens} "
                f"--chunk {a.chunk} --layers {a.layers}`",
                f"- model: `{cfg.backbone.model}` | extracted: `{a.extracted}` "
                f"| device: {device} | dtype: {a.dtype}",
                f"- actual sample: **{n_tokens:,} tokens** across {len(pieces)} documents (target: ~1M)",
                f"- commit `{new_run.git_commit(ROOT)}`",
                "",
                "## Norm distribution by L",
                "",
            ]
            + table
            + [
                "",
                "Per-category breakdowns (first token, period, newline, punctuation, stopword, other)",
                "with 50/99/99.9 percentiles live in `norms.md`, along with the fraction of tokens",
                "above the 99.9th percentile and the affected categories.",
                "",
                "## Decision",
                "",
                f"With L = {cfg.backbone.layer}, tokens below half median are "
                f"**{below * 100:.1f}%** -> **{decision}** "
                "(docs/05 §Norm Arbitration, default for `index.exclude` in M2).",
                "",
                "## Encoding time per 1M tokens",
                "",
                "| L | chunk | tokens/s | seconds per 1M | peak GiB |",
                "| --- | --- | --- | --- | --- |",
            ]
            + timing_rows
            + [
                "",
                "Files `norms_L*.npy` store the norm of every token in the sample so the",
                "distribution can be reconstructed without re-encoding.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    category_rows = [
        "| L | category | tokens | share | p50 | p99 | p99.9 | above global 99.9 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, r in results.items():
        for name, c in r["categories"]["by_category"].items():
            category_rows.append(
                f"| {key} | {name} | {c['tokens']:,} | {c['share'] * 100:.1f}% | {c['p50']} "
                f"| {c['p99']} | {c['p99_9']} | {c['above_global_99_9']:,} |"
            )
    above_rows = [
        f"- {key}: threshold {r['categories']['threshold_99_9']}, "
        f"{r['categories']['above_99_9_percentile'] * 100:.3f}% of tokens above; categories: "
        + ", ".join(
            f"{name} ({c['above_global_99_9']:,})"
            for name, c in r["categories"]["by_category"].items()
            if c["above_global_99_9"]
        )
        for key, r in results.items()
    ]
    (run_dir / "norms.md").write_text(
        NEWLINE.join(
            [
                "# Norms by token category (M0-S1-T4)",
                "",
                f"- sample: {n_tokens:,} tokens, {len(pieces)} documents, layers {a.layers}",
                "- the model has no BOS token: category `first` marks the first token",
                "  of each document, which serves that role in the sequence",
                "- 50/99/99.9 percentiles by category and layer (acceptance criterion)",
                "",
            ]
            + category_rows
            + ["", "## Above the 99.9th percentile", ""]
            + above_rows
            + ["", "The default for `index.exclude` in M2 is decided in REPORT.md.", ""]
        ),
        encoding="utf-8",
    )

    print(f"report: {run_dir / 'REPORT.md'} | {run_dir / 'norms.md'}")
    for key, r in results.items():
        print(
            f"{key}: median {r['median']}, < half median "
            f"{r['below_half_median'] * 100:.1f}%, above 99.9 "
            f"{r['categories']['above_99_9_percentile'] * 100:.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
