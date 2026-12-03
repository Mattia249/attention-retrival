#!/usr/bin/env python
"""Production indexing throughput benchmark: text -> tokens -> backbone -> keys -> BM25.

For each document (in order, default sorted by doc_id) with ``torch.cuda.synchronize()``
before every timer sample:

1. tokenize extracted text (``D.DocumentCache`` on empty cache, including offsets);
2. windowed forward of truncated L-layer Qwen3.5-0.8B backbone (``resources/troncati``), keeping
   only the new suffix per window (``window_plan``);
3. ``head.keys`` on GPU in fp16 over chunks of 16384 tokens without CPU round-trips;
4. CPU copy and atomic ``np.save`` of ONLY the ``[N, 128]`` fp16 keys under ``keys/``.

After all documents: block BM25 (``E.BM25Index`` over minimal ``DevCorpus``) and document BM25
(``DocBM25`` from ``final_system.py``). Writes ``runs/2026-11-26-<name>/timings.json``.

Usage (GPU free, high priority, no Strata):
    .venv\\Scripts\\python.exe -X utf8 scripts/production_benchmark.py --name bench-p2r1 --warmup
    .venv\\Scripts\\python.exe -X utf8 scripts/production_benchmark.py --name test --doc <doc_id>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

DEV_QUESTIONS = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
COPY_L12 = ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
DEFAULT_CHECKPOINT = ROOT / "runs" / "2026-11-25-indexer-32k" / "ultimo.pt"
MEMORY_FRACTION = 0.9  # fail-fast to avoid WDDM spilling VRAM into host RAM
FALLBACK_WINDOW = 131072  # max verified with sdpa at L=12
KEY_BLOCK = 16384
WARMUP_TOKENS = 8192

NOTE = (
    "INCLUDED: text tokenization via empty D.DocumentCache; windowed backbone forward (sdpa, bf16); "
    "GPU head.keys in fp16 (16384-token blocks); CPU transfer + atomic np.save of [N,128] fp16 keys; "
    "block BM25 (E.BM25Index over blocks.parquet); whole-corpus DocBM25 (all data/extracted). "
    "EXCLUDED: PDF extraction; model/head loading; optional warmup; disk hidden comparison; "
    "failed OOM retry time (tracked in oom_wasted_s); failed docs. Wall-clock with cuda.synchronize()."
)


def _process_priority() -> str:
    """Elevate process priority to HIGH (Windows) and return the observed class."""
    if os.name != "nt":
        return "not measured (non-Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00000080)
        observed = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"not measured ({type(e).__name__})"
    if observed == 0:
        return "unread"
    if observed == 0x00000080:
        return "high"
    if observed == 0x00000020:
        return "normal"
    return f"other ({observed:#x})"


def dev_doc_ids(questions_path: Path) -> list[str]:
    seen: dict[str, None] = {}
    for line in questions_path.read_text("utf-8").splitlines():
        if line.strip():
            seen.setdefault(json.loads(line)["doc_id"], None)
    return sorted(seen)


def strata_processes() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def _sync() -> None:
    import torch

    torch.cuda.synchronize()


def _now() -> float:
    _sync()
    return time.perf_counter()


def doc_keys(bb, head, dt, ids: np.ndarray, window: int, overlap: int, t: dict):
    """Compute fp16 ``[N, d_I]`` keys on GPU for ``ids`` using sliding windows."""
    import torch

    from cr.train.hidden import window_plan

    n = len(ids)
    plan = window_plan(n, window, overlap)
    out = torch.empty((n, head.dim), dtype=torch.float16, device="cuda")
    with torch.no_grad():
        for start, end, keep in plan:
            t0 = _now()
            try:
                x = torch.from_numpy(ids[start:end].astype(np.int64)).unsqueeze(0).cuda()
                h = bb.encode(x)[0]
            finally:
                t["backbone"] += _now() - t0
            t1 = _now()
            zone = h[keep - start :]
            for i in range(0, zone.shape[0], KEY_BLOCK):
                k = head.keys(zone[i : i + KEY_BLOCK].to(dt)).to(torch.float16)
                out[keep + i : keep + i + k.shape[0]] = k
            t["keys"] += _now() - t1
            del x, h, zone
            bb._captured.pop("h", None)
    return out, len(plan)


def keys_with_fallback(bb, head, dt, ids: np.ndarray, window: int, overlap: int) -> dict:
    """Compute keys at ``window``; retry at ``FALLBACK_WINDOW`` on OOM."""
    import torch

    t: dict[str, float] = {"backbone": 0.0, "keys": 0.0}
    try:
        keys, n_win = doc_keys(bb, head, dt, ids, window, overlap, t)
        return {
            "keys": keys,
            "n_windows": n_win,
            "window_used": window,
            "fallback": False,
            "t": t,
            "wasted_s": 0.0,
            "error": None,
        }
    except torch.OutOfMemoryError as e:
        err = f"OOM at {window}: {str(e)[:120]}"
    wasted = t["backbone"] + t["keys"]
    bb._captured.pop("h", None)
    torch.cuda.empty_cache()
    if len(ids) <= FALLBACK_WINDOW or window <= FALLBACK_WINDOW:
        return {
            "keys": None,
            "n_windows": 0,
            "window_used": window,
            "fallback": False,
            "t": t,
            "wasted_s": wasted,
            "error": err,
        }
    t2: dict[str, float] = {"backbone": 0.0, "keys": 0.0}
    try:
        keys, n_win = doc_keys(bb, head, dt, ids, FALLBACK_WINDOW, overlap, t2)
    except torch.OutOfMemoryError as e:
        bb._captured.pop("h", None)
        torch.cuda.empty_cache()
        return {
            "keys": None,
            "n_windows": 0,
            "window_used": FALLBACK_WINDOW,
            "fallback": True,
            "t": t2,
            "wasted_s": wasted + t2["backbone"] + t2["keys"],
            "error": f"{err}; OOM at {FALLBACK_WINDOW}: {str(e)[:120]}",
        }
    return {
        "keys": keys,
        "n_windows": n_win,
        "window_used": FALLBACK_WINDOW,
        "fallback": True,
        "t": t2,
        "wasted_s": wasted,
        "error": None,
    }


def compare_keys(hidden_dir: Path, head, d: str, n: int, text: str, keys_file: Path) -> dict:
    """Compare saved keys against ``E.compute_keys`` on cached disk hidden states."""
    import torch

    from cr.train import data as D
    from cr.train import fast_eval as E
    from cr.train import hidden as H

    man = H.read_manifest(hidden_dir)
    docs_map = man.get("documents") or man.get("documenti", {})
    entry = docs_map.get(d)
    if entry is None or not (hidden_dir / f"{d}.npy").is_file():
        return {"status": "not comparable: missing hidden states"}
    exp_sha = entry.get("sha256_text") or entry.get("sha256_testo")
    exp_tok = entry["n_tokens"] if "n_tokens" in entry else entry.get("n_token")
    if exp_sha != D.sha256_text(text) or exp_tok != n:
        return {"status": "not comparable: text or n_tokens mismatch against manifest"}
    if n == 0:
        return {"status": "empty document"}
    corpus = E.DevCorpus(
        hidden_dir, [d], np.array([0, 0], dtype=np.int64), [], np.zeros(0, dtype=bool), {}
    )
    with torch.no_grad():
        ref = E.compute_keys(head, corpus, "cuda").float()
    prod = torch.from_numpy(np.load(keys_file)).to("cuda").float()
    if prod.shape != ref.shape:
        return {"status": f"shape mismatch: {tuple(prod.shape)} vs {tuple(ref.shape)}"}
    diff = (prod - ref).abs()
    max_abs = float(diff.max())
    max_ref = float(ref.abs().max())
    return {
        "status": "ok",
        "n_tokens": n,
        "manifest_window": entry.get("window_used") or entry.get("finestra_usata"),
        "max_abs_error": max_abs,
        "max_rel_error": max_abs / max(max_ref, 1e-12),
        "exact_fraction": float((prod == ref).float().mean()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="runs/2026-11-26-<name>/")
    p.add_argument("--questions", default=str(DEV_QUESTIONS), help="jsonl to derive dev doc_ids")
    p.add_argument("--doc", nargs="*", help="specific doc_ids only")
    p.add_argument("--window", type=int, default=None, help="default config long_doc_window")
    p.add_argument("--overlap", type=int, default=None, help="default config long_doc_overlap")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--copy", default=str(COPY_L12), help="truncated backbone checkpoint")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--out-keys", default=None, help="default runs/2026-11-26-<name>/keys")
    p.add_argument("--warmup", action="store_true", help="discarded 8192-token forward warmup")
    p.add_argument("--compare-hidden-dir", default=None, help="optional cached hidden dir to verify")
    a = p.parse_args(argv)

    priority = _process_priority()
    print("process priority:", priority, flush=True)
    if priority != "high":
        print("WARNING: non-high priority. OBSERVED: " + priority.upper(), flush=True)

    import pyarrow.parquet  # noqa: F401
    import torch
    from transformers import AutoTokenizer

    import cr
    from cr.eval import difficulty  # noqa: F401
    from cr.gpu_guard import reject_if_strata_active
    from cr.indexer.head import IndexerHead
    from cr.model.backbone import Backbone
    from cr.train import data as D
    from cr.train import fast_eval as E
    from cr.train import hidden as H
    from final_system import DocBM25

    found = strata_processes()
    if found:
        print("Strata/llama-server running: aborting GPU job.\n" + "\n".join(found))
        return 3
    reject_if_strata_active("production_benchmark.py")

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    window = a.window or bcfg.long_doc_window
    overlap = a.overlap if a.overlap is not None else bcfg.long_doc_overlap
    docs = a.doc or dev_doc_ids(Path(a.questions))
    out = ROOT / "runs" / f"2026-11-26-{a.name}"
    out_keys = Path(a.out_keys) if a.out_keys else out / "keys"
    out_keys.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    bb = Backbone.from_copy(a.copy, device="cuda", attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"ERROR: attn_implementation={impl}, requested {a.attn}", file=sys.stderr)
        return 4
    head = IndexerHead.from_config(cfg).to("cuda")
    st = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    weights_mib = round(torch.cuda.memory_allocated() / 2**20)
    print(
        f"backbone L={bb.L} attn={impl}, head loaded ({dt}), window {window}, "
        f"overlap {overlap}, {len(docs)} documents",
        flush=True,
    )

    if a.warmup:
        tok("warmup", add_special_tokens=False)
        with torch.no_grad():
            x = torch.randint(0, bb.embed_tokens.num_embeddings, (1, WARMUP_TOKENS), device="cuda")
            head.keys(bb.encode(x)[0].to(dt))
        bb._captured.pop("h", None)
        _sync()
        print("warmup done (untimed)", flush=True)

    documents: list[dict] = []
    failed: dict[str, dict] = {}
    ok: list[str] = []
    offsets: list[np.ndarray] = []
    excluded: list[np.ndarray] = []
    bounds: list[int] = [0]
    timers = {"tokenization": 0.0, "backbone": 0.0, "head_keys": 0.0, "write_keys": 0.0}
    oom_wasted = 0.0
    peak_alloc = 0
    peak_reserved = 0
    t_start = _now()
    for d in docs:
        t_doc = _now()
        t0 = _now()
        doc = D.DocumentCache(tok).get(d)
        t_tok = _now() - t0
        n = len(doc.ids)

        torch.cuda.reset_peak_memory_stats()
        r = keys_with_fallback(bb, head, dt, doc.ids, window, overlap)
        peak_doc = torch.cuda.max_memory_allocated()
        peak_alloc = max(peak_alloc, peak_doc)
        peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
        oom_wasted += r["wasted_s"]
        if r["keys"] is None:
            failed[d] = {"n_tokens": n, "error": r["error"]}
            print(f"  {d}: FAILED ({n} tok): {r['error']}", flush=True)
            continue
        if r["fallback"]:
            print(f"  {d}: OOM at {window}, fallback to {FALLBACK_WINDOW}", flush=True)

        keys = r["keys"]
        t0 = _now()
        arr = keys.cpu().numpy()
        if arr.shape != (n, head.dim) or arr.dtype != np.float16:
            raise RuntimeError(f"{d}: keys {arr.shape} {arr.dtype}, expected ({n}, {head.dim}) float16")
        keys_file = out_keys / f"{d}.keys.npy"
        H.write_npy_atomic(keys_file, arr)
        t_write = _now() - t0
        key_bytes = keys_file.stat().st_size

        t_bb = r["t"]["backbone"]
        t_k = r["t"]["keys"]
        timers["tokenization"] += t_tok
        timers["backbone"] += t_bb
        timers["head_keys"] += t_k
        timers["write_keys"] += t_write
        rec = {
            "doc_id": d,
            "n_tokens": n,
            "n_chars": doc.n_chars,
            "n_windows": r["n_windows"],
            "window_used": r["window_used"],
            "oom_fallback": r["fallback"],
            "t_tokenization_s": round(t_tok, 4),
            "t_backbone_s": round(t_bb, 4),
            "t_head_keys_s": round(t_k, 4),
            "t_write_keys_s": round(t_write, 4),
            "t_total_s": round(t_tok + t_bb + t_k + t_write, 4),
            "t_wall_s": round(_now() - t_doc, 4),
            "oom_wasted_s": round(r["wasted_s"], 4),
            "peak_MiB": round(peak_doc / 2**20),
            "key_bytes": key_bytes,
        }
        documents.append(rec)
        ok.append(d)
        offsets.append(doc.offsets)
        excluded.append(doc.excluded)
        bounds.append(bounds[-1] + n)
        print(
            f"  {d}: {n} tok, {r['n_windows']} wins, tok {t_tok:.2f} s, "
            f"bb {t_bb:.2f} s, keys {t_k:.3f} s, write {t_write:.3f} s, peak {rec['peak_MiB']} MiB",
            flush=True,
        )
        del keys, arr, doc, r

    if not ok:
        print("no documents processed", flush=True)
        return 1

    texts = {d: D.read_text(d) for d in ok}
    corpus = E.DevCorpus(
        out_keys,
        ok,
        np.asarray(bounds, dtype=np.int64),
        offsets,
        np.concatenate(excluded) if excluded else np.zeros(0, dtype=bool),
        texts,
    )
    t0 = _now()
    index = E.BM25Index(corpus, E.block_pieces(corpus))
    t_bm_blocks = _now() - t0
    t0 = _now()
    bmdoc = DocBM25(ROOT / "data" / "extracted")
    t_bm_docs = _now() - t0
    wall = _now() - t_start

    n_tok = bounds[-1]
    indexing = {
        "tokenization": round(timers["tokenization"], 3),
        "backbone": round(timers["backbone"], 3),
        "head_keys": round(timers["head_keys"], 3),
        "write_keys": round(timers["write_keys"], 3),
        "block_bm25_index": round(t_bm_blocks, 3),
        "doc_bm25_index": round(t_bm_docs, 3),
    }
    indexing["TOTAL"] = round(sum(indexing.values()), 3)
    tok_per_s = {k: (round(n_tok / v, 1) if v > 0 else None) for k, v in indexing.items()}

    comparison = None
    summary = {}
    if a.compare_hidden_dir:
        hid = Path(a.compare_hidden_dir)
        comparison = {}
        for rec in documents:
            d = rec["doc_id"]
            comparison[d] = compare_keys(hid, head, d, rec["n_tokens"], texts[d], out_keys / f"{d}.keys.npy")
        passed = [v for v in comparison.values() if v.get("status") == "ok"]
        summary = {
            "n_compared": len(passed),
            "n_not_comparable": len(comparison) - len(passed),
            "max_abs_error": max((v["max_abs_error"] for v in passed), default=None),
            "max_rel_error": max((v["max_rel_error"] for v in passed), default=None),
        }
        print("hidden comparison:", summary, flush=True)

    timings = {
        "process_priority": priority,
        "corpus_tokens": n_tok,
        "n_docs": len(ok),
        "n_docs_failed": len(failed),
        "failed": failed,
        "window": window,
        "overlap": overlap,
        "fallback_window": FALLBACK_WINDOW,
        "n_docs_oom_fallback": sum(1 for r in documents if r["oom_fallback"]),
        "warmup": a.warmup,
        "indexing_s": indexing,
        "tokens_per_s": tok_per_s,
        "indexing_wall_s": round(wall, 3),
        "oom_wasted_s": round(oom_wasted, 3),
        "vram_allocated_mib": round(peak_alloc / 2**20),
        "vram_reserved_mib": round(peak_reserved / 2**20),
        "weights_mib": weights_mib,
        "keys_size_GiB": round(sum(r["key_bytes"] for r in documents) / 2**30, 4),
        "n_docs_bm25": len(bmdoc.docs),
        "n_block_pieces": len(index.pieces),
        "documents": documents,
        "note": NOTE,
    }
    if comparison is not None:
        timings["hidden_comparison"] = {"per_doc": comparison, "summary": summary}
    out.mkdir(parents=True, exist_ok=True)
    (out / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(indexing, ensure_ascii=False, indent=1), flush=True)
    print(f"tokens {n_tok}, docs {len(ok)}, failed {len(failed)}", flush=True)
    print("record:", out)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
