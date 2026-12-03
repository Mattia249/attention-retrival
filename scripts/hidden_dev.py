#!/usr/bin/env python
"""Layer-L (L = 12) hidden states for the 51 dev-p2r1 documents (M3-S10-T4), cached once on disk.

One forward pass per document; if a document exceeds ``--window`` tokens (default
``long_doc_window`` in configs/backbone.yaml, 200K), the pass uses sliding windows with
``--overlap`` tokens (4K) and keeps a single copy of each overlapped token (from the
earlier window). If a window OOMs, the document is retried with ``--fallback-window``
(131,072: max measured with sdpa at L = 12 on 3090, runs/2026-11-23-throughput-encode)
and the manifest records the window size used.

Writes to ``data/hidden/qwen3.5-0.8b-L12/``: ``<doc_id>.npy`` (uint16 = bfloat16 bits,
[N, 1024]), ``<doc_id>.offsets.npy`` (int32 [N, 2], char offsets in text.txt),
``manifest.json``. Resumable: skips documents with both files and matching manifest entry.

Usage::

    python scripts/hidden_dev.py                       # all 51 documents
    python scripts/hidden_dev.py --doc 77353be2be9cdebc 1434723f5ac49636 --out /tmp/probe

Aborts if Strata/llama-server is running (``cr.gpu_guard``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

DEV_QUESTIONS = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
_COPY_NAME = "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
COPY_L12 = (
    ROOT / "resources" / "truncated" / _COPY_NAME
    if (ROOT / "resources" / "truncated" / _COPY_NAME).is_file()
    else ROOT / "resources" / "troncati" / _COPY_NAME
)
MEMORY_FRACTION = 0.9  # fail-fast: without a cap WDDM spills VRAM to RAM and crawls


def dev_doc_ids(questions: Path = DEV_QUESTIONS) -> list[str]:
    seen: dict[str, None] = {}
    for line in questions.read_text("utf-8").splitlines():
        if line.strip():
            seen.setdefault(json.loads(line)["doc_id"], None)
    return sorted(seen)


def _process_priority() -> str:
    """Raise own process priority to HIGH (Windows) and return the observed class.

    ``SetPriorityClass`` can fail without privileges: always read back via
    ``GetPriorityClass`` and record the observed value rather than the requested one.
    """
    if os.name != "nt":
        return "not measured (non-Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        # Handle typed as HANDLE: without restype/argtypes ctypes truncates pseudo-handle (-1) to int
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00000080)  # HIGH_PRIORITY_CLASS
        observed = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"not measured ({type(e).__name__})"
    if observed == 0:
        return "unread"
    if observed == 0x00000080:
        return "high"
    if observed == 0x00000020:  # NORMAL_PRIORITY_CLASS
        return "normal"
    return f"other ({observed:#x})"


def strata_processes() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def encode_document(bb, ids, window: int, overlap: int):
    """Return ``(out, n_windows, timings)`` with uint16 [N, 1024] bits for ``ids`` (int32 [N]).

    ``timings`` (seconds): ``forward`` (sum of ``bb.encode`` calls, synchronized after
    each) and ``conversion`` (bf16 -> uint16, GPU->CPU copy, and array write). H2D
    transfer of ``ids`` is excluded from both.
    """
    import numpy as np
    import torch

    from cr.train.hidden import HIDDEN, from_torch_bf16, window_plan

    n = len(ids)
    out = np.empty((n, HIDDEN), dtype=np.uint16)
    plan = window_plan(n, window, overlap)
    t_forward = t_conversion = 0.0
    for start, end, keep_from in plan:
        x = torch.from_numpy(ids[start:end].astype(np.int64)).unsqueeze(0).cuda()
        t0 = time.perf_counter()
        h = bb.encode(x)[0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        out[keep_from:end] = from_torch_bf16(h[keep_from - start :])
        t_conversion += time.perf_counter() - t1
        t_forward += t1 - t0
        del x, h
    return out, len(plan), {"forward": t_forward, "conversion": t_conversion}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--questions", default=str(DEV_QUESTIONS))
    p.add_argument("--doc", nargs="*", help="only process these doc_ids (test)")
    p.add_argument("--out", default=None, help="default data/hidden/qwen3.5-0.8b-L12")
    p.add_argument("--copy", default=str(COPY_L12), help="truncated backbone copy")
    p.add_argument("--window", type=int, default=None, help="default long_doc_window (config)")
    p.add_argument("--overlap", type=int, default=None, help="default long_doc_overlap")
    p.add_argument("--fallback-window", type=int, default=131072)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--extracted", default=None)
    p.add_argument("--count-only", action="store_true", help="only count tokens per doc (CPU)")
    p.add_argument(
        "--warmup",
        action="store_true",
        help="discarded 8192-token forward before loop (excludes first-forward overhead)",
    )
    p.add_argument(
        "--no-empty-cache",
        action="store_true",
        help="do not call torch.cuda.empty_cache() before each document",
    )
    a = p.parse_args(argv)
    priority = _process_priority()  # before loading any model
    print("process priority (observed):", priority, flush=True)
    if priority != "high":
        print("WARNING: timing under normal priority", flush=True)

    import numpy as np

    import cr
    from cr.train import data as D
    from cr.train import hidden as H

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    window = a.window or bcfg.long_doc_window
    overlap = a.overlap if a.overlap is not None else bcfg.long_doc_overlap
    docs = a.doc or dev_doc_ids(Path(a.questions))
    out_dir = Path(a.out) if a.out else ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12"
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    cache = D.DocumentCache(tok, extracted=a.extracted)

    if a.count_only:
        tot = 0
        long_counts = {window: 0, a.fallback_window: 0}
        for d in docs:
            n = len(cache.get(d).ids)
            tot += n
            for w in long_counts:
                long_counts[w] += n > w
        print(f"{len(docs)} documents, {tot} tokens, {tot * 2048 / 2**30:.2f} GiB of hidden states")
        print("documents requiring windowing:", long_counts)
        return 0

    from cr.gpu_guard import reject_if_strata_active

    found = strata_processes()
    if found:
        print("Strata/llama-server running: no GPU jobs allowed.\n" + "\n".join(found))
        return 3
    reject_if_strata_active("hidden_dev.py")

    import torch

    from cr.model.backbone import Backbone

    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    t0 = time.perf_counter()
    bb = Backbone.from_copy(a.copy, device="cuda", attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"WARNING: attn_implementation={impl}, requested {a.attn}", file=sys.stderr)
        return 4
    load_s = time.perf_counter() - t0
    print(f"backbone L={bb.L} attn={impl} loaded in {load_s:.1f} s", flush=True)

    manifest = H.read_manifest(out_dir)
    if "documenti" in manifest and "documents" not in manifest:
        manifest["documents"] = manifest.pop("documenti")
    if "falliti" in manifest and "failed" not in manifest:
        manifest["failed"] = manifest.pop("falliti")
    manifest.update(
        {
            "backbone": {
                "repo": bcfg.model,
                "revision": bcfg.revision,
                "layer": bb.L,
                "dtype": bcfg.dtype,
                "attn_impl": impl,
                "copy": str(Path(a.copy).name),
            },
            "tokenizer": {"repo": bcfg.model, "revision": bcfg.revision},
            "on_disk_dtype": H.ON_DISK_DTYPE,
            "hidden": H.HIDDEN,
            "window": window,
            "fallback_window": a.fallback_window,
            "overlap": overlap,
            "process_priority": priority,
            "empty_cache_per_document": not a.no_empty_cache,
        }
    )
    manifest.setdefault("documents", {})
    manifest.setdefault("failed", {})
    if a.warmup:
        x = torch.randint(0, 1000, (1, 8192)).cuda()
        t0 = time.perf_counter()
        bb.encode(x)  # discarded forward: excludes first-forward overhead from timings
        torch.cuda.synchronize()
        print(f"warmup: 8192 tokens (discarded) in {time.perf_counter() - t0:.2f} s", flush=True)
        del x
    done_count = new_count = 0
    for d in docs:
        text = cache.text(d)
        sha_text = D.sha256_text(text)
        entry = manifest["documents"].get(d)
        f_h, f_o = out_dir / f"{d}.npy", out_dir / f"{d}.offsets.npy"
        entry_sha = (entry.get("sha256_text") or entry.get("sha256_testo")) if entry else None
        if entry and entry_sha == sha_text and f_h.is_file() and f_o.is_file():
            done_count += 1
            continue
        doc = cache.get(d)
        n = len(doc.ids)
        if not a.no_empty_cache:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        used_win = window
        # Partial timings cover only the successful attempt; ``seconds`` includes any OOM retry
        try:
            try:
                h, n_win, timings = encode_document(bb, doc.ids, used_win, overlap)
            except torch.OutOfMemoryError:
                if n <= a.fallback_window:
                    raise
                torch.cuda.empty_cache()
                used_win = a.fallback_window
                print(f"  {d}: OOM at {window}, falling back to {used_win}", flush=True)
                h, n_win, timings = encode_document(bb, doc.ids, used_win, overlap)
        except torch.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            manifest["failed"][d] = {"n_tokens": n, "error": f"OOM: {str(e)[:120]}"}
            H.write_manifest(out_dir, manifest)
            print(f"  {d}: FAILED (OOM, {n} tokens)", flush=True)
            continue
        torch.cuda.synchronize()
        sec = time.perf_counter() - t1
        peak = torch.cuda.max_memory_allocated() / 2**20
        t2 = time.perf_counter()
        H.write_npy_atomic(f_h, h)
        H.write_npy_atomic(f_o, doc.offsets.astype(np.int32))
        t3 = time.perf_counter()
        sha_h, sha_o = H.sha256_file(f_h), H.sha256_file(f_o)
        t4 = time.perf_counter()
        manifest["documents"][d] = {
            "n_tokens": n,
            "n_chars": doc.n_chars,
            "n_windows": n_win,
            "window_used": used_win if n_win > 1 else None,
            "seconds": round(sec, 2),
            "peak_MiB": round(peak),
            "sha256_hidden": sha_h,
            "sha256_offsets": sha_o,
            "sha256_text": sha_text,
            "t_forward": round(timings["forward"], 3),
            "t_conversion": round(timings["conversion"], 3),
            "t_write_npy": round(t3 - t2, 3),
            "t_sha256": round(t4 - t3, 3),
        }
        manifest["failed"].pop(d, None)
        H.write_manifest(out_dir, manifest)
        new_count += 1
        print(
            f"  {d}: {n} tokens, {n_win} windows, {sec:.1f} s ({n / sec:.0f} tok/s), "
            f"peak {peak:.0f} MiB | forward {timings['forward']:.1f} s, "
            f"conversion {timings['conversion']:.1f} s, npy {t3 - t2:.1f} s, sha256 {t4 - t3:.1f} s",
            flush=True,
        )
        del h
    entries = manifest["documents"]
    manifest["n_documents"] = len(entries)
    manifest["n_tokens"] = sum(
        v.get("n_tokens") if "n_tokens" in v else v.get("n_token", 0) for v in entries.values()
    )
    manifest["n_windowed_documents"] = sum(
        1
        for v in entries.values()
        if (v.get("n_windows") if "n_windows" in v else v.get("n_finestre", 1)) > 1
    )
    H.write_manifest(out_dir, manifest)
    print(
        f"computed {new_count}, already cached {done_count}, failed {len(manifest['failed'])}; "
        f"total tokens {manifest['n_tokens']}, windowed documents {manifest['n_windowed_documents']}"
    )
    return 1 if manifest["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
