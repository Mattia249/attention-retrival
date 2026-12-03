#!/usr/bin/env python
"""Layer-L (L = 12) hidden states via BLOCKWISE PREFILL (VRAM bounded by block, not doc).

Alternative to ``scripts/hidden_dev.py`` (monolithic forward per window, OOM past ~190K
tokens): processes each document in ``--block``-token chunks with cache (DeltaNet state +
K/V of the 3 full-attention layers), producing output equivalent to the monolithic forward
(``cr.model.prefill``). Matches ``cr.train.hidden`` format: ``<doc_id>.npy`` (uint16 =
bfloat16 bits, [N, 1024]), ``<doc_id>.offsets.npy`` (int32 [N, 2]), ``manifest.json``.
Resumable.

Beyond 262,144 tokens (``max_position_embeddings``), choose policy via ``--over-limit``:
  error        (default) document goes to ``failed`` with an explicit message
  windows      independent streams of ``--max-window`` tokens with ``--overlap`` token
               overlap; overlapped tokens keep the copy from the earlier window
  extrapolate  single stream past the limit (unknown quality: verify before using)

Defaults to ``data/hidden/qwen3.5-0.8b-L12-blocks-v1/``. REFUSES the directories of
``hidden_dev.py`` (``qwen3.5-0.8b-L12`` and ``train51-qwen3.5-0.8b-L12``) to avoid
overwriting them. Aborts if Strata/llama-server is running (``cr.gpu_guard``).

Usage::

    python scripts/hidden_blocks.py --doc 0704eff86e303236 --out /tmp/probe
    python scripts/hidden_blocks.py --questions data/synth/eval-train51/train51.jsonl \\
        --doc 03ccdafe63c4946a 38687e6731abe1a4 --over-limit windows \\
        --out data/hidden/train51-qwen3.5-0.8b-L12-blocks-v1
"""

from __future__ import annotations

import argparse
import json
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
OUT_DEFAULT = ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12-blocks-v1"
PROTECTED_DIRS = (
    ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12",
    ROOT / "data" / "hidden" / "train51-qwen3.5-0.8b-L12",
)
MEMORY_FRACTION = 0.9  # fail-fast: without a cap WDDM spills VRAM to RAM and crawls
METHOD_KEYS = (
    "method",
    "block",
    "over_limit",
    "position_limit",
    "window",
    "overlap",
)


def doc_ids_from_questions(questions: Path) -> list[str]:
    seen: dict[str, None] = {}
    for line in questions.read_text("utf-8").splitlines():
        if line.strip():
            seen.setdefault(json.loads(line)["doc_id"], None)
    return sorted(seen)


def strata_processes() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def is_entry_valid(entry: dict | None, sha_text: str, method: dict, f_h: Path, f_o: Path) -> bool:
    """Whether the doc is already computed with THIS method (same text, block, policy, window)."""
    if not entry:
        return False
    n_tok = entry.get("n_tokens") if "n_tokens" in entry else entry.get("n_token", 0)
    # Below the position limit the policy has no effect, so it does not invalidate the cache
    keys = [
        k
        for k in METHOD_KEYS
        if k != "over_limit" or n_tok > method["position_limit"]
    ]
    stored_sha = entry.get("sha256_text") or entry.get("sha256_testo")
    return bool(
        stored_sha == sha_text
        and all(entry.get(k) == method[k] for k in keys)
        and f_h.is_file()
        and f_o.is_file()
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--questions", default=str(DEV_QUESTIONS), help="jsonl file to read doc_ids from")
    p.add_argument("--doc", nargs="*", help="only process these doc_ids")
    p.add_argument("--out", default=str(OUT_DEFAULT))
    p.add_argument("--copy", default=str(COPY_L12), help="truncated backbone copy")
    p.add_argument("--block", type=int, default=8192, help="tokens per block (multiple of 64)")
    p.add_argument("--over-limit", choices=("error", "extrapolate", "windows"), default="error")
    p.add_argument("--max-window", type=int, default=262144)
    p.add_argument("--overlap", type=int, default=32768)
    p.add_argument("--attention", choices=("auto", "sdpa", "manual"), default="auto")
    p.add_argument("--attn", default="sdpa", help="attn_implementation at model load")
    p.add_argument("--device", default="cuda", help="cuda (default) or cpu (small tests only)")
    p.add_argument("--extracted", default=None)
    p.add_argument("--count-only", action="store_true", help="only count tokens per doc (CPU)")
    a = p.parse_args(argv)

    import numpy as np

    import cr
    from cr.model import prefill as PF
    from cr.train import data as D
    from cr.train import hidden as H

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    docs = a.doc or doc_ids_from_questions(Path(a.questions))
    out_dir = Path(a.out)
    if out_dir.resolve() in {c.resolve() for c in PROTECTED_DIRS}:
        print(f"{out_dir}: belongs to hidden_dev.py; refusing to overwrite. Use another --out.")
        return 5
    if a.block % PF.CHUNK_GDN:
        print(f"WARNING: --block {a.block} is not a multiple of {PF.CHUNK_GDN}", file=sys.stderr)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    cache = D.DocumentCache(tok, extracted=a.extracted)

    if a.count_only:
        limit = 262144
        tot = over = 0
        for d in docs:
            n = len(cache.get(d).ids)
            tot += n
            over += n > limit
            print(f"  {d}: {n} tokens{'  (over limit)' if n > limit else ''}")
        print(f"{len(docs)} documents, {tot} tokens, {over} over {limit}")
        return 0

    cuda = a.device.startswith("cuda")
    if cuda:
        from cr.gpu_guard import reject_if_strata_active

        found = strata_processes()
        if found:
            print("Strata/llama-server running: no GPU jobs allowed.\n" + "\n".join(found))
            return 3
        reject_if_strata_active("hidden_blocks.py")

    import torch

    from cr.model.backbone import Backbone

    out_dir.mkdir(parents=True, exist_ok=True)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    t0 = time.perf_counter()
    bb = Backbone.from_copy(a.copy, device=a.device, attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"WARNING: attn_implementation={impl}, requested {a.attn}", file=sys.stderr)
        return 4
    limit = int(bb.text_model.config.max_position_embeddings)
    print(
        f"backbone L={bb.L} attn={impl} loaded in {time.perf_counter() - t0:.1f} s; "
        f"block {a.block}, attention {a.attention}, position limit {limit}, "
        f"over_limit={a.over_limit}",
        flush=True,
    )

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
                "copy": Path(a.copy).name,
            },
            "tokenizer": {"repo": bcfg.model, "revision": bcfg.revision},
            "on_disk_dtype": H.ON_DISK_DTYPE,
            "hidden": H.HIDDEN,
            "method": PF.METHOD,
            "block": a.block,
            "over_limit": a.over_limit,
            "position_limit": limit,
            "max_window": a.max_window,
            "overlap": a.overlap,
        }
    )
    manifest.setdefault("documents", {})
    manifest.setdefault("failed", {})
    done_count = new_count = 0
    for d in docs:
        text = cache.text(d)
        sha_text = D.sha256_text(text)
        doc = cache.get(d)
        n = len(doc.ids)
        method = PF.describe_method(
            block=a.block,
            over_limit=a.over_limit,
            n_tokens=n,
            limit=limit,
            max_window=a.max_window,
            overlap=a.overlap,
            attention=a.attention,
        )
        f_h, f_o = out_dir / f"{d}.npy", out_dir / f"{d}.offsets.npy"
        if is_entry_valid(manifest["documents"].get(d), sha_text, method, f_h, f_o):
            done_count += 1
            continue
        if n > limit and a.over_limit == "error":
            manifest["failed"][d] = {
                "n_tokens": n,
                "error": f"exceeds position limit ({limit}): pass --over-limit",
            }
            H.write_manifest(out_dir, manifest)
            print(f"  {d}: SKIPPED ({n} tokens over {limit}, --over-limit error)", flush=True)
            continue
        if cuda:
            torch.cuda.empty_cache()

        def progress(done_b: int, total: int, d=d) -> None:
            if done_b % 16 == 0 or done_b == total:
                print(f"    {d}: block {done_b}/{total}", flush=True)

        try:
            h, st = PF.encode_blocks_with_stats(
                bb,
                doc.ids,
                block=a.block,
                over_limit=a.over_limit,
                max_window=a.max_window,
                overlap=a.overlap,
                limit=limit,
                attention=a.attention,
                progress=progress,
            )
        except torch.OutOfMemoryError as e:
            if cuda:
                torch.cuda.empty_cache()
            manifest["failed"][d] = {"n_tokens": n, "error": f"OOM: {str(e)[:120]}"}
            H.write_manifest(out_dir, manifest)
            print(f"  {d}: FAILED (OOM, {n} tokens)", flush=True)
            continue
        H.write_npy_atomic(f_h, H.from_torch_bf16(h))
        H.write_npy_atomic(f_o, doc.offsets.astype(np.int32))
        manifest["documents"][d] = {
            "n_tokens": n,
            "n_chars": doc.n_chars,
            **method,
            "window_used": method["window"],
            "seconds": round(st.seconds, 2),
            "peak_MiB": None if st.peak_MiB is None else round(st.peak_MiB),
            "sha256_hidden": H.sha256_file(f_h),
            "sha256_offsets": H.sha256_file(f_o),
            "sha256_text": sha_text,
        }
        manifest["failed"].pop(d, None)
        H.write_manifest(out_dir, manifest)
        new_count += 1
        peak_str = "" if st.peak_MiB is None else f", peak {st.peak_MiB:.0f} MiB"
        print(
            f"  {d}: {n} tokens, {st.n_blocks} blocks, {st.n_streams} streams, "
            f"{st.seconds:.1f} s ({n / max(st.seconds, 1e-9):.0f} tok/s){peak_str}",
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
