#!/usr/bin/env python
"""Compile a corpus manifest (e.g. ``data/eval/golden_v1/corpus_20m.json``) into a ``HyperIndex``.

Usage:
    .venv/Scripts/python.exe scripts/hyper_index.py \
        --manifest data/eval/golden_v1/corpus_20m.json \
        --out index/hyper_golden_20m \
        --use-heron --build-colbert
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    from cr.hyper.compiler import CompilerConfig, HyperCorpusCompiler, load_corpus_manifest_docs
    from cr.hyper.visual_index import NullVisualBackend, Qwen35LocalVLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/eval/golden_v1/corpus_20m.json")
    p.add_argument("--extracted-dir", default="data/extracted")
    p.add_argument("--out", default="index/hyper_golden_20m")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument(
        "--use-heron", action="store_true", help="Run docling-layout-heron GPU figure detector"
    )
    p.add_argument(
        "--use-vlm", action="store_true", help="Run offline Qwen3.5-0.8B VLM chart summarizer"
    )
    p.add_argument(
        "--build-colbert", action="store_true", help="Build mLateOn + FastPlaid multi-vector view"
    )
    p.add_argument(
        "--colbert-only",
        action="store_true",
        help="Build ONLY colbert/ on top of an already-compiled HyperIndex (--out)",
    )
    p.add_argument(
        "--bm25s-only",
        action="store_true",
        help="Build ONLY fast bm25s_units/ and bm25s_tables/ on an existing HyperIndex (--out)",
    )
    p.add_argument("--colbert-ckpt", default="models/built/colbert")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-words", action="store_true", help="Skip words.parquet x-column clustering")
    args = p.parse_args(argv)

    cfg = CompilerConfig(
        use_heron_layout=bool(args.use_heron),
        use_vlm_offline=bool(args.use_vlm),
        build_colbert=bool(args.build_colbert or args.colbert_only),
        colbert_ckpt=str(ROOT / args.colbert_ckpt),
        colbert_device=args.device,
    )
    if args.bm25s_only:
        print(f"[hyper-index] Building fast bm25s views on existing index: {args.out}", flush=True)
        compiler = HyperCorpusCompiler(cfg, visual_backend=NullVisualBackend())
        manifest = compiler.build_bm25s_for_existing_index(args.out)
        print("[hyper-index] Done:", json.dumps(manifest, indent=2), flush=True)
        return 0
    if args.colbert_only:
        print(f"[hyper-index] Building ColBERT view on existing index: {args.out}", flush=True)
        compiler = HyperCorpusCompiler(cfg, visual_backend=NullVisualBackend())
        manifest = compiler.build_colbert_for_existing_index(args.out)
        print("[hyper-index] Done:", json.dumps(manifest, indent=2), flush=True)
        return 0

    print(f"[hyper-index] Loading corpus manifest: {args.manifest}", flush=True)
    docs = load_corpus_manifest_docs(
        args.manifest,
        extracted_dir=args.extracted_dir,
        repo_root=ROOT,
        max_docs=args.max_docs,
        load_words=not args.no_words,
    )
    print(f"[hyper-index] Loaded {len(docs)} documents. Starting 4-view compilation...", flush=True)

    vlm = Qwen35LocalVLM(device=args.device) if args.use_vlm else NullVisualBackend()
    compiler = HyperCorpusCompiler(cfg, visual_backend=vlm)

    def _prog(i: int, total: int, did: str) -> None:
        if i == 1 or i == total or i % 10 == 0:
            print(f"[hyper-index] Compiled {i}/{total} ({did})", flush=True)

    manifest = compiler.compile(docs, args.out, progress_cb=_prog)
    print("[hyper-index] Done:", json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
