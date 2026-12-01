"""Query a persisted Attention-Retrieval knowledge base from CLI or interactive REPL.

Examples:
    python scripts/query_docs.py --kb ./kb --query "What is the termination fee?"
    python scripts/query_docs.py --kb ./kb --query "Qual e' l'EBITDA 2024?" --rerank
    python scripts/query_docs.py --kb ./kb --query "Penalty clause" --rerank --rerank-device cuda
    python scripts/query_docs.py --kb ./kb --interactive
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

from ar.engine import DocumentRetrievalEngine, QueryResult  # noqa: E402


def _print_result(res: QueryResult, *, max_preview: int = 800) -> None:
    mode = (
        f"Stage-1 CPU + Stage-2 Reranker ({res.reranker_device})"
        if res.used_reranker
        else "Stage-1 CPU (Phase A)"
    )
    lat = res.latency_ms
    print(
        f"\nQuery   : {res.query}\n"
        f"Mode    : {mode} | Docs: {res.doc_count} | "
        f"Passages: {len(res.passages)} ({res.total_tokens} tokens)\n"
        f"Latency : {lat['total']:.1f} ms "
        f"(q_enc={lat['query_encode']:.1f} ms, s1={lat['stage1_search']:.1f} ms, rr={lat['rerank']:.1f} ms)"
    )
    print("-" * 88)
    if not res.passages:
        print("No matching passages found.")
        return
    for p in res.passages:
        loc = f"doc={p.filename} ({p.doc_id})"
        if p.page_start is not None:
            pg = f"p.{p.page_start}" if p.page_start == p.page_end else f"pp.{p.page_start}-{p.page_end}"
            loc += f" | {pg}"
        if p.section_heading:
            loc += f" | section: {p.section_heading}"
        if p.unit_types:
            loc += f" | units: {','.join(p.unit_types)}"
        print(f"[{p.rank}] {loc} | {p.n_tokens} tok")
        txt = p.text if (max_preview <= 0 or len(p.text) <= max_preview) else (p.text[:max_preview] + "...")
        print(txt)
        print("-" * 88)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kb", type=Path, default=Path("kb"), help="Knowledge-base directory (default: ./kb)")
    p.add_argument("--query", "-q", type=str, default=None, help="Question to run")
    p.add_argument("--interactive", "-i", action="store_true", help="Interactive query shell")
    p.add_argument("--budget", type=int, default=2048, help="Token budget (default: 2048)")
    p.add_argument("--top-k", type=int, default=None, help="Optional max number of passages to return")
    p.add_argument("--doc-id", action="append", default=None, help="Restrict search to specific doc_id(s)")
    p.add_argument("--rerank", action="store_true", help="Enable opt-in Stage-2 cross-encoder reranker")
    p.add_argument(
        "--rerank-device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Device for opt-in reranker (default: cpu ONNX INT8)",
    )
    p.add_argument("--rerank-top-k", type=int, default=48, help="Candidates passed to reranker (default: 48)")
    p.add_argument("--rerank-max-length", type=int, default=320, help="Reranker max token length (default: 320)")
    p.add_argument("--s1-weight", type=float, default=0.45, help="Stage-1 fusion weight (default: 0.45)")
    p.add_argument("--n-threads", type=int, default=8, help="CPU threads (default: 8)")
    p.add_argument("--colbert-dir", type=Path, default=None)
    p.add_argument("--reranker-dir", type=Path, default=None)
    p.add_argument("--full-text", action="store_true", help="Do not truncate passage display")
    p.add_argument(
        "--raw-spans",
        action="store_true",
        help="Return raw token windows instead of expanding to complete logical units",
    )
    p.add_argument(
        "--max-unit-tokens",
        type=int,
        default=None,
        help="Max tokens for a single expanded logical unit (default: max(budget, 2048))",
    )
    p.add_argument("--json", action="store_true", help="Print JSON output")
    args = p.parse_args(argv)

    if not args.query and not args.interactive:
        p.error("Provide --query '...' or --interactive.")

    with DocumentRetrievalEngine(
        kb_dir=args.kb,
        colbert_dir=args.colbert_dir,
        reranker_dir=args.reranker_dir,
        n_threads=args.n_threads,
        preload_reranker=args.rerank,
        preload_reranker_device=args.rerank_device,
    ) as eng:
        def _run_one(q: str) -> None:
            res = eng.query(
                q,
                budget_tokens=args.budget,
                top_k=args.top_k,
                use_reranker=args.rerank,
                reranker_device=args.rerank_device,
                reranker_top_k=args.rerank_top_k,
                reranker_max_length=args.rerank_max_length,
                s1_weight=args.s1_weight,
                doc_ids=args.doc_id,
                complete_units=not args.raw_spans,
                max_unit_tokens=args.max_unit_tokens,
            )
            if args.json:
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            else:
                _print_result(res, max_preview=0 if args.full_text else 800)

        if args.query:
            _run_one(args.query)

        if args.interactive:
            st = eng.stats()
            print(
                f"Interactive mode | KB={st['kb_dir']} ({st['n_docs']} docs, {st['n_tokens']:,} tok) | "
                f"rerank={'ON (' + args.rerank_device + ')' if args.rerank else 'OFF'}"
            )
            print("Type a question and press Enter (empty line or Ctrl+C to quit).")
            while True:
                try:
                    line = input("\nquery> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not line or line.lower() in {"exit", "quit", ":q"}:
                    break
                _run_one(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
