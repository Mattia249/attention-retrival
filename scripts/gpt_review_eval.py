"""Phase-1 repair assembly and evaluation (plan: ``data/jobs/piano-workflow-gpt.md`` §§4, 6).

Subcommands (no model calls; read-only over ``OUT`` artifacts, write assembled outputs/reports):
  assemble  reads actions/rewrites/verify/judge and writes ``<prefix>.jsonl``, ``.discarded.jsonl``,
            and ``.edits.jsonl`` (negative controls excluded); prints counts.
  evaluate  writes ``<set>_report.json`` and ``<set>_report.md`` (known defects, clean items,
            controls, yield, costs, triage signals), computing states in memory without requiring
            ``assemble`` first.

Both commands tolerate missing phase files: unrun phases are reported as pending and unresolved
items stay ``pending``. Override paths with ``--out``, ``--dev``, and ``--extracted``.

``--tier NAME`` (default ``r1``): model tier variant. With ``r1``, inputs and outputs live directly
in ``OUT``; otherwise phase results are read from ``OUT/<NAME>/`` and outputs (assembled datasets,
reports) are written there. Shared inputs and the call registry stay in ``OUT``; reported costs are
filtered to the selected tier (the report also compares other tiers). If ``check_l1.jsonl`` (or
``controllo_l1.jsonl``) is present, the report includes the trivial-tier advisor section.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import repair as R  # noqa: E402
from cr.data import repair_assemble as A  # noqa: E402

DEV = ROOT / "data" / "synth" / "dev-p2-2026-11-24.jsonl"
EXTRACTED = ROOT / "data" / "extracted"
OUT = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24"
PREFIX = "dev-p2r1-2026-11-24"


def _common_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--set", choices=A.SETS, default="phase1")
    sp.add_argument(
        "--tier",
        choices=list(R.TIERS),
        default="r1",
        help="model tier variant: results live in OUT/<NAME>/ (r1: directly in OUT)",
    )
    sp.add_argument("--out", type=Path, default=OUT, help="repair pipeline directory")
    sp.add_argument("--dev", type=Path, default=DEV, help="original dev records jsonl")
    sp.add_argument(
        "--extracted", type=Path, default=EXTRACTED, help="directory with <doc_id>/text.txt"
    )


def _load(a: argparse.Namespace):
    """Return ``(outcomes, ordered_gids, originals_by_qid)`` or ``None`` if base inputs are missing."""
    try:
        outcomes = A.load_outcomes(a.out, a.tier)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return None
    if not a.dev.exists():
        print(f"ERROR: dev file not found: {a.dev}", file=sys.stderr)
        return None
    originals = {r["qid"]: r for r in A.read_jsonl(a.dev)}
    pos = {q: i for i, q in enumerate(originals)}
    gids = sorted(
        A.set_gids(a.set, outcomes),
        key=lambda g: (pos.get(outcomes.key[g]["qid"], len(pos)), g),
    )
    return outcomes, gids, originals


def _pending_phases(outcomes: A.Outcomes) -> None:
    for name, files in A.PHASE_FILES.items():
        n = outcomes.phase_rows(name)
        label = "/".join(files)
        print(f"  {name} ({label}): " + ("pending (missing file)" if n is None else f"{n} rows"))
    for w in outcomes.warnings:
        print(f"  warning: {w}")


def cmd_assemble(a: argparse.Namespace) -> int:
    loaded = _load(a)
    if loaded is None:
        return 2
    outcomes, gids, originals = loaded
    prefix = a.prefix or (PREFIX if a.set in ("all", "tutti") else f"{PREFIX}.{a.set}")
    assembled = A.assemble(
        gids,
        originals,
        outcomes.items,
        outcomes.key,
        outcomes.actions,
        outcomes.rewrites,
        outcomes.verifications,
        outcomes.judgments,
        A.doc_text_loader(a.extracted),
    )
    out_dir = A.tier_dir(a.out, a.tier)
    out_dir.mkdir(parents=True, exist_ok=True)
    A.write_jsonl(out_dir / f"{prefix}.jsonl", assembled.final)
    A.write_jsonl(out_dir / f"{prefix}.discarded.jsonl", assembled.discarded)
    A.write_jsonl(out_dir / f"{prefix}.edits.jsonl", assembled.edits)
    n_unchanged = len(assembled.final) - len(assembled.edits)
    n_controls = sum(1 for g in gids if A.is_control(outcomes.key, g))
    print(f"assemble '{a.set}' (tier {a.tier}) -> {out_dir / prefix}.*")
    print(
        f"unchanged {n_unchanged}, edited {len(assembled.edits)}, "
        f"discarded {len(assembled.discarded)}, pending {len(assembled.pending)} "
        f"(negative controls excluded: {n_controls})"
    )
    _pending_phases(outcomes)
    if assembled.pending:
        print(f"WARNING: {len(assembled.pending)} pending items: outputs are partial")
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    loaded = _load(a)
    if loaded is None:
        return 2
    outcomes, gids, originals = loaded
    if not outcomes.labels:
        print(
            f"ERROR: labels.json (or etichette.json) missing or empty in {a.out}",
            file=sys.stderr,
        )
        return 2
    when = datetime.now(UTC).isoformat(timespec="seconds")
    rep = A.evaluate(outcomes, gids, originals, A.doc_text_loader(a.extracted), a.set, when)
    out_dir = A.tier_dir(a.out, a.tier)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{a.set}_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    (out_dir / f"{a.set}_report.md").write_text(
        A.report_md(rep), encoding="utf-8", newline="\n"
    )
    print(A.terminal_summary(rep))
    print(f"wrote {out_dir / (a.set + '_report.json')} and .md")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sa = sub.add_parser("assemble", help="write dev-p2r1.*.jsonl, discarded, and edits")
    _common_args(sa)
    sa.add_argument("--prefix", default=None, help=f"default: {PREFIX}.<set>")
    sa.set_defaults(f=cmd_assemble)
    se = sub.add_parser("evaluate", help="write <set>_report.json and .md")
    _common_args(se)
    se.set_defaults(f=cmd_evaluate)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
