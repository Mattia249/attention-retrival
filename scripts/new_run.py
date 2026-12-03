#!/usr/bin/env python
"""Create an experiment run directory: ``runs/<YYYY-MM-DD>-<name>/``.

Format: ``docs/02-data-formats.md`` §Experiment Registry. Convention in ``docs/README.md``:
"an unrecorded result does not count toward a gate".

Usage::

    python scripts/new_run.py baseline-bm25 --seed 0
    python scripts/new_run.py g1 --index-version 2026-12-02-a --indexer-sha256 ab12...

``per_question.jsonl`` and ``summary.json`` are written by ``cr.eval.runner``; this script
initializes ``config.yaml`` (resolved config) and ``meta.json`` (commit, index, seed, GPU).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cr  # noqa: E402

META_KEYS = (
    "name",
    "created_at",
    "commit",
    "dirty",
    "index_version",
    "indexer_sha256",
    "seed",
    "gpu",
    "python",
    "torch",
    "duration_s",
)

MARKER_PREFIXES = ("<!-- checks-", "<!-- verifiche-")


def _next_marker(text: str, start: int) -> int:
    hits = [pos for pref in MARKER_PREFIXES if (pos := text.find(pref, start)) >= 0]
    return min(hits) if hits else -1


def replace_section(text: str, marker: str, lines: list[str]) -> str:
    """Replace the ``marker`` section in ``text`` (or append it if missing).

    A section runs from ``marker`` to the NEXT marker prefix (``<!-- checks-`` or
    ``<!-- verifiche-``) or EOF: internal ``##``/``###`` headings stay intact. Duplicate
    markers from earlier broken reports are collapsed into the single new section.
    """
    section = "\n".join(lines).rstrip() + "\n"
    if marker not in text:
        return text.rstrip() + "\n\n" + section
    parts: list[str] = []
    pos = 0
    inserted = False
    while True:
        start = text.find(marker, pos)
        if start < 0:
            parts.append(text[pos:])
            break
        parts.append(text[pos:start])
        nxt = _next_marker(text, start + len(marker))
        if not inserted:
            parts.append(section + ("\n" if nxt >= 0 else ""))
            inserted = True
        pos = nxt if nxt >= 0 else len(text)
    return "".join(parts)


def git_commit(root: Path | None = None) -> str:
    """Current HEAD commit hash, or ``"no-git"`` outside a git repository."""
    root = root or Path.cwd()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "no-git"


def git_dirty(root: Path | None = None) -> bool:
    root = root or Path.cwd()
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


def gpu_description() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or "no GPU"
    except Exception:
        return "nvidia-smi unavailable"


def torch_version() -> str:
    try:
        import torch

        cuda = torch.version.cuda or "cpu"
        return f"{torch.__version__}+{cuda}"
    except Exception:
        return "torch not installed"


def create_run(
    name: str,
    *,
    config_dir: str | Path = "configs",
    runs_dir: str | Path = "runs",
    seed: int = 0,
    index_version: str | None = None,
    indexer_sha256: str | None = None,
    extra: dict | None = None,
) -> Path:
    """Create a run directory with ``config.yaml`` and ``meta.json`` and return its path."""
    cfg = cr.config.load(config_dir, verbose=False)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    run_dir = Path(runs_dir) / f"{stamp}-{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.dump(run_dir / "config.yaml")

    meta = {
        "name": name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "dirty": git_dirty(),
        "index_version": index_version,
        "indexer_sha256": indexer_sha256,
        "seed": seed,
        "gpu": gpu_description(),
        "python": platform.python_version(),
        "torch": torch_version(),
        "duration_s": None,
    }
    if extra:
        meta.update(extra)
    (run_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return run_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("name", help="short run name")
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--index-version", default=None)
    p.add_argument("--indexer-sha256", default=None)
    a = p.parse_args(argv)
    run_dir = create_run(
        a.name,
        config_dir=a.config_dir,
        runs_dir=a.runs_dir,
        seed=a.seed,
        index_version=a.index_version,
        indexer_sha256=a.indexer_sha256,
    )
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
