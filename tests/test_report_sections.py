"""``new_run.replace_section``: ``runs/<date>-checks`` reports stay clean.

Regression: the old code double-counted the marker length and closed the section
at the first ``## `` (including an inner ``### ``), leaving truncated headings
and duplicate sections on every re-run.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import new_run  # noqa: E402

A = "<!-- checks-a -->"
B = "<!-- checks-b -->"


def _section(marker: str, body: str) -> list[str]:
    return [marker, "", f"## Section {body}", "", f"### Sub {body}", f"- outcome {body}", ""]


def test_appends_when_missing():
    text = new_run.replace_section("# T\n", A, _section(A, "1"))
    assert text.count(A) == 1 and "### Sub 1" in text


def test_idempotent_and_leaves_no_orphans():
    text = new_run.replace_section("# T\n", A, _section(A, "1"))
    text = new_run.replace_section(text, B, _section(B, "x"))
    once = new_run.replace_section(text, A, _section(A, "2"))
    twice = new_run.replace_section(once, A, _section(A, "2"))
    assert once == twice
    assert "outcome 1" not in once and once.count("outcome 2") == 1
    assert "outcome x" in once and once.count(B) == 1  # neighboring section stays untouched


def test_cleans_duplicates_and_orphans_from_old_reports():
    dirty = "\n".join(
        [
            "# T",
            "",
            A,
            "## Old section",
            "- a",
            "",
            "### Sub",
            "- b",
            "",
            " old)",
            "- orphan",
            "",
            A,
            "## Duplicate",
            "- dup",
            "",
            B,
            "## Other",
            "- keep",
            "",
        ]
    )
    clean = new_run.replace_section(dirty, A, _section(A, "new"))
    assert clean.count(A) == 1
    for leftover in ("Old", "orphan", "Duplicate", "- a", "- dup"):
        assert leftover not in clean
    assert "- keep" in clean and clean.count(B) == 1
