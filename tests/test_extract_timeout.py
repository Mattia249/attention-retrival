"""Per-document timeout scales with page count: a fixed cap killed the longest documents."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _extract_mod():
    spec = importlib.util.spec_from_file_location(
        "extract_corpus_t", ROOT / "scripts" / "extract_corpus.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_timeout_scales_with_pages():
    t = _extract_mod().doc_timeout
    assert t({"pages": 20}) == 3600 and t({}) == 3600 and t({"pages": None}) == 3600
    # Measured ~3.7 s/page per process: 1885 pages = ~1.9 h, must fit within budget
    assert t({"pages": 1885}) > 1885 * 3.7 * 2


# ---- native MuPDF crash in find_tables: rerun document without tables on that page


class _Outcome:
    def __init__(self, returncode: int, stdout: str = ""):
        self.returncode, self.stdout = returncode, stdout


def _run_probe(monkeypatch, outcomes, written_page=None, initial=()):
    """Run ``run_in_subprocess`` with mocked ``subprocess.run``: returns ``(result, env_list)``."""
    m = _extract_mod()
    envs = []

    def fake_run(cmd, **kw):
        env = kw["env"]
        envs.append(env["CR_SKIP_TABLE_PAGES"])
        if written_page is not None and outcomes[len(envs) - 1].returncode != 0:
            Path(env["CR_SENTINEL"]).write_text(str(written_page[len(envs) - 1]))
        return outcomes[len(envs) - 1]

    monkeypatch.setattr(m.subprocess, "run", fake_run)
    result = m.run_in_subprocess(
        {"doc_id": "d1", "pages": 10}, "man.jsonl", "out", True, initial
    )
    return result, envs


def test_native_crash_retries_without_crashing_page_tables(monkeypatch):
    ok = '@@{"row": {"doc_id": "d1", "outcome": "ok"}, "text": "x"}'
    (row, _), envs = _run_probe(
        monkeypatch,
        [_Outcome(3221225477), _Outcome(3221225477), _Outcome(0, ok)],
        written_page=[79, 120],
    )
    assert row["outcome"] == "ok"
    assert envs == ["", "79", "79,120"]  # each retry also skips previously seen pages


def test_crash_on_same_page_does_not_loop_forever(monkeypatch):
    (row, _), envs = _run_probe(monkeypatch, [_Outcome(3221225477)] * 6, written_page=[79] * 6)
    assert row["outcome"].startswith("CRASH") and "79" in row["outcome"]
    assert envs == ["", "79"]  # second attempt already skipped that page: stop retrying


def test_non_native_exit_or_missing_sentinel_does_not_retry(monkeypatch):
    (row, _), envs = _run_probe(monkeypatch, [_Outcome(1)], written_page=[5])
    assert row["outcome"] == "CRASH (exit 1)" and envs == [""]
    (row, _), envs = _run_probe(monkeypatch, [_Outcome(3221225477)], written_page=None)
    assert row["outcome"].startswith("CRASH") and envs == [""]


def test_layout_skips_known_table_pages_and_writes_sentinel(tmp_path):
    from cr.ingest.extract import PyMuPdfLayout

    class Page:
        def __init__(self, n):
            self.number = n

    sentinel = tmp_path / "s.txt"
    layout = PyMuPdfLayout(pages_without_tables=[3], sentinel=sentinel)
    calls = []
    layout._tables = lambda p: calls.append(p.number) or ["T"]  # noqa: SLF001
    assert layout._protected_tables(Page(2)) == ["T"]  # noqa: SLF001
    assert sentinel.read_text() == "2"
    assert layout._protected_tables(Page(3)) == []  # noqa: SLF001
    assert calls == [2] and sentinel.read_text() == "2"  # page 3 is not even attempted


def test_initial_skipped_pages_avoid_retries(monkeypatch):
    ok = '@@{"row": {"doc_id": "d1", "outcome": "ok"}, "text": "x"}'
    (row, _), envs = _run_probe(monkeypatch, [_Outcome(0, ok)], initial=[224, 119])
    assert row["outcome"] == "ok" and envs == ["119,224"]  # single pass, sorted pages
    # A crash on another page appends to initial pages instead of replacing them
    (row, _), envs = _run_probe(
        monkeypatch, [_Outcome(3221225477), _Outcome(0, ok)], written_page=[300], initial=[119]
    )
    assert envs == ["119", "119,300"]


def test_counts_csv_handles_commas_in_titles_and_crash_rows(tmp_path):
    import csv

    rows = [
        {"doc_id": "a", "title": "CRASH, no numbers", "outcome": "CRASH (exit 1)"},
        {
            "doc_id": "b",
            "title": "Plan, 2025",
            "pages": 3,
            "outcome": "ok",
            "pages_without_tables": [4, 5],
        },
    ]
    _extract_mod().write_counts_csv(rows, tmp_path / "c.csv")
    with open(tmp_path / "c.csv", encoding="utf-8", newline="") as f:
        read_rows = list(csv.DictReader(f))
    assert [r["outcome"] for r in read_rows] == ["CRASH (exit 1)", "ok"]
    assert read_rows[1]["title"] == "Plan, 2025" and read_rows[1]["pages"] == "3"
    assert read_rows[1]["pages_without_tables"] == "[4, 5]" and read_rows[0]["pages"] == ""
