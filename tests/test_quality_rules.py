"""Quality rules from docs/01 §Quality Rules, verifiable now (M0-S1-T1)."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TASK_ID = re.compile(r"M[0-6]-S\d{1,2}-T\d+[a-z]?(?:/[MT]\d+[a-z]?)?")


def _stub_messages() -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text("utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"NotImplementedError", "NI"}
            ):
                node0 = node.args[0] if node.args else None
                msg = node0.value if isinstance(node0, ast.Constant) else ""
                found.append((path, str(msg)))
    return found


def test_every_placeholder_points_to_a_guide_task():
    """Every stub body references its owning task: the phase file remains the source of truth."""
    msgs = _stub_messages()
    assert msgs, "the skeleton no longer contains placeholders: have all modules been written?"
    orphans = [(p.name, m) for p, m in msgs if not TASK_ID.search(m)]
    assert not orphans, f"placeholders without task ID: {orphans}"


def test_tests_and_scripts_compile():
    for path in list(ROOT.glob("scripts/*.py")) + list(ROOT.glob("tests/*.py")):
        ast.parse(path.read_text("utf-8"), filename=str(path))


def test_no_eval_set_data_in_training():
    """docs/01: verify that train and eval doc_id sets are disjoint.

    Active from M0-S2-T3 onward (when ``data/splits/documents.csv`` and training
    data exist). Before then, skips explicitly.
    """
    splits = ROOT / "data" / "splits" / "documents.csv"
    from cr.train.data import default_train_paths

    data_dir = ROOT / "data"
    paths = list((data_dir / "train").rglob("*.jsonl"))
    paths.extend(p for p in default_train_paths() if p.is_file())
    for folder in sorted((data_dir / "synth-v2").glob("train-p4t-luna-full-*")):
        path = folder / f"{folder.name}.jsonl"
        if path.is_file():
            paths.append(path)
    if not splits.is_file() or not paths:
        pytest.skip("evaluation set and training data not yet present (M0-S2-T3, M3-S9)")

    import csv

    split_of = {}
    with splits.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            split_of[row["doc_id"]] = row["split"]

    eval_docs = {d for d, s in split_of.items() if s in {"dev", "test"}}
    train_docs: set[str] = set()
    for path in paths:
        for line in path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "doc_id" in rec:
                train_docs.add(rec["doc_id"])
    overlap = eval_docs & train_docs
    assert not overlap, f"doc_id overlap between train and eval: {overlap}"
    assert train_docs and train_docs <= {d for d, s in split_of.items() if s == "train"}


def test_run_record_contains_required_metadata(tmp_path):
    """docs/01: every script saves commit, resolved config, index version, and seed."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import new_run

    run_dir = new_run.create_run("test-record", runs_dir=tmp_path, seed=7, index_version="v-test")
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    assert (run_dir / "config.yaml").is_file()
    assert meta["seed"] == 7
    assert meta["index_version"] == "v-test"
    assert meta["commit"] == "no-git" or len(meta["commit"]) == 40
    for key in new_run.META_KEYS:
        assert key in meta, key
    assert run_dir.name.endswith("-test-record")
