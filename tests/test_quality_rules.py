"""Regole di qualita` di docs/01 §Regole di qualita`, verificabili adesso (M0-S1-T1)."""

from __future__ import annotations

import ast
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


def test_ogni_segnaposto_punta_a_un_task_della_guida():
    """Ogni corpo da scrivere ha il task che lo possiede: il file della fase resta la verita`."""
    msgs = _stub_messages()
    assert msgs, "lo scheletro non contiene piu` segnaposto: i moduli sono stati scritti?"
    orfane = [(p.name, m) for p, m in msgs if not TASK_ID.search(m)]
    assert not orfane, f"segnaposto senza task: {orfane}"


def test_test_e_script_si_compilano():
    for path in list(ROOT.glob("scripts/*.py")) + list(ROOT.glob("tests/*.py")):
        ast.parse(path.read_text("utf-8"), filename=str(path))


def test_nessun_dato_del_set_di_valutazione_in_training():
    """docs/01: un test controlla che gli insiemi di doc_id siano disgiunti.

    Attivo da M0-S2-T3 in poi (quando esistono ``data/splits/documents.csv`` e i
    dati di training). Prima di allora salta in modo esplicito.
    """
    splits = ROOT / "data" / "splits" / "documents.csv"
    from ar.train.data import percorsi_train_default

    dati = ROOT / "data"
    percorsi = list((dati / "train").rglob("*.jsonl"))
    percorsi.extend(p for p in percorsi_train_default() if p.is_file())
    for cartella in sorted((dati / "synth-v2").glob("train-p4t-luna-full-*")):
        percorso = cartella / f"{cartella.name}.jsonl"
        if percorso.is_file():
            percorsi.append(percorso)
    if not splits.is_file() or not percorsi:
        pytest.skip("set di valutazione e dati di training non ancora presenti (M0-S2-T3, M3-S9)")

    import csv

    split_of = {}
    with splits.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            split_of[row["doc_id"]] = row["split"]

    eval_docs = {d for d, s in split_of.items() if s in {"dev", "test"}}
    train_docs: set[str] = set()
    for path in percorsi:
        for line in path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            import json

            rec = json.loads(line)
            if "doc_id" in rec:
                train_docs.add(rec["doc_id"])
    in_comune = eval_docs & train_docs
    assert not in_comune, f"doc_id in comune tra train e valutazione: {in_comune}"
    assert train_docs and train_docs <= {d for d, s in split_of.items() if s == "train"}


def test_record_dei_run_contiene_le_info_richieste(tmp_path):
    """docs/01: ogni script salva commit, config risolta, versione dell'indice, seed."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import new_run

    run_dir = new_run.create_run("test-record", runs_dir=tmp_path, seed=7, index_version="v-test")
    meta = __import__("json").loads((run_dir / "meta.json").read_text("utf-8"))
    assert (run_dir / "config.yaml").is_file()
    assert meta["seed"] == 7
    assert meta["index_version"] == "v-test"
    assert meta["commit"] == "no-git" or len(meta["commit"]) == 40
    for chiave in new_run.META_KEYS:
        assert chiave in meta, chiave
    assert run_dir.name.endswith("-test-record")
