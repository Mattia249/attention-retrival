# ruff: noqa: E501
"""Validation of p4 questions per base (``scripts/validate_v2.py``): deterministic and mock judgments, zero model calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUALITY_OK = {"risponde": "si", "naturale": 4, "ambigua": "no", "nota": ""}
MULTI_OK = {
    "serve_a": "si",
    "serve_b": "si",
    "coerente": "si",
    "risposta_completa": "si",
    "nota": "",
}


@pytest.fixture(scope="module")
def vv():
    spec = importlib.util.spec_from_file_location(
        "validate_v2_test", ROOT / "scripts" / "validate_v2.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _q(
    qid, doc, qtype="puntuale", quotes=("Il modulo richiede 12 V in corrente continua.",), lang="it"
):
    return {
        "qid": qid,
        "doc_id": doc,
        "type": qtype,
        "lingua": lang,
        "question": "Quale tensione richiede il modulo?",
        "question_alt": "Which voltage does the module require?",
        "answer_texts": list(quotes),
        "header_text": None,
    }


def _base(id_, regime, docs):
    return {"id": id_, "regime": regime, "doc_ids": sorted(docs)}


def _comp(doc, verdict, pass_name="lingua"):
    return {
        "doc_id": doc,
        "giudizio": verdict,
        "motivo": None,
        "passata": pass_name,
        "lingua_query": "it",
        "punteggio": 1.0,
        "finestra": [0, 10],
    }


# ------------------------------------------------------------------------------------ parsers


def test_parsers_accept_italian_forms_and_reject_others(vv):
    assert vv.parse_competitor('```json\n{"risposta": "sì", "motivo": "stessa cifra"}\n```') == {
        "giudizio": "si",
        "motivo": "stessa cifra",
    }
    assert vv.parse_competitor('{"risposta": "parziale"}')["giudizio"] == "parziale"
    assert vv.parse_competitor('{"risposta": "forse"}') is None
    assert vv.parse_competitor("free text") is None
    q = vv.parse_quality('{"risponde": "si", "naturale": "4", "ambigua": "no", "nota": ""}')
    assert q["naturale"] == 4 and q["risponde"] == "si"
    assert vv.parse_quality('{"risponde": "si", "naturale": 7, "ambigua": "no"}') is None
    assert (
        vv.parse_multihop('{"serve_a": "si", "serve_b": "si", "coerente": "si"}') is None
    )  # missing field
    assert vv.validate_task("concorrente-abc_V", '{"risposta": "no"}')
    assert not vv.validate_task(
        "qualita-abc_V", '{"risposta": "no"}'
    )  # schema must match task type
    assert vv._valid_any_response(
        '{"serve_a": "no", "serve_b": "si", "coerente": "si", "risposta_completa": "si"}'
    )


def test_task_type_from_id_prefix(vv):
    assert vv.task_type("concorrente-0123_V") == "concorrente"
    assert vv.task_type("multihop-0123_V") == "multihop"
    assert vv.task_type("qualita-0123_V") == "qualita"


# ------------------------------------------------------------------------------- deterministic


def test_duplicate_counted_only_in_bases_containing_both_docs(vv):
    quote = "Il modulo richiede 12 V in corrente continua."
    docs = {
        "A": vv.Document("A", "it", "Introduzione generale. " + quote + " Fine del paragrafo."),
        "B": vv.Document(
            "B", "it", "Altro testo.\n IL MODULO richiede 12 V  in corrente continua. "
        ),
        "C": vv.Document("C", "it", "Un documento diverso senza la citazione."),
        "D": vv.Document("D", "it", "Ancora un documento diverso, nessuna citazione."),
    }
    qs = [_q("q1", "A", quotes=(quote,))]
    # B shares a base with A and contains the quote (different case/spaces): duplicate
    assert vv.find_duplicates(qs, [_base("b1", "tipica", ["A", "B"])], docs) == {"q1": ["B"]}
    # C contains the quote but shares no base with A: excluded from check
    docs["C"] = vv.Document("C", "it", "Un documento con " + quote)
    assert vv.find_duplicates(qs, [_base("b2", "tipica", ["A", "D"])], docs) == {"q1": []}


def test_duplicate_of_either_multihop_quote(vv):
    docs = {
        "A": vv.Document(
            "A", "it", "Primo fatto: 56 raccomandazioni in tutto. Secondo fatto: il consiglio."
        ),
        "B": vv.Document(
            "B", "it", "Altro. I consiglieri sono 10 su 56 raccomandazioni complessive."
        ),
    }
    qs = [
        _q(
            "m1",
            "A",
            qtype="multihop2",
            quotes=("56 raccomandazioni in tutto", "il consiglio sono indipendenti"),
        )
    ]
    assert vv.find_duplicates(qs, [_base("b", "tipica", ["A", "B"])], docs) == {"m1": []}
    docs["B"] = vv.Document("B", "it", "Primo fatto: 56 raccomandazioni in tutto.")
    qs = [
        _q("m2", "A", qtype="multihop2", quotes=("Primo fatto: 56 raccomandazioni in tutto.", "altro"))
    ]
    assert vv.find_duplicates(qs, [_base("b", "tipica", ["A", "B"])], docs) == {"m2": ["B"]}


# ------------------------------------------------------------------------- per-base validity


def test_competitor_yes_invalidates_only_base_containing_it(vv):
    bases = [_base("b1", "tipica", ["A", "C"]), _base("b2", "tipica", ["A", "D"])]
    res = vv.evaluate_question("puntuale", bases, [], "A", [_comp("C", "si")], QUALITY_OK, None)
    assert res["valida_in_basi"] == {"b1": False, "b2": True}
    assert res["motivi_base"] == {"b1": ["concorrente:si"]}
    assert res["motivi_domanda"] == []


def test_partial_counts_only_in_hard_regime(vv):
    bases = [_base("t", "tipica", ["A", "C"]), _base("d", "difficile", ["A", "C"])]
    res = vv.evaluate_question("puntuale", bases, [], "A", [_comp("C", "parziale")], QUALITY_OK, None)
    assert res["valida_in_basi"] == {"t": True, "d": False}
    assert res["motivi_base"] == {"d": ["concorrente:parziale"]}


def test_duplicate_invalidates_base_with_copy_doc(vv):
    bases = [_base("b1", "tipica", ["A", "B"]), _base("b2", "tipica", ["A", "D"])]
    res = vv.evaluate_question("puntuale", bases, ["B"], "A", [], QUALITY_OK, None)
    assert res["valida_in_basi"] == {"b1": False, "b2": True}
    assert res["motivi_base"] == {"b1": ["duplicato_in_base"]}


def test_missing_judgment_yields_none_and_known_failure_beats_pending(vv):
    bases = [_base("b", "tipica", ["A", "C"])]
    assert vv.evaluate_question("puntuale", bases, [], "A", [_comp("C", None)], QUALITY_OK, None)[
        "valida_in_basi"
    ] == {"b": None}
    assert vv.evaluate_question("puntuale", bases, [], "A", [_comp("C", None)], None, None)[
        "valida_in_basi"
    ] == {"b": None}
    # Competitor 'si' in base is not masked by another missing competitor
    bases2 = [_base("b", "tipica", ["A", "C", "E"])]
    mixed = [_comp("C", "si"), _comp("E", None)]
    assert vv.evaluate_question("puntuale", bases2, [], "A", mixed, QUALITY_OK, None)["valida_in_basi"] == {
        "b": False
    }


def test_competitor_outside_base_ignored_even_if_missing(vv):
    bases = [_base("b", "tipica", ["A", "D"])]
    res = vv.evaluate_question(
        "puntuale", bases, [], "A", [_comp("C", "si"), _comp("E", None)], QUALITY_OK, None
    )
    assert res["valida_in_basi"] == {"b": True}


def test_quality_failures_apply_to_all_bases(vv):
    bases = [_base("b1", "tipica", ["A", "C"]), _base("b2", "difficile", ["A", "D"])]
    no_ans = {**QUALITY_OK, "risponde": "no"}
    res = vv.evaluate_question("puntuale", bases, [], "A", [], no_ans, None)
    assert res["valida_in_basi"] == {"b1": False, "b2": False}
    assert res["motivi_domanda"] == ["qualita:non_risponde"]
    ambig = {**QUALITY_OK, "ambigua": "si"}
    assert vv.evaluate_question("puntuale", bases, [], "A", [], ambig, None)["motivi_domanda"] == [
        "qualita:ambigua"
    ]
    low_nat = {**QUALITY_OK, "naturale": 2}
    assert vv.evaluate_question("puntuale", bases, [], "A", [], low_nat, None)["motivi_domanda"] == [
        "qualita:naturale_bassa"
    ]


def test_multihop_invalid_if_any_part_fails(vv):
    bases = [_base("b1", "tipica", ["A", "C"]), _base("b2", "difficile", ["A", "D"])]
    for field in ("serve_a", "serve_b", "coerente", "risposta_completa"):
        multi = {**MULTI_OK, field: "no"}
        res = vv.evaluate_question("multihop2", bases, [], "A", [], QUALITY_OK, multi)
        assert res["valida_in_basi"] == {"b1": False, "b2": False}, field
        assert len(res["motivi_domanda"]) == 1
    ok = vv.evaluate_question("multihop2", bases, [], "A", [], QUALITY_OK, MULTI_OK)
    assert ok["valida_in_basi"] == {"b1": True, "b2": True}
    # Multihop without judgment is pending, not valid
    pending = vv.evaluate_question("multihop2", bases, [], "A", [], QUALITY_OK, None)
    assert pending["valida_in_basi"] == {"b1": None, "b2": None}


# ----------------------------------------------------------------------------- retrieval


def test_candidates_exclude_own_doc_and_stay_above_median(vv):
    filler = (
        "Il costruttore descrive la manutenzione ordinaria del quadro e le verifiche periodiche. "
        * 12
    )
    docs = {
        "A": vv.Document(
            "A",
            "it",
            filler
            + "Il modulo di alimentazione richiede una tensione nominale di 12 V in corrente continua "
            + "per il collaudo. "
            + filler,
        ),
        "B": vv.Document(
            "B",
            "it",
            filler
            + "Il modulo di alimentazione ha una tensione nominale di 24 V per la linea di potenza del quadro. "
            + filler,
        ),
        "E": vv.Document(
            "E",
            "en",
            "The control cabinet is inspected each year by qualified staff. " * 20
            + "The power supply module requires a nominal voltage of 12 V for testing. "
            + "Inspections are logged in the register. " * 20,
        ),
    }
    q = {
        **_q("q1", "A"),
        "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        "question_alt": "Which nominal voltage does the power supply module require?",
    }
    kept, stat = vv.find_candidates([q], docs, tokens=512, top=3)
    assert kept, "no competitors found"
    assert all(c["doc_id"] != "A" for c in kept)
    assert all(c["punteggio"] > stat["mediana_globale"] for c in kept)
    assert stat["candidati_top"] >= 2 and stat["top_per_passata"] == 3
    assert {c["doc_id"] for c in kept} <= {"B", "E"}


# ---------------------------------------------------------------- end to end, no models

THEME_SENTENCES = (
    "La manutenzione ordinaria del quadro elettrico e' affidata a personale qualificato.",
    "Le verifiche periodiche documentano lo stato dei contattori e dei fusibili di protezione.",
    "Il registro degli interventi riporta data, operatore e componenti sostituiti.",
    "Le condizioni di fornitura sono indicate nelle pagine successive della scheda tecnica.",
    "Il costruttore garantisce la conformita' alle norme tecniche vigenti per tutta la durata.",
    "In caso di anomalia l'impianto va messo in sicurezza prima di ogni intervento.",
)
SENT_A1 = "Il modulo di alimentazione richiede una tensione nominale di 12 V in corrente continua per il collaudo."
SENT_A2 = "Il ventilatore gira a 1.800 giri al minuto nel regime di prova del costruttore."
SENT_B = "La pompa di scarico consuma 350 W alla massima portata prevista dal costruttore."
SENT_C = "Il sensore di pressione ha una tensione nominale di 24 V nel campo industriale."


def _text(inserted: str, repeats: int = 4) -> str:
    """Document of a few thousand chars: repeated themes and one specific sentence in the middle."""
    body = [THEME_SENTENCES[i % len(THEME_SENTENCES)] for i in range(repeats * len(THEME_SENTENCES))]
    body.insert(len(body) // 2, inserted)
    return "\n".join(body) + "\n"


@pytest.fixture
def corpus(tmp_path, vv, monkeypatch):
    """Three dev docs (A, B, C) in two bases (tipica A+B, difficile B+C) and a fourth (D) outside all bases.
    A contains B's sentence: a duplicate in the typical base, not in the hard one."""
    texts = {
        "A": _text(SENT_A1 + " " + SENT_A2 + "\n" + SENT_B),
        "B": _text(SENT_B),
        "C": _text(SENT_C),
        "D": _text("Documento fuori da ogni base, con una pompa di scarico da 90 W."),
    }
    extracted = tmp_path / "extracted"
    for doc, text in texts.items():
        (extracted / doc).mkdir(parents=True)
        (extracted / doc / "text.txt").write_text(text, encoding="utf-8")
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"]
        )
        for i, doc in enumerate(texts):
            w.writerow(
                [
                    doc,
                    "dev",
                    "principale",
                    "scheda_tecnica_manuale",
                    "it",
                    "Acme",
                    f"g{i}",
                    8,
                    "x.pdf",
                ]
            )
    bases = {
        "per_split": {
            "dev": [
                {"id": "dev-tipica-0000", "regime": "tipica", "doc_ids": ["A", "B"]},
                {"id": "dev-difficile-0000", "regime": "difficile", "doc_ids": ["B", "C"]},
            ]
        }
    }
    (tmp_path / "bases.json").write_text(json.dumps(bases), encoding="utf-8")
    questions = [
        {
            **_q("q1", "A", quotes=(SENT_A1,)),
            "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        },
        {
            **_q("q2", "B", quotes=(SENT_B,)),
            "question": "Quanti watt consuma la pompa di scarico alla massima portata?",
        },
        {
            **_q("m1", "A", qtype="multihop2", quotes=(SENT_A1, SENT_A2)),
            "question": "Quale tensione serve al modulo e quanti giri fa il ventilatore in prova?",
        },
        {
            **_q(
                "q4", "D", quotes=("Documento fuori da ogni base, con una pompa di scarico da 90 W.",)
            ),
            "question": "Quanti watt consuma una pompa di scarico?",
        },
    ]
    (tmp_path / "questions.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in questions) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(vv, "DOCUMENTS_CSV", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(vv, "EXTRACTED_DIR", extracted)
    return tmp_path


class MockExecutor:
    """Mock executor: fixed judgments per task type, zero model calls."""

    def __init__(self, fail: bool = False):
        self.calls: list[str] = []
        self.fail = fail

    def __call__(self, tasks, outdir, max_parallel):
        res = {}
        for t in tasks:
            if self.fail:
                raise AssertionError(f"unexpected call: {t['id']}")
            self.calls.append(t["id"])
            kind = t["id"].split("_")[0].split("-")[0]
            obj = {
                "concorrente": {"risposta": "no", "motivo": "altra cosa"},
                "qualita": QUALITY_OK,
                "multihop": MULTI_OK,
            }[kind]
            res[t["id"]] = {
                "status": "ok",
                "output": "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```",
                "error": None,
                "usage": {
                    "totalTokens": 100,
                    "input": 80,
                    "output": 20,
                    "cacheRead": 0,
                    "reasoning": 0,
                },
                "duration_s": 0.1,
            }
        return res


def _args(corpus, run, cmd, *extra):
    return [
        cmd,
        "--run",
        run,
        "--split",
        "dev",
        "--questions",
        str(corpus / "questions.jsonl"),
        "--bases",
        str(corpus / "bases.json"),
        "--out-root",
        str(corpus / "synth-v2"),
        *extra,
    ]


def _run_dir(corpus, run):
    return corpus / "synth-v2" / f"dev-p4-valida-{run}"


def _rows(corpus, run):
    return [
        json.loads(r)
        for r in (_run_dir(corpus, run) / "valide.jsonl").read_text("utf-8").splitlines()
    ]


def test_dry_run_and_prepare_write_plan_without_calls(corpus, vv):
    assert vv.main(_args(corpus, "dry", "prepare", "--dry-run")) == 0
    assert not (corpus / "synth-v2").exists()  # dry-run writes nothing
    assert vv.main(_args(corpus, "dry", "prepare")) == 0
    rdir = _run_dir(corpus, "dry")
    tasks = [
        json.loads(r) for r in (rdir / "lavoro" / "compiti.jsonl").read_text("utf-8").splitlines()
    ]
    kinds = {t["id"].split("_")[0].split("-")[0] for t in tasks}
    assert {"qualita", "multihop"} <= kinds
    assert all(t["id"].count("_") == 1 for t in tasks)
    assert len({t["id"] for t in tasks}) == len(tasks)
    # Document D is in no base: no task includes its quote
    assert not any("Documento fuori da ogni base" in t["prompt"] for t in tasks)
    assert (rdir / "run.json").is_file()


def test_run_writes_valid_and_resumes_from_cache(corpus, vv):
    assert vv.main(_args(corpus, "go", "prepare")) == 0
    f = MockExecutor()
    assert vv.main(_args(corpus, "go", "run"), executor=f) == 0
    rdir = _run_dir(corpus, "go")
    plan = json.loads((rdir / "lavoro" / "piano.json").read_text("utf-8"))
    assert len(f.calls) == plan["statistiche"]["compiti"]["totale"] and f.calls
    assert (
        plan["statistiche"]["concorrente"]["coppie_tenute"] > 0
    )  # competitor path is exercised
    rows = _rows(corpus, "go")
    assert [r["qid"] for r in rows] == ["q1", "q2", "m1", "q4"]
    by_qid = {r["qid"]: r for r in rows}
    # q2 is the sentence contained in A: duplicate in base with A (tipica), not in base with C (difficile)
    assert by_qid["q2"]["duplicato_in"] == ["A"]
    assert by_qid["q2"]["valida_in_basi"] == {"dev-tipica-0000": False, "dev-difficile-0000": True}
    assert by_qid["q1"]["valida_in_basi"] == {"dev-tipica-0000": True}
    assert by_qid["m1"]["valida_in_basi"] == {"dev-tipica-0000": True}
    assert (
        by_qid["q4"]["valida_in_basi"] == {}
    )  # D is in no base: no tasks, no judgments
    summary = json.loads((rdir / "riepilogo.json").read_text("utf-8"))
    assert summary["per_regime"]["tipica"]["coppie"] == 3
    assert summary["per_regime"]["tipica"]["valide"] == 2
    assert summary["per_regime"]["difficile"]["valide"] == 1
    assert summary["motivi_base"] == {"duplicato_in_base": 1}
    # Resume: everything from cache, zero calls, identical output
    before = [json.dumps(r, sort_keys=True) for r in rows]
    f2 = MockExecutor(fail=True)
    assert vv.main(_args(corpus, "go", "run"), executor=f2) == 0
    assert not f2.calls
    assert [json.dumps(r, sort_keys=True) for r in _rows(corpus, "go")] == before
    assert vv.main(_args(corpus, "go", "rebuild")) == 0
    assert vv.main(_args(corpus, "go", "summary")) == 0


def test_lock_missing_plan_and_sealed_test_gate(corpus, vv):
    assert vv.main(_args(corpus, "lock", "prepare")) == 0
    # Different parameters on the same run: rejected
    assert vv.main(_args(corpus, "lock", "prepare", "--competitor-tokens", "256")) == 1
    # Run without plan: error, zero calls
    assert vv.main(_args(corpus, "no_plan", "run"), executor=MockExecutor(fail=True)) == 1
    # Test split cannot be opened without --confirm-sealed-test, before reading any document
    exit_code = vv.main(
        [
            "prepare",
            "--run",
            "t",
            "--split",
            "test",
            "--questions",
            str(corpus / "questions.jsonl"),
            "--out-root",
            str(corpus / "synth-v2"),
        ]
    )
    assert exit_code == 2
    assert not (corpus / "synth-v2" / "test-p4-valida-t").exists()


def test_unreadable_judgments_warn_and_are_not_counted_as_missing(vv, capsys):
    vv.warn_unreadable({"letture": {"qualita:letto": 3, "qualita:illeggibile": 0}})
    assert capsys.readouterr().out == ""
    vv.warn_unreadable({"letture": {"concorrente:illeggibile": 2, "concorrente:mancante": 5}})
    out = capsys.readouterr().out
    assert "concorrente:illeggibile" in out and "cache.jsonl" in out
    assert "concorrente:mancante" not in out


# ------------------------------------------------------------------------------- quality-only


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text("utf-8").splitlines() if r.strip()]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _argv(corpus, run, cmd, questions, *extra, split="train", bases=None):
    return [
        cmd,
        "--run",
        run,
        "--split",
        split,
        "--questions",
        *[str(d) for d in questions],
        "--bases",
        str(bases or corpus / "bases.json"),
        "--out-root",
        str(corpus / "synth-v2"),
        *extra,
    ]


def _run_dir_of(corpus, split, run):
    return corpus / "synth-v2" / f"{split}-p4-valida-{run}"


def _split_questions(corpus):
    """Split the four fixture questions across two files: (q1, m1) and (q2, q4)."""
    by_qid = {q["qid"]: q for q in _jsonl(corpus / "questions.jsonl")}
    f1, f2 = corpus / "questions_1.jsonl", corpus / "questions_2.jsonl"
    for f, qids in ((f1, ("q1", "m1")), (f2, ("q2", "q4"))):
        f.write_text(
            "".join(json.dumps(by_qid[q], ensure_ascii=False) + "\n" for q in qids),
            encoding="utf-8",
        )
    return f1, f2


def _quality_ids(rdir):
    plan = json.loads((rdir / "lavoro" / "piano.json").read_text("utf-8"))
    return {qid: p["qualita"] for qid, p in plan["domande"].items()}


class QualityExecutor:
    """Mock executor for quality-only: per task ID, judgment dict or None for a failed call."""

    def __init__(self, outputs: dict):
        self.outputs = outputs
        self.calls: list[str] = []

    def __call__(self, tasks, outdir, max_parallel):
        usage = {"totalTokens": 100, "input": 80, "output": 20, "cacheRead": 0, "reasoning": 0}
        res = {}
        for t in tasks:
            self.calls.append(t["id"])
            obj = self.outputs[t["id"]]
            if obj is None:
                res[t["id"]] = {
                    "status": "error",
                    "output": "",
                    "error": "simulated error",
                    "usage": usage,
                    "duration_s": 0.1,
                }
            else:
                res[t["id"]] = {
                    "status": "ok",
                    "output": "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```",
                    "error": None,
                    "usage": usage,
                    "duration_s": 0.1,
                }
        return res


def test_quality_only_does_not_read_bases_or_documents(corpus, vv, monkeypatch):
    """Split 'train' (fixture docs are 'dev' and bases file does not exist): no bases, no
    competitors, no multihop; one quality task per question, even for those outside any base."""

    def forbidden(*_a, **_k):
        raise AssertionError("quality-only must not read bases or documents")

    monkeypatch.setattr(vv, "load_bases", forbidden)
    monkeypatch.setattr(vv, "load_documents", forbidden)
    monkeypatch.setattr(vv, "find_candidates", forbidden)
    argv = _argv(
        corpus,
        "nobases",
        "prepare",
        [corpus / "questions.jsonl"],
        "--quality-only",
        bases=corpus / "does_not_exist.json",
    )
    assert vv.main(argv) == 0
    rdir = _run_dir_of(corpus, "train", "nobases")
    tasks = _jsonl(rdir / "lavoro" / "compiti.jsonl")
    assert len(tasks) == 4 and all(c["id"].startswith("qualita-") for c in tasks)
    plan = json.loads((rdir / "lavoro" / "piano.json").read_text("utf-8"))
    assert plan["modalita"] == "solo-qualita" and plan["basi"] == []
    assert plan["statistiche"]["compiti"] == {
        "qualita": 4,
        "multihop": 0,
        "concorrente": 0,
        "totale": 4,
    }
    assert all(p["qualita"] and p["multihop"] is None for p in plan["domande"].values())
    assert all(v == [] for v in plan["concorrenti"].values())
    lock = json.loads((rdir / "run.json").read_text("utf-8"))
    assert lock["solo_qualita"] is True and lock["basi_sha256"] is None


def test_quality_only_multiple_files_valid_and_null(corpus, vv):
    f1, f2 = _split_questions(corpus)
    assert vv.main(_argv(corpus, "multi", "prepare", [f1, f2], "--quality-only")) == 0
    rdir = _run_dir_of(corpus, "train", "multi")
    lock = json.loads((rdir / "run.json").read_text("utf-8"))
    assert lock["domande_sha256"] == [_sha(f1), _sha(f2)]
    assert lock["domande_file"] == [str(f1), str(f2)]
    ids = _quality_ids(rdir)
    f = QualityExecutor(
        {
            ids["q1"]: QUALITY_OK,  # answers, unambiguous: valid
            ids["m1"]: {"risponde": "si", "naturale": 5, "ambigua": "si", "nota": "due letture"},
            ids["q2"]: {
                "risponde": "si",
                "naturale": 1,
                "ambigua": "no",
                "nota": "",
            },  # naturalness does not gate validity
            ids["q4"]: None,  # failed call: stays null
        }
    )
    assert vv.main(_argv(corpus, "multi", "run", [f1, f2], "--quality-only"), executor=f) == 4
    assert sorted(f.calls) == sorted(
        ids.values()
    )  # one quality task per question, nothing else
    rows = _jsonl(rdir / "valide.jsonl")
    assert [r["qid"] for r in rows] == ["q1", "m1", "q2", "q4"]  # file order preserved
    by_qid = {r["qid"]: r for r in rows}
    assert {q: r["valida"] for q, r in by_qid.items()} == {
        "q1": True,
        "m1": False,
        "q2": True,
        "q4": None,
    }
    assert by_qid["q4"]["qualita"] is None
    assert by_qid["q2"]["qualita"] == {
        "risponde": "si",
        "naturale": 1,
        "ambigua": "no",
        "nota": "",
    }
    assert all("valida_in_basi" not in r and "concorrenti" not in r for r in rows)
    summary = json.loads((rdir / "riepilogo.json").read_text("utf-8"))
    assert (summary["valide"], summary["non_valide"], summary["in_attesa"]) == (2, 1, 1)
    assert summary["letture"] == {"qualita:letto": 3, "qualita:mancante": 1}
    # Resume: three judgments come from cache, fourth succeeds now
    f_resume = QualityExecutor({ids["q4"]: QUALITY_OK})
    assert (
        vv.main(_argv(corpus, "multi", "run", [f1, f2], "--quality-only"), executor=f_resume)
        == 0
    )
    assert f_resume.calls == [ids["q4"]]
    assert {r["qid"]: r["valida"] for r in _jsonl(rdir / "valide.jsonl")}["q4"] is True
    assert vv.main(_argv(corpus, "multi", "rebuild", [f1, f2], "--quality-only")) == 0
    assert vv.main(_argv(corpus, "multi", "summary", [f1, f2], "--quality-only")) == 0


def test_quality_only_mode_lock_and_duplicate_qids(corpus, vv):
    assert vv.main(_argv(corpus, "mode", "prepare", [corpus / "questions.jsonl"], split="dev")) == 0
    # Full run cannot be resumed as quality-only (and lock makes zero calls)
    exit_code = vv.main(
        _argv(corpus, "mode", "run", [corpus / "questions.jsonl"], "--quality-only", split="dev"),
        executor=MockExecutor(fail=True),
    )
    assert exit_code == 1
    assert (
        vv.main(_argv(corpus, "solo", "prepare", [corpus / "questions.jsonl"], "--quality-only")) == 0
    )
    assert (
        vv.main(
            _argv(corpus, "solo", "run", [corpus / "questions.jsonl"]),
            executor=MockExecutor(fail=True),
        )
        == 1
    )
    # Same file twice: duplicate qids across files rejected
    f1, _ = _split_questions(corpus)
    assert vv.main(_argv(corpus, "dup", "prepare", [f1, f1], "--quality-only")) == 1


def test_prior_run_with_string_sha_resumes(corpus, vv):
    """run.json like dev1: questions sha as string, no solo_qualita key."""
    assert vv.main(_args(corpus, "old", "prepare"), executor=None) == 0 if False else vv.main(_argv(corpus, "old", "prepare", [corpus / "questions.jsonl"], split="dev")) == 0
    rdir = corpus / "synth-v2" / "dev-p4-valida-old"
    lock = json.loads((rdir / "run.json").read_text("utf-8"))
    old = {k: v for k, v in lock.items() if k not in ("solo_qualita", "domande_file")}
    old["domande_sha256"] = lock["domande_sha256"][0]
    (rdir / "run.json").write_text(json.dumps(old), encoding="utf-8")
    assert (
        vv.main(_argv(corpus, "old", "rebuild", [corpus / "questions.jsonl"], split="dev"))
        == 0
    )
    old["domande_sha256"] = "0" * 64  # different questions: run does not resume
    (rdir / "run.json").write_text(json.dumps(old), encoding="utf-8")
    assert (
        vv.main(_argv(corpus, "old", "rebuild", [corpus / "questions.jsonl"], split="dev"))
        == 1
    )


def test_quality_only_dry_run_estimates_and_budgets(corpus, vv, capsys):
    caps = ["--max-calls", "30000", "--max-tokens", "100000000", "--max-calls-per-hour", "30000"]
    argv = _argv(
        corpus, "est", "prepare", [corpus / "questions.jsonl"], "--quality-only", "--dry-run", *caps
    )
    assert vv.main(argv) == 0
    out = capsys.readouterr().out
    assert "tasks: qualita 4" in out and "estimated input+output tokens" in out
    assert "within_budget: True" in out
    assert not (corpus / "synth-v2").exists()  # dry-run writes nothing
    # Hourly cap below plan triggers suggestion
    low = _argv(
        corpus,
        "est",
        "prepare",
        [corpus / "questions.jsonl"],
        "--quality-only",
        "--dry-run",
        "--max-calls-per-hour",
        "2",
    )
    assert vv.main(low) == 0
    out = capsys.readouterr().out
    assert "within_budget: False" in out and "--max-calls-per-hour >= 4" in out


def test_dry_run_budget_applies_flags_even_with_existing_budget(tmp_path, vv):
    work_dir = tmp_path / "lavoro"
    work_dir.mkdir()
    (work_dir / "budget.json").write_text(
        json.dumps({"calls": 10, "tokens": 5, "sol_calls": 0, "calls_per_hour": 3}),
        encoding="utf-8",
    )
    a = argparse.Namespace(max_calls=30000, max_tokens=None, max_calls_per_hour=None)
    b = vv.dry_run_budget(work_dir, a)
    assert (b.calls, b.tokens, b.calls_per_hour) == (30000, 5, 3)
    assert json.loads((work_dir / "budget.json").read_text("utf-8"))["calls"] == 10  # not written


# ------------------------------------------------------------------------- batch (--batch-judgments)

# Snapshot of default behavior (batch 1), taken before adding groups: prompt, cache key,
# plan, and tasks must remain identical.
QS_SNAPSHOT = [
    {
        "qid": "q1",
        "doc_id": "A",
        "type": "puntuale",
        "lingua": "it",
        "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        "question_alt": "x",
        "answer_texts": ["Il modulo richiede 12 V in corrente continua."],
        "header_text": None,
    },
    {
        "qid": "q2",
        "doc_id": "B",
        "type": "puntuale",
        "lingua": "en",
        "question": "Which voltage does the module require?",
        "question_alt": "x",
        "answer_texts": ["The module requires 12 V DC."],
        "header_text": None,
    },
    {
        "qid": "m1",
        "doc_id": "A",
        "type": "multihop2",
        "lingua": "it",
        "question": "Quale tensione serve e quanti giri fa il ventilatore?",
        "question_alt": "x",
        "answer_texts": ["Richiede 12 V.", "Gira a 1.800 giri."],
        "header_text": None,
    },
    {
        "qid": "t1",
        "doc_id": "C",
        "type": "tabella",
        "lingua": "it",
        "question": "Quanti kW ha il modello X?",
        "question_alt": "x",
        "answer_texts": ["Modello X | 4,5"],
        "header_text": "Modello | Potenza (kW)",
    },
]
SNAPSHOT_PROMPT_CHIAVE = {
    "q1": (
        "92762d8a4dcd60d885730a816de11b9febfc3f3f4a5689f40fea61ff1ef19f1b",
        "e06b35be1c65e44f2abf9e5b937258706bb04af9752aac8aa763621e4e61a03c",
    ),
    "q2": (
        "9f163cd06b0f1ff53fc1900ce1cdb8927a04096621d70697648728e56cb4aead",
        "fdd9f439a76161990297cbf5dcddac1cbb21d6381870219484871a36c2212fda",
    ),
    "m1": (
        "c66b8266616665c4036453cc7c4f727c4041aea80f19d88e5642c1b109363d37",
        "f5fd3d4ec4f4edaf34e625b195490115ea3ee6c41491e0667e6ddcc2f870ecc7",
    ),
    "t1": (
        "0836b47c5333f5a28ee1d5bcdf8a35dae9865409cfbad393b38d21d74b600647",
        "3dd95a6faf6fbb41593860a10c9f7bfc161745944803deaeb62dfd9dd48b3596",
    ),
}
SNAPSHOT_PIANO = "c6378d0e4f077345c9077f2b4124479b1131b4aff4328f8f3c84681755d2841b"
SNAPSHOT_COMPITI = "b5790f9b976fdbb4b7a3d17edac518b25ebe8d4fb2aca4b5279cf2affdaa0072"


def test_default_batch_1_matches_snapshot(vv):
    for q in QS_SNAPSHOT:
        p = vv.prompt_quality(q)
        key = vv.RR.cache_key(vv.MODEL, vv.THINKING, p)
        expected = SNAPSHOT_PROMPT_CHIAVE[q["qid"]]
        assert (hashlib.sha256(p.encode()).hexdigest(), key) == expected, q["qid"]
    tasks, plan = vv.build_quality_only_plan(QS_SNAPSHOT, split="train")
    assert "batch_giudizi" not in plan and "gruppi" not in plan
    assert all("gruppo" not in p for p in plan["domande"].values())

    def dump(x) -> str:
        return json.dumps(x, sort_keys=True, ensure_ascii=False)

    assert hashlib.sha256(dump(plan).encode()).hexdigest() == SNAPSHOT_PIANO
    assert hashlib.sha256(dump(tasks).encode()).hexdigest() == SNAPSHOT_COMPITI
    # Batch-1 run.json omits batch_giudizi (prior runs remain compatible)
    a = argparse.Namespace(quality_only=True, split="train", competitor_tokens=512, top=3)
    assert "batch_giudizi" not in vv.locked_params(a, [], None)
    a.batch_judgments = 1
    assert "batch_giudizi" not in vv.locked_params(a, [], None)


def test_group_reuses_single_prompt_definitions(vv):
    for lg in ("it", "en"):
        assert vv._QUALITY_DEF[lg] in vv._SYSTEM["qualita"][lg], lg


def test_prompt_group_structure_and_independence_instruction(vv):
    pairs = [QS_SNAPSHOT[0], QS_SNAPSHOT[1]]  # it and en: both instructions
    p = vv.prompt_group(pairs)
    assert "COPPIA 1 / PAIR 1\nDOMANDA / QUESTION: Quale tensione" in p
    assert "COPPIA 2 / PAIR 2\nDOMANDA / QUESTION: Which voltage" in p
    assert "INDIPENDENTEMENTE" in p and "INDEPENDENTLY" in p
    assert "lista JSON di 2 oggetti" in p and '"n": 1' in p
    assert "CITAZIONE / QUOTE: The module requires 12 V DC." in p
    # Single language: single instruction in that language
    only_it = vv.prompt_group([QS_SNAPSHOT[0]])
    assert "Ricevi 1 coppie" in only_it and "You receive" not in only_it
    # Table retains column header, like single prompt
    tab = vv.prompt_group([QS_SNAPSHOT[3]])
    assert "INTESTAZIONE DI COLONNA / COLUMN HEADER (solo contesto): Modello | Potenza (kW)" in tab


def _batch_questions(tmp_path: Path) -> Path:
    """Seven puntuale questions (it and en) written out of qid order: grouping sorts by qid."""
    rows = []
    for i in (5, 1, 7, 3, 2, 6, 4):
        it = i % 2 == 1
        rows.append(
            {
                "qid": f"q{i}",
                "doc_id": "A",
                "type": "puntuale",
                "lingua": "it" if it else "en",
                "question": f"Domanda numero {i} sul modulo {i}?"
                if it
                else f"Question number {i} about module {i}?",
                "question_alt": "alt",
                "answer_texts": [f"Citazione della domanda {i}."],
                "header_text": None,
            }
        )
    p = tmp_path / "batch_questions.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def _judgment_for(question: str) -> dict:
    n = len(question)
    return {
        "risponde": "si" if n % 3 else "no",
        "naturale": 1 + n % 5,
        "ambigua": "no",
        "nota": "",
    }


class BatchExecutor:
    """Mock executor for quality-only, single and grouped: judgment depends on question text.
    Groups containing a question in ``broken`` omit that item (incomplete list); groups
    containing a question in ``errors`` fail the call (status error, no output)."""

    def __init__(self, broken=(), errors=()):
        self.broken = set(broken)
        self.errors = set(errors)
        self.calls: list[str] = []

    def __call__(self, tasks, outdir, max_parallel):
        usage = {"totalTokens": 100, "input": 80, "output": 20, "cacheRead": 0, "reasoning": 0}
        res = {}
        for t in tasks:
            self.calls.append(t["id"])
            if t["id"].startswith("gruppo-"):
                pairs = re.findall(
                    r"COPPIA (\d+) / PAIR \1\nDOMANDA / QUESTION: (.*)", t["prompt"]
                )
                if any(d in self.errors for _, d in pairs):
                    res[t["id"]] = {
                        "status": "error",
                        "output": "",
                        "error": "simulated error",
                        "usage": usage,
                        "duration_s": 0.1,
                    }
                    continue
                items = [{"n": int(i), **_judgment_for(d)} for i, d in pairs if d not in self.broken]
                text = "```json\n" + json.dumps(items, ensure_ascii=False) + "\n```"
            else:
                question = re.search(r"DOMANDA / QUESTION: (.*)", t["prompt"]).group(1)
                text = (
                    "```json\n" + json.dumps(_judgment_for(question), ensure_ascii=False) + "\n```"
                )
            res[t["id"]] = {
                "status": "ok",
                "output": text,
                "error": None,
                "usage": usage,
                "duration_s": 0.1,
            }
        return res


def _plan_of(corpus, run):
    return json.loads((_run_dir_of(corpus, "train", run) / "lavoro" / "piano.json").read_text("utf-8"))


def _group_qids(corpus, run):
    return [g["qids"] for g in _plan_of(corpus, run)["gruppi"]]


def test_deterministic_grouping_by_qid(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "g3", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    groups = _group_qids(tmp_path, "g3")
    assert groups == [
        ["q1", "q2", "q3"],
        ["q4", "q5", "q6"],
        ["q7"],
    ]  # sorted by qid, last group shorter
    assert (
        vv.main(_argv(tmp_path, "g3b", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    assert _group_qids(tmp_path, "g3b") == groups
    ids = [g["id"] for g in _plan_of(tmp_path, "g3")["gruppi"]]
    assert ids == [g["id"] for g in _plan_of(tmp_path, "g3b")["gruppi"]]


def test_single_cache_checked_before_grouping(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "cac", "prepare", [qs], "--quality-only")) == 0
    )  # create directory
    cache = vv.RR.Cache(_run_dir_of(tmp_path, "train", "cac") / "lavoro" / "cache.jsonl")
    by_qid = {q["qid"]: q for q in _jsonl(qs)}
    for qid in ("q2", "q5"):  # already judged as single
        k = vv.RR.cache_key(vv.MODEL, vv.THINKING, vv.prompt_quality(by_qid[qid]))
        cache.put(k, "```json\n{}\n```", vv.MODEL, None)
    assert (
        vv.main(_argv(tmp_path, "cac", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    plan = _plan_of(tmp_path, "cac")
    assert plan["domande"]["q2"]["gruppo"] is None and plan["domande"]["q5"]["gruppo"] is None
    assert _group_qids(tmp_path, "cac") == [["q1", "q3", "q4"], ["q6", "q7"]]
    # Execution never calls already-judged questions: only the two groups
    ex = BatchExecutor()
    assert (
        vv.main(
            _argv(tmp_path, "cac", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=ex,
        )
        == 0
    )
    assert len(ex.calls) == 2 and all(c.startswith("gruppo-") for c in ex.calls)


def test_robust_group_parsing(vv):
    def el(i, answers="si"):
        return {"n": i, "risponde": answers, "naturale": 4, "ambigua": "no", "nota": "ok"}

    full = json.dumps([el(1), el(2), el(3)])
    parsed = vv.parse_group(f"```json\n{full}\n```", 3)
    assert sorted(parsed) == [1, 2, 3] and parsed[2]["risponde"] == "si"
    assert vv.parse_group("Here are the judgments: " + full + " thanks", 3) is not None
    # Missing item: remaining items parse, missing item is not guessed
    assert sorted(vv.parse_group(json.dumps([el(1), el(3)]), 3)) == [1, 3]
    # Item with unparseable fields is omitted
    bad_field = [el(1), {"n": 2, "risponde": "forse"}, el(3)]
    assert sorted(vv.parse_group(json.dumps(bad_field), 3)) == [1, 3]
    # Broken JSON, object instead of list, empty list
    assert vv.parse_group(full[:-3], 3) is None
    assert vv.parse_group(json.dumps(el(1)), 3) is None
    assert vv.parse_group(json.dumps([]), 3) == {}
    # Duplicate or out-of-range indices: group is unparseable (cannot tell which pair)
    assert vv.parse_group(json.dumps([el(1), el(1), el(3)]), 3) is None
    assert vv.parse_group(json.dumps([el(0), el(1), el(2)]), 3) is None
    assert vv.parse_group(json.dumps([el(1), el(2), el(4)]), 3) is None
    assert vv.parse_group("", 3) is None and vv.parse_group(None, 3) is None


def test_group_validator_and_quota_guard(vv):
    plan = {"gruppi": [{"id": "gruppo-x_V", "qids": ["a", "b"], "n": 2}]}
    validate = vv._group_validator(plan)
    one = {"n": 1, "risponde": "si", "naturale": 3, "ambigua": "no"}
    two = {"n": 2, "risponde": "no", "naturale": 2, "ambigua": "no"}
    full = json.dumps([one, two])
    assert validate("gruppo-x_V", full) is True
    # Missing pair: group is invalid (counts as failure for circuit breaker)
    assert validate("gruppo-x_V", json.dumps([one])) is False
    # Single task validated as usual
    assert validate("qualita-abc_V", '{"risponde": "si", "naturale": 4, "ambigua": "no"}') is True
    # 429 guard does not mistake a judgment list for a quota message
    assert vv._valid_any_or_group_response(full) is True
    assert (
        vv._valid_any_or_group_response("You have hit your ChatGPT usage limit. Try again in ~5 min.")
        is False
    )


def test_batch_produces_identical_valide_jsonl_to_batch_1(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert vv.main(_argv(tmp_path, "one", "prepare", [qs], "--quality-only")) == 0
    assert (
        vv.main(
            _argv(tmp_path, "one", "run", [qs], "--quality-only"), executor=BatchExecutor()
        )
        == 0
    )
    assert (
        vv.main(_argv(tmp_path, "three", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    ex = BatchExecutor()
    assert (
        vv.main(
            _argv(tmp_path, "three", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=ex,
        )
        == 0
    )
    assert len(ex.calls) == 3 and all(c.startswith("gruppo-") for c in ex.calls)
    one = [json.dumps(r, sort_keys=True) for r in _train_valid(tmp_path, "one")]
    three = [json.dumps(r, sort_keys=True) for r in _train_valid(tmp_path, "three")]
    assert three == one and len(one) == 7
    summary = json.loads((_run_dir_of(tmp_path, "train", "three") / "riepilogo.json").read_text("utf-8"))
    assert summary["batch"]["gruppi"] == {"totali": 3, "ok": 3, "invalidi": 0, "mancanti": 0}
    assert summary["batch"]["domande_ripiegate_sul_singolo"] == 0


def _train_valid(corpus, run):
    return _jsonl(_run_dir_of(corpus, "train", run) / "valide.jsonl")


def test_batch_fallback_to_single_in_same_run(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "fb", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    # Group [q1, q2, q3] omits q2: q1 and q3 stay, q2 falls back to single
    ex = BatchExecutor(broken={"Question number 2 about module 2?"})
    assert (
        vv.main(
            _argv(tmp_path, "fb", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=ex,
        )
        == 0
    )
    assert len(ex.calls) == 4 and sum(c.startswith("qualita-") for c in ex.calls) == 1
    by_qid = {r["qid"]: r for r in _train_valid(tmp_path, "fb")}
    assert all(r["qualita"] is not None and r["valida"] is not None for r in by_qid.values())
    summary = json.loads((_run_dir_of(tmp_path, "train", "fb") / "riepilogo.json").read_text("utf-8"))
    assert summary["batch"]["gruppi"] == {"totali": 3, "ok": 2, "invalidi": 1, "mancanti": 0}
    assert summary["batch"]["domande_ripiegate_sul_singolo"] == 1
    assert summary["batch"]["di_cui_giudicate_dal_singolo"] == 1
    assert summary["letture"]["qualita:letto"] == 7 and summary["letture"]["qualita:da_gruppo"] == 6


def test_batch_errored_group_falls_back_and_is_counted(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert vv.main(_argv(tmp_path, "one", "prepare", [qs], "--quality-only")) == 0
    assert (
        vv.main(
            _argv(tmp_path, "one", "run", [qs], "--quality-only"), executor=BatchExecutor()
        )
        == 0
    )
    assert (
        vv.main(_argv(tmp_path, "err", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    # Group [q4, q5, q6] fails: no cached output, all 3 questions fall back to single in same run
    ex = BatchExecutor(errors={"Question number 4 about module 4?"})
    assert (
        vv.main(
            _argv(tmp_path, "err", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=ex,
        )
        == 0
    )
    assert len(ex.calls) == 6 and sum(c.startswith("qualita-") for c in ex.calls) == 3
    assert [json.dumps(r, sort_keys=True) for r in _train_valid(tmp_path, "err")] == [
        json.dumps(r, sort_keys=True) for r in _train_valid(tmp_path, "one")
    ]
    summary = json.loads((_run_dir_of(tmp_path, "train", "err") / "riepilogo.json").read_text("utf-8"))
    assert summary["batch"]["gruppi"] == {"totali": 3, "ok": 2, "invalidi": 0, "mancanti": 1}
    assert summary["batch"]["domande_ripiegate_sul_singolo"] == 3
    assert summary["batch"]["di_cui_giudicate_dal_singolo"] == 3


def test_batch_max_calls_counts_actual_calls(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "cap", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    ex = BatchExecutor()
    exit_code = vv.main(
        _argv(
            tmp_path,
            "cap",
            "run",
            [qs],
            "--quality-only",
            "--batch-judgments",
            "3",
            "--chunk-size",
            "1",
            "--max-calls",
            "2",
        ),
        executor=ex,
    )
    assert exit_code == 3 and len(ex.calls) == 2  # three groups, two calls: third does not start


def test_batch_legacy_lock_recorded_and_resumed(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "lk", "prepare", [qs], "--quality-only")) == 0
    )  # prior run: no batch_giudizi field
    rdir = _run_dir_of(tmp_path, "train", "lk")
    assert "batch_giudizi" not in json.loads((rdir / "run.json").read_text("utf-8"))
    # Batch-1 plan cannot resume at 3 without re-preparing
    assert (
        vv.main(
            _argv(tmp_path, "lk", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=MockExecutor(fail=True),
        )
        == 1
    )
    # Explicit upgrade to 3 on a run without the field is allowed and recorded
    assert (
        vv.main(_argv(tmp_path, "lk", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    assert json.loads((rdir / "run.json").read_text("utf-8"))["batch_giudizi"] == 3
    # Locked to 3: neither batch 1 nor another value is allowed
    assert (
        vv.main(
            _argv(tmp_path, "lk", "run", [qs], "--quality-only"), executor=MockExecutor(fail=True)
        )
        == 1
    )
    assert vv.main(_argv(tmp_path, "lk", "prepare", [qs], "--quality-only")) == 1
    assert (
        vv.main(
            _argv(tmp_path, "lk", "run", [qs], "--quality-only", "--batch-judgments", "5"),
            executor=MockExecutor(fail=True),
        )
        == 1
    )
    ex = BatchExecutor()
    assert (
        vv.main(
            _argv(tmp_path, "lk", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=ex,
        )
        == 0
    )


def test_batch_reprepare_does_not_rejudge(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "rp", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    assert (
        vv.main(
            _argv(tmp_path, "rp", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=BatchExecutor(),
        )
        == 0
    )
    before = _group_qids(tmp_path, "rp")
    # Re-preparing at the same batch size preserves groups: zero calls on next run
    assert (
        vv.main(_argv(tmp_path, "rp", "prepare", [qs], "--quality-only", "--batch-judgments", "3"))
        == 0
    )
    assert _group_qids(tmp_path, "rp") == before
    f = MockExecutor(fail=True)
    assert (
        vv.main(
            _argv(tmp_path, "rp", "run", [qs], "--quality-only", "--batch-judgments", "3"),
            executor=f,
        )
        == 0
    )
    assert not f.calls


def test_batch_prepare_estimate_and_no_writes_in_dry_run(tmp_path, vv, capsys):
    qs = _batch_questions(tmp_path)
    argv = _argv(
        tmp_path, "est", "prepare", [qs], "--quality-only", "--dry-run", "--batch-judgments", "3"
    )
    assert vv.main(argv) == 0
    out = capsys.readouterr().out
    assert "judgments per call 3: 3 groups" in out
    assert "tasks: groups 3, total 3 calls" in out
    assert not (tmp_path / "synth-v2").exists()


def test_batch_invalid_flags_rejected(tmp_path, vv):
    qs = _batch_questions(tmp_path)
    base = [
        "prepare",
        "--run",
        "f",
        "--split",
        "train",
        "--questions",
        str(qs),
        "--out-root",
        str(tmp_path / "synth-v2"),
    ]
    assert vv.main([*base, "--batch-judgments", "3"]) == 2  # missing --quality-only
    assert vv.main([*base, "--quality-only", "--batch-judgments", "0"]) == 2
    assert vv.main([*base, "--quality-only", "--batch-judgments", "21"]) == 2
    assert not (tmp_path / "synth-v2").exists()
