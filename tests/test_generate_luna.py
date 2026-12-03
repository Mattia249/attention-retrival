# ruff: noqa: E501
"""Training question generation with Luna (``scripts/generate_luna.py``): all offline, mock executor, mock corpus."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import time
from pathlib import Path

import pytest

from cr.data import repair_run as RR
from cr.data import synth

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "generate_luna.py"
    spec = importlib.util.spec_from_file_location("generate_luna_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load()

FILLER_LINES = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)
QUOTA_MSG = "You have hit your ChatGPT usage limit (plus plan). Try again in ~87 min."
TRAIN = ["a" * 16, "b" * 16, "c" * 16]
EXCLUDED = "e" * 16
DEV, TEST, CONTRACT = "d" * 16, "f" * 16, "1" * 16


def _text(n_pages: int = 8, k: int = 0) -> str:
    parts = []
    for n in range(n_pages):
        line = (
            f"Il parametro P{n} dell'impianto Alfa{k}-{n} è fissato a {100 + n} kPa dal costruttore "
            "Beta Industriale S.p.A. nel 2023."
        )
        body = "\n".join((*FILLER_LINES, line, *FILLER_LINES, *FILLER_LINES))
        parts.append(f"[[pagina {n}]]\n{body}\n")
    return "".join(parts)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    extracted = tmp_path / "extracted"
    rows = [
        (TRAIN[0], "train", "principale", "scheda", "it", "g-a"),
        (TRAIN[1], "train", "principale", "scheda", "it", "g-b"),
        (TRAIN[2], "train", "principale", "bilancio", "it", "g-c"),
        (EXCLUDED, "train", "principale", "scheda", "it", "g-e"),
        (CONTRACT, "train", "controllo_facile", "contratto", "en", "g-1"),
        (DEV, "dev", "principale", "scheda", "it", "g-d"),
        (TEST, "test", "principale", "scheda", "it", "g-f"),
    ]
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"]
        )
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], r[4], "Beta Industriale", r[5], 8, "x.pdf"])
    for k, d in enumerate((*TRAIN, EXCLUDED, DEV, TEST)):
        (extracted / d).mkdir(parents=True)
        (extracted / d / "text.txt").write_text(_text(k=k), encoding="utf-8")
    manifest = [
        {
            "doc_id": d,
            "emittente": "Beta Industriale",
            "titolo": "Scheda tecnica",
            "anno": 2023,
            "tipo": "scheda",
        }
        for d in (*TRAIN, EXCLUDED, DEV, TEST)
    ]
    (tmp_path / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8"
    )
    (tmp_path / "splits" / "esclusi_estrazione.json").write_text(
        json.dumps({"esclusi": {EXCLUDED: "senza testo"}}), encoding="utf-8"
    )
    monkeypatch.setattr(G, "MANIFEST", tmp_path / "manifest.jsonl")
    monkeypatch.setattr(G, "DOCUMENTS_CSV", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(G, "EXCLUDED_JSON", tmp_path / "splits" / "esclusi_estrazione.json")
    monkeypatch.setattr(G, "EXTRACTED_DIR", extracted)
    monkeypatch.setattr(G, "DEV_V1", tmp_path / "dev.jsonl")
    monkeypatch.setattr(G, "DEV_DIFFICULTY", tmp_path / "dev_diff.jsonl")
    return tmp_path


class MockExecutor:
    """Mock executor: for each window, replies with questions built from the received passage."""

    def __init__(self, with_429=False, quota_after=None, error_ids=()):
        self.calls: list[str] = []
        self.with_429, self.quota_after, self.error_ids = with_429, quota_after, set(error_ids)

    def response(self, prompt: str) -> str:
        passage = prompt.split("--- BRANO / PASSAGE ---")[1]
        line = next(r for r in passage.splitlines() if "parametro P" in r)
        n = int(line.split("parametro P")[1].split(" ")[0])
        plant = re.search(r"impianto (\S+) è", line).group(1)
        q = f"Qual è il valore in kPa di P{n} per l'impianto {plant} secondo Beta Industriale nel 2023?"
        fields = {"chiave": f"{100 + n} kPa", "ambito": "Beta Industriale"}
        questions = [
            {"domanda": q, "citazione": line, **fields},
            {
                "domanda": "Quale tolleranza dichiara il costruttore Beta Industriale per Alfa nel 2023?",
                "citazione": "Questa frase non compare in nessun punto del brano che hai ricevuto.",
                **fields,
            },
            {
                "domanda": f"Cosa dice il testo sul parametro P{n} per l'impianto {plant} del costruttore?",
                "citazione": line,
                **fields,
            },
            {"domanda": q, "citazione": line, **fields},
        ]
        obj = {"domande": questions}
        if self.with_429:
            obj["nota"] = "valore 429"
        return "```json\n" + json.dumps(obj) + "\n```"

    def __call__(self, tasks, outdir, max_parallel):
        res = {}
        for t in tasks:
            self.calls.append(t["id"])
            if t["id"] in self.error_ids:
                res[t["id"]] = {"status": "error", "output": "", "error": "boom", "usage": {}}
                continue
            if self.quota_after is not None and len(self.calls) > self.quota_after:
                out = QUOTA_MSG
            else:
                out = self.response(t["prompt"])
            res[t["id"]] = {
                "status": "ok",
                "output": out,
                "error": None,
                "usage": {
                    "totalTokens": 1000,
                    "input": 800,
                    "output": 200,
                    "cacheRead": 0,
                    "reasoning": 50,
                },
                "duration_s": 0.1,
            }
        return res


def _args(corpus, *extra, cmd="run", run="t1"):
    return [
        cmd,
        "--run",
        run,
        "--out-root",
        str(corpus / "synth"),
        "--window-tokens",
        "400",
        "--questions-per-window",
        "4",
        *extra,
    ]


def _run_dir(corpus, run="t1"):
    return corpus / "synth" / f"train-p3-luna-{run}"


def _questions(corpus, run="t1"):
    return synth._read_jsonl(_run_dir(corpus, run) / f"train-p3-luna-{run}.jsonl")


def _log(corpus, run="t1"):
    return synth._read_jsonl(_run_dir(corpus, run) / f"train-p3-luna-{run}.tentativi.jsonl")


# ------------------------------------------------------------------------------------- documents


def test_training_documents(corpus):
    docs = G.load_train()
    # train + principale, excluding extracted-excluded and unextracted contract
    assert [d.doc_id for d in docs] == sorted(TRAIN)
    assert all(d.split == "train" for d in docs)
    assert docs[0].meta["emittente"] == "Beta Industriale"


def test_train_dev_test_disjointness():
    G.verify_disjointness({"a", "b"}, {"c", "d"}, {"g1"}, {"g2"})
    with pytest.raises(ValueError, match="present in dev/test"):
        G.verify_disjointness({"a", "b"}, {"b", "d"})
    with pytest.raises(ValueError, match="groups"):
        G.verify_disjointness({"a"}, {"c"}, {"g1"}, {"g1"})


def test_startup_rejected_if_training_doc_in_frozen_dev(corpus):
    (corpus / "dev.jsonl").write_text(json.dumps({"doc_id": TRAIN[0]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="present in dev/test"):
        G.load_train()
    assert G.main(_args(corpus, "--dry-run")) == 1


def test_disjointness_on_real_data():
    if not G.DOCUMENTS_CSV.is_file() or not G.EXTRACTED_DIR.is_dir():
        pytest.skip("data not present")
    rows, eval_ids = G.document_sets()  # raises if train and dev/test overlap
    assert rows and not ({r["doc_id"] for r in rows} & eval_ids)
    assert len(rows) == 348


def test_stratify_by_lang_and_type_with_fixed_seed():
    docs = [
        synth.SynthDoc(f"{i:016d}", "x", {"tipo": t}, lg)
        for i, (lg, t) in enumerate([("it", "a")] * 30 + [("en", "a")] * 20 + [("it", "b")] * 3)
    ]
    s1 = G.stratify(docs, 10, 5)
    assert s1 == G.stratify(docs, 10, 5) and len(s1) == 10
    strata = {(d.lang, d.meta["tipo"]) for d in s1}
    assert strata == {("it", "a"), ("en", "a"), ("it", "b")}  # small stratum still included
    assert G.stratify(docs, 10, 6) != s1
    assert len(G.stratify(docs, 999, 0)) == len(docs)


# --------------------------------------------------------------------------------------- dry run


def test_dry_run_does_not_call_or_write(corpus, capsys):
    f = MockExecutor()
    assert G.main(_args(corpus, "--dry-run"), executor=f) == 0
    out = capsys.readouterr().out
    assert not f.calls and not (corpus / "synth").exists()
    assert "windows" in out and "18" in out  # 3 docs x 6 single-page windows
    assert "estimated_input_tokens" in out and "within_budget" in out


# ------------------------------------------------------------------------------- full run


def test_full_run_filters_log_and_resume(corpus):
    f = MockExecutor()
    assert G.main(_args(corpus, "--max-parallel", "4"), executor=f) == 0
    rdir = _run_dir(corpus)
    assert len(f.calls) == 18 and len(set(f.calls)) == 18
    questions = _questions(corpus)
    assert len(questions) == 18  # one good question per window: other three rejected
    texts = {d: (corpus / "extracted" / d / "text.txt").read_text("utf-8") for d in TRAIN}
    for q in questions:
        s, e = q["answer_char_spans"][0]
        assert texts[q["doc_id"]][s:e] == q["answer_text"]  # verbatim quote verified
        assert q["doc_id"] in TRAIN and q["split"] == "train" and q["hop2"] is None
        assert q["teacher_filter"] is None and q["lingua"] == "it" and q["type"] == "puntuale"
        g = q["generator"]
        assert g["model"] == "openai-codex/gpt-6-luna" and g["prompt_version"] == "p3l2"
        assert g["self_check"]["scope"] == "Beta Industriale"
        assert g["self_check"]["key"].endswith(" kPa")
        assert g["temperature"] is None
        assert q["finestra"][0] <= s < e <= q["finestra"][1] and len(q["pagine"]) == 2
        assert q["qid"].startswith("sy-")
    log = _log(corpus)
    assert len(log) == 18
    r = log[0]
    assert r["proposed"] == 4 and r["accepted"] == 1 and r["tokens"] == 1000
    assert r["tokens_in"] == 800 and r["tokens_out"] == 200
    assert r["reasons"]["quote_not_found"] == 1 and r["reasons"]["duplicate"] == 1
    assert r["reasons"]["passage_dependent"] == 1
    assert (
        r["reasons"]["scope_not_in_question"] == 1
    )  # self-check: question 3 does not name the issuer
    summary = json.loads((rdir / "riepilogo.json").read_text("utf-8"))
    assert summary["accepted"] == 18 and summary["proposed"] == 72 and summary["windows_missing"] == 0
    assert summary["rejection_reasons"]["quote_not_found"] == 18
    assert summary["registry"]["calls"] == 18
    # Isolated work dir with written budget (sol_calls = 0: Luna only)
    budget = json.loads((rdir / "lavoro" / "budget.json").read_text("utf-8"))
    assert budget["calls"] == 400 and budget["tokens"] == 3_000_000 and budget["sol_calls"] == 0
    assert RR._registry_path(rdir / "lavoro").is_file() and (rdir / "lavoro" / "cache.jsonl").is_file()
    # Resume: zero new calls, identical output (including qids)
    before = (rdir / "train-p3-luna-t1.jsonl").read_text("utf-8")
    f2 = MockExecutor()
    assert G.main(_args(corpus), executor=f2) == 0
    assert not f2.calls and (rdir / "train-p3-luna-t1.jsonl").read_text("utf-8") == before


def test_matches_synth_generate_logic(corpus):
    """Kept questions match ``synth.generate`` (p3) on identical responses: only the backend differs."""
    f = MockExecutor()
    assert G.main(_args(corpus), executor=f) == 0
    mine = {q["qid"]: q for q in _questions(corpus)}

    class Client:
        model = "mock"

        def chat(self, messages, *, max_tokens, temperature, thinking=False):
            prompt = "\n\n".join(m["content"] for m in messages)
            return {
                "text": f.response(prompt),
                "finish": "stop",
                "prompt_tokens": 1,
                "output_tokens": 1,
                "seconds": 0.0,
            }

    docs = list(G.load_train())
    for d in docs:
        G.complete_tables(d)
    synth.generate(
        docs,
        Client(),
        corpus / "ref",
        "train-p3-luna-t1",  # same run name -> same qid
        target=10**6,
        questions_per_window=4,
        window_tokens=400,
        windows_per_doc=10**9,
        max_per_doc=10**6,
        prompt_version="p3",
    )
    ref = {q["qid"]: q for q in synth._read_jsonl(corpus / "ref" / "train-p3-luna-t1.jsonl")}
    assert set(ref) == set(mine) and len(ref) == 18
    for qid, r in ref.items():
        m = mine[qid]
        for k in (
            "doc_id",
            "type",
            "question",
            "answer_char_spans",
            "answer_text",
            "header_text",
            "hop2",
            "lingua",
            "finestra",
            "pagine",
            "teacher_filter",
            "split",
        ):
            assert m[k] == r[k], k
        # Same logic and kept questions; only the version label (and self-check fields) differ
        assert (
            m["generator"]["prompt_version"] == "p3l2" and r["generator"]["prompt_version"] == "p3"
        )
        assert m["generator"]["context_lines"] == r["generator"]["context_lines"]


def test_single_prompt_and_p3_rules(corpus):
    f = MockExecutor()
    G.main(_args(corpus, "--max-windows", "1"), executor=f)
    cache = RR.Cache(_run_dir(corpus) / "lavoro" / "cache.jsonl")
    assert len(cache) == 1
    d = G.load_train()[0]
    item = next(
        v
        for v in G.plan(
            [d],
            window_tokens=400,
            per_doc=10**9,
            seed=0,
            questions_per_window=4,
            max_windows=None,
        )
        if not v.index
    )
    # p3 system rules (rule 7 on index, exact names) and data in a single prompt string
    assert (
        "Do not ask about the index" in item.prompt or "Non fare domande su indice" in item.prompt
    )
    assert "Beta Industriale" in item.prompt and "BRANO / PASSAGE" in item.prompt
    assert re.fullmatch(r"[A-Za-z0-9_-]+", item.tid) and item.tid.count("_") == 1


# ------------------------------------------------------------------------------ caps and quota


def test_call_cap_stops_and_resumes_without_double_charging(corpus):
    f = MockExecutor()
    argv = _args(corpus, "--chunk-size", "5", "--max-calls", "10")
    assert G.main(argv, executor=f) == 3  # two chunks of 5; third does not fit
    assert len(f.calls) == 10
    assert not (_run_dir(corpus) / "lavoro" / "PAUSE.json").exists()
    assert len(_questions(corpus)) == 10  # partial outputs still written
    f2 = MockExecutor()
    assert G.main(_args(corpus, "--chunk-size", "5", "--max-calls", "30"), executor=f2) == 0
    assert len(f2.calls) == 8 and not set(f.calls) & set(f2.calls)
    assert len(_questions(corpus)) == 18
    budget = json.loads((_run_dir(corpus) / "lavoro" / "budget.json").read_text("utf-8"))
    assert budget["calls"] == 30


def test_quota_message_writes_pause_and_blocks_auto_resume(corpus):
    f = MockExecutor(quota_after=4)
    assert G.main(_args(corpus, "--chunk-size", "4"), executor=f) == 3
    pause = _run_dir(corpus) / "lavoro" / "PAUSE.json"
    assert pause.is_file() and "quota" in json.loads(pause.read_text("utf-8"))["reason"]
    n = len(f.calls)
    assert n <= 8  # stopped at the chunk that saw the quota message
    f2 = MockExecutor()
    assert G.main(_args(corpus, "--chunk-size", "4"), executor=f2) == 3  # manual resume only
    assert not f2.calls
    pause.unlink()
    time.sleep(1.1)  # circuit breaker counts only registry rows after startup (1s timestamp)
    assert G.main(_args(corpus, "--chunk-size", "4"), executor=f2) == 0
    assert f2.calls and len(_questions(corpus)) == 18


def test_number_429_in_quote_is_not_quota_error(corpus):
    f = MockExecutor(with_429=True)
    assert G.main(_args(corpus), executor=f) == 0
    assert not (_run_dir(corpus) / "lavoro" / "PAUSE.json").exists()
    assert len(RR.Cache(_run_dir(corpus) / "lavoro" / "cache.jsonl")) == 18
    assert RR.is_quota_error("HTTP 429 Too Many Requests")  # original filter restored


def test_failed_windows_retry_and_exit_code_reflects_missing(corpus):
    base = MockExecutor()
    G.main(_args(corpus, "--max-windows", "3"), executor=base)  # discover task IDs
    broken_id = base.calls[1]
    f = MockExecutor(error_ids=[broken_id])
    run_id = "t2"
    code = G.main(_args(corpus, "--max-windows", "3", run=run_id), executor=f)
    assert code == 4  # calls finished, one window missing result
    summary = json.loads((_run_dir(corpus, run_id) / "riepilogo.json").read_text("utf-8"))
    assert summary["windows_missing"] == 1 and summary["windows_with_result"] == 2
    f2 = MockExecutor()
    assert G.main(_args(corpus, "--max-windows", "3", run=run_id), executor=f2) == 0
    assert f2.calls == [broken_id]


def test_run_locked_on_parameters(corpus):
    assert G.main(_args(corpus, "--max-windows", "1"), executor=MockExecutor()) == 0
    argv = _args(corpus, "--max-windows", "1")
    argv[argv.index("--questions-per-window") + 1] = "3"
    f = MockExecutor()
    assert G.main(argv, executor=f) == 1 and not f.calls
    run = json.loads((_run_dir(corpus) / "run.json").read_text("utf-8"))
    assert run["prompt_version"] == "p3l2" and run["questions_per_window"] == 4


def test_max_parallel_above_16_rejected(corpus):
    assert G.main(_args(corpus, "--max-parallel", "24", "--dry-run")) == 2
    assert G.main(_args(corpus, "--max-parallel", "16", "--dry-run")) == 0


def test_stratified_pilot_with_window_cap(corpus):
    f = MockExecutor()
    assert G.main(_args(corpus, "--pilot", "2", "--max-windows", "5"), executor=f) == 0
    assert len(f.calls) == 5
    assert len({c.split("-")[0] for c in f.calls}) == 2  # two docs, windows distributed
    assert {q["doc_id"] for q in _questions(corpus)} <= set(TRAIN)


# ------------------------------------------------------------------------- estimate, overlap, quality


def test_estimate_extrapolates_to_target(corpus):
    G.main(_args(corpus), executor=MockExecutor())
    assert G.main(_args(corpus, "--target", "180", cmd="estimate")) == 0
    res = json.loads((_run_dir(corpus) / "stima.json").read_text("utf-8"))
    assert res["kept_per_window"] == 1.0 and res["tokens_per_kept_question"] == 1000
    assert res["windows_needed"] == 180 and res["calls_needed"] == 180
    assert res["tokens_needed"] == 180_000
    assert res["available_training_windows"] == 18 and res["question_ceiling"] == 18
    assert res["target_reachable_with_all_windows"] is False


def test_lexical_overlap_against_dev(corpus):
    G.main(_args(corpus), executor=MockExecutor())
    ref = [
        {
            "w512": {
                "window_overlap": 0.6,
                "answer_overlap": 0.4,
                "trivial_copy": False,
                "answer_copy": False,
            },
            "w2048": {
                "window_overlap": 0.8,
                "answer_overlap": 0.4,
                "trivial_copy": True,
                "answer_copy": False,
            },
        }
    ]
    (corpus / "dev_diff.jsonl").write_text(json.dumps(ref[0]) + "\n", encoding="utf-8")
    assert G.main(_args(corpus, cmd="overlap")) == 0
    res = json.loads((_run_dir(corpus) / "sovrapposizione.json").read_text("utf-8"))
    run = res["run"]
    assert run["n_questions"] == 18 and 0 < run["w512"]["mean"] <= 1
    assert run["w2048"]["mean"] >= run["w512"]["mean"] - 1e-9
    assert res["dev_p2r1"]["w512"]["mean_window_overlap"] == 0.6
    rows = synth._read_jsonl(_run_dir(corpus) / "sovrapposizione.jsonl")
    assert len(rows) == 18 and all("answer" in r for r in rows)


class MockAudit:
    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, tasks, outdir, max_parallel):
        res = {}
        for i, t in enumerate(tasks):
            self.calls.append(t)
            severe = i % 5 == 0
            out = json.dumps(
                {
                    "corretta": "si",
                    "autonoma": "no" if severe else "si",
                    "intestazione_ok": "non_applicabile",
                    "gravita": "grave" if severe else "nessuna",
                    "difetti": ["ambito"] if severe else [],
                    "nota": "x 429",
                }
            )
            res[t["id"]] = {
                "status": "ok",
                "output": out,
                "error": None,
                "usage": {"totalTokens": 500},
                "duration_s": 0.1,
            }
        return res


def test_blind_quality_sample_with_terra(corpus):
    G.main(_args(corpus), executor=MockExecutor())
    fa = MockAudit()
    argv = _args(corpus, "--n", "10", "--seed", "3", cmd="quality-sample")
    assert G.main([*argv, "--dry-run"], executor=fa) == 0 and not fa.calls
    assert G.main(argv, executor=fa) == 0
    assert len(fa.calls) == 10
    c = fa.calls[0]
    assert c["model"] == "openai-codex/gpt-6.1-terra" and c["thinking"] == "medium"
    # Rubric matches pass-2 and prompt does not reveal origin or qid
    assert "Revisioni in cieco" in c["prompt"] and "⟦" in c["prompt"]
    assert "sy-" not in c["prompt"] and "Luna" not in c["prompt"]
    qdir = _run_dir(corpus) / "qualita"
    report = json.loads((qdir / "report.json").read_text("utf-8"))
    assert report["evaluated"] == 10 and report["severe"]["k"] == 2 and report["severe"]["n"] == 10
    assert report["standalone_no"]["k"] == 2 and report["correct_not_yes"]["k"] == 0
    assert "wilson95" in report["severe"]
    # Isolated work dir from generation, with its own budget
    assert (qdir / "lavoro" / "budget.json").is_file()
    assert (qdir / "audit_chiave.json").is_file() and (qdir / "audit_in.jsonl").is_file()
    regs = RR.Registry(RR._registry_path(qdir / "lavoro")).rows()
    assert len(regs) == 10 and {r["tier"] for r in regs} == {"audit"}
    gen = RR.Registry(RR._registry_path(_run_dir(corpus) / "lavoro")).rows()
    assert len(gen) == 18  # audit does not touch generation registry
    # Same seed -> same sample
    sample1 = [r["id"] for r in synth._read_jsonl(qdir / "audit_in.jsonl")]
    assert sample1 == [f"a{i:04d}" for i in range(1, 11)]
    key_map = json.loads((qdir / "audit_chiave.json").read_text("utf-8"))["chiave"]
    c2 = G.sample_questions(_questions(corpus), 10, 3)
    assert [x["qid"] for x in c2] == [key_map[f"a{i:04d}"]["qid"] for i in range(1, 11)]


def test_full_run_reuses_windows_paid_by_pilot(corpus):
    f1 = MockExecutor()
    assert G.main(_args(corpus, "--pilot", "2", "--max-windows", "5"), executor=f1) == 0
    assert len(f1.calls) == 5 and len(_questions(corpus)) == 5
    f2 = MockExecutor()  # same run, same command without pilot limits
    assert G.main(_args(corpus), executor=f2) == 0
    assert len(f2.calls) == 13 and not set(f1.calls) & set(f2.calls)
    assert len(_questions(corpus)) == 18
    assert json.loads((_run_dir(corpus) / "run.json").read_text("utf-8"))["pilot"] == 0


# ------------------------------------------------------------------------------------- p3l2


def test_prompt_p3l2_has_new_rules_and_no_passage_editions(corpus):
    d = G.load_train()[0]
    d.text = d.text.replace(
        "Il costruttore garantisce", "Aggiornato a ottobre 2022. Il costruttore garantisce"
    )
    item = next(
        v
        for v in G.plan(
            [d],
            window_tokens=400,
            per_doc=10**9,
            seed=0,
            questions_per_window=4,
            max_windows=None,
        )
        if not v.index and "ottobre 2022" in v.prompt
    )
    assert (
        "edizione / edition" not in item.prompt
    )  # passage is in prompt, but not as a scope hint
    assert synth.detect_scope(
        [d.text[item.win.start : item.win.end]]
    )  # (p3 hint would have been emitted)
    assert (
        '"chiave"' in item.prompt
        and "\n13. " in item.prompt
        and "\n8. Rispondi" not in item.prompt
    )
    assert G.PROMPT_VERSION == "p3l2" and G.PROMPT_BASE == "p3"


def _one_window(corpus):
    d = G.load_train()[0]
    G.complete_tables(d)
    item = next(
        v
        for v in G.plan(
            [d],
            window_tokens=400,
            per_doc=10**9,
            seed=0,
            questions_per_window=4,
            max_windows=None,
        )
        if not v.index
    )
    line = next(
        r for r in d.text[item.win.start : item.win.end].splitlines() if "parametro P" in r
    )
    return d, item, line


def test_process_window_applies_literal_filters_and_self_check(corpus):
    d, item, line = _one_window(corpus)
    n = int(line.split("parametro P")[1].split(" ")[0])
    q = f"Qual è il valore in kPa di P{n} per l'impianto secondo Beta Industriale nel 2023?"
    ok = {"chiave": f"{100 + n} kPa", "ambito": "Beta Industriale"}
    proposed = [
        {"domanda": q, "citazione": line, **ok},
        {"domanda": q.replace("2023?", "2023, edizione maggio 2019?"), "citazione": line, **ok},
        {
            "domanda": q.replace("valore", "livello"),
            "citazione": line,
            "chiave": "999 kPa",
            "ambito": "-",
        },
        {"domanda": q.replace("valore", "numero"), "citazione": line},  # missing self-check
    ]
    raw = json.dumps({"domande": proposed})
    acc, row = G.process_window(
        d, item.win, raw, run_name="x", model="m", context=[], seen=set()
    )
    assert len(acc) == 1 and acc[0]["generator"]["self_check"] == {
        "key": f"{100 + n} kPa",
        "scope": "Beta Industriale",
    }
    assert row["reasons"]["edition_not_in_meta"] == 1
    assert row["reasons"]["key_not_in_quote"] == 1
    assert row["reasons"]["missing_self_check"] == 1
    rejects = [s for s in row["rejections"] if isinstance(s, dict)]
    assert {s["key"] for s in rejects} == {
        f"{100 + n} kPa",
        "999 kPa",
        None,
    }  # log preserves Luna's key


def test_rebuild_refuses_other_prompt_version_and_leaves_untouched(corpus):
    assert G.main(_args(corpus, "--max-windows", "2"), executor=MockExecutor()) == 0
    rdir = _run_dir(corpus)
    run = json.loads((rdir / "run.json").read_text("utf-8"))
    run["prompt_version"] = "p3"  # like pilota1
    (rdir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in rdir.glob("*.json*")}
    assert G.main(_args(corpus, cmd="rebuild", run="t1")) == 1
    assert {p.name: p.read_bytes() for p in rdir.glob("*.json*")} == before
    f = MockExecutor()
    assert G.main(_args(corpus, "--max-windows", "2"), executor=f) == 1 and not f.calls  # lock


def test_replay_filters_on_audited_kept_questions(corpus):
    G.main(_args(corpus, "--max-windows", "6"), executor=MockExecutor())
    questions = _questions(corpus)
    assert len(questions) == 6
    # Two defective (invented edition, list intro) among kept questions; rest clean
    questions[0] = {
        **questions[0],
        "question": questions[0]["question"].replace("2023?", "edizione maggio 2019?"),
    }
    questions[1] = {
        **questions[1],
        "answer_text": questions[1]["answer_text"] + " Le condizioni sono le seguenti:",
    }
    severities = ["grave", "lieve", "nessuna", "nessuna", "grave", "nessuna"]
    outcomes = {
        q["qid"]: {"gravita": g, "corretta": "si"}
        for q, g in zip(questions, severities, strict=True)
    }
    manifest = {
        d: {"emittente": "Beta Industriale", "titolo": "Scheda tecnica", "anno": 2023}
        for d in TRAIN
    }
    report, rows = G.replay(questions, outcomes, manifest, G.doc_text)
    assert report["severe_removed"] == {"k": 1, "n": 2} and report["minor_removed"] == {
        "k": 1,
        "n": 1,
    }
    assert report["none_false_positives"] == {"k": 0, "n": 3}
    assert report["recall_severe"] == 0.5 and report["precision_on_defects"] == 1.0
    assert report["severe_after_filter"] == {"k": 1, "n": 4, "share": 0.25}
    assert set(report["by_filter"]) == {"edition_not_in_meta", "introduces_list"}
    assert len(rows) == 6


def test_replay_on_real_pilota1_data():
    rdir = G.OUT_ROOT / "train-p3-luna-pilota1"
    if not (rdir / "qualita" / "risultati.jsonl").is_file() or not G.MANIFEST.is_file():
        pytest.skip("pilota1 not present")
    questions = G.read_jsonl(rdir / "train-p3-luna-pilota1.jsonl")
    key_map = json.loads((rdir / "qualita" / "audit_chiave.json").read_text("utf-8"))["chiave"]
    outcomes = {
        key_map[r["id"]]["qid"]: r for r in G.read_jsonl(rdir / "qualita" / "risultati.jsonl")
    }
    manifest = {r["doc_id"]: r for r in G.read_jsonl(G.MANIFEST)}
    report, _ = G.replay(questions, outcomes, manifest)
    # In-sample estimate of literal filters (no LLM): see report note
    assert report["audited"] == 150 and report["kept"] == len(questions) == 966
    assert report["severe_removed"]["n"] == 27 and report["minor_removed"]["n"] == 7
    assert report["severe_removed"]["k"] >= 17 and report["minor_removed"]["k"] >= 3
    assert report["none_false_positives"]["k"] <= 10 and report["none_false_positives"]["n"] == 116
    assert report["removed_share"] <= 0.2  # yield (kept/window) does not collapse


# --------------------------------------------------------------------------- Terra check


class MockCheck:
    """Mock Terra: judgment derived from passage content (deterministic, no randomness)."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, tasks, outdir, max_parallel):
        res = {}
        for t in tasks:
            self.calls.append(t)
            p = t["prompt"]
            ok = {
                "corretta": "si",
                "autonoma": "si",
                "intestazione_ok": "non_applicabile",
                "gravita": "nessuna",
                "difetti": [],
                "nota": "x",
            }
            n = int(re.search(r"di P(\d+) per", p).group(1))
            if n % 3 == 0:  # B: passage does not answer
                outcome = {
                    **ok,
                    "corretta": "parziale",
                    "gravita": "grave",
                    "difetti": ["risposta_errata"],
                }
            elif n % 3 == 1:  # C: not standalone
                outcome = {**ok, "autonoma": "no", "gravita": "grave", "difetti": ["non_autonoma"]}
            else:
                outcome = ok
            res[t["id"]] = {
                "status": "ok",
                "output": json.dumps(outcome),
                "error": None,
                "usage": {"totalTokens": 1200},
                "duration_s": 0.1,
            }
        return res


def test_terra_check_is_off_by_default_and_filters_by_rule(corpus):
    f = MockExecutor()
    G.main(_args(corpus), executor=f)
    rdir = _run_dir(corpus)
    assert not (rdir / "controllo_terra").exists()  # 'run' does not call Terra
    n = len(_questions(corpus))
    fc = MockCheck()
    argv = _args(corpus, cmd="terra-check")
    assert G.main([*argv, "--dry-run"], executor=fc) == 0 and not fc.calls
    assert not (rdir / "controllo_terra").exists()
    assert G.main(argv, executor=fc) == 0
    assert len(fc.calls) == n
    c = fc.calls[0]
    assert c["model"] == "openai-codex/gpt-6.1-terra" and "Revisioni in cieco" in c["prompt"]
    assert "sy-" not in c["prompt"] and "Luna" not in c["prompt"]
    report = json.loads((rdir / "controllo_terra" / "report.json").read_text("utf-8"))
    assert report["judged"] == n and report["unjudged"] == 0 and report["rule"] == "AB"
    ab, abc = report["dropped_by_rule"]["AB"], report["dropped_by_rule"]["ABC"]
    assert ab["k"] >= 1 and set(ab["by_reason"]) == {"B_correct"}
    assert abc["k"] > ab["k"] and "C_not_standalone" in abc["by_reason"]
    surv = synth._read_jsonl(rdir / "train-p3-luna-t1.controllato.jsonl")
    assert len(surv) == report["survivors"] == n - ab["k"]
    assert all(
        s["teacher_filter"]["rule"] == "AB" and s["teacher_filter"]["correct"] == "yes"
        for s in surv
    )
    assert {s["qid"] for s in surv} <= {q["qid"] for q in _questions(corpus)}
    # Cost per kept question: 1200 tokens/call vs 1000 for generation (MockExecutor)
    cost = report["cost"]
    assert cost["calls"] == n and cost["tokens"] == 1200 * n
    assert cost["tokens_per_judged"] == 1200
    assert cost["generation_tokens_per_kept"] == round(18 * 1000 / n)
    assert cost["relative_overhead_vs_generation"] == round(1200 / (18 * 1000 / n), 2)
    # Registry and budgets isolated from generation
    regs = RR.Registry(RR._registry_path(rdir / "controllo_terra" / "lavoro")).rows()
    assert len(regs) == n and {r["tier"] for r in regs} == {"audit"}
    assert len(RR.Registry(RR._registry_path(rdir / "lavoro")).rows()) == 18
    # Resume: from cache, zero new calls; --rule ABC drops more
    fc2 = MockCheck()
    assert G.main([*argv, "--rule", "ABC"], executor=fc2) == 0 and not fc2.calls
    assert len(synth._read_jsonl(rdir / "train-p3-luna-t1.controllato.jsonl")) == n - abc["k"]
    # --limit judges only a sample (already cached: zero calls)
    fc3 = MockCheck()
    assert G.main([*argv, "--limit", "3", "--seed", "9"], executor=fc3) == 0 and not fc3.calls
    assert len(synth._read_jsonl(rdir / "train-p3-luna-t1.controllato.jsonl")) <= 3


def test_terra_rejection_reasons_rules():
    tab = {"tipo": "tabella", "corretta": "si", "autonoma": "si", "intestazione_ok": "parziale"}
    assert G.terra_rejection_reasons(tab, "AB") == ["A_header"]
    assert G.terra_rejection_reasons({**tab, "intestazione_ok": None}, "AB") == ["A_header"]
    assert G.terra_rejection_reasons({**tab, "intestazione_ok": "si"}, "AB") == []
    text = {
        "tipo": "puntuale",
        "corretta": "parziale",
        "autonoma": "no",
        "intestazione_ok": "non_applicabile",
    }
    assert G.terra_rejection_reasons(text, "AB") == ["B_correct"]
    assert G.terra_rejection_reasons(text, "ABC") == ["B_correct", "C_not_standalone"]
    assert G.terra_rejection_reasons({**text, "corretta": "si", "autonoma": "si"}, "ABC") == []


def test_quality_sample_from_checked_survivors(corpus):
    G.main(_args(corpus), executor=MockExecutor())
    G.main(_args(corpus, cmd="terra-check"), executor=MockCheck())
    argv = _args(
        corpus, "--n", "3", "--seed", "1", "--source", "checked", cmd="quality-sample"
    )
    assert G.main(argv, executor=MockAudit()) == 0
    rdir = _run_dir(corpus)
    assert (rdir / "qualita_controllate" / "report.json").is_file()
    assert not (rdir / "qualita").exists()  # original run audit untouched


# ---------------------------------------------------------------------------------- split dev


def test_train_split_remains_unchanged(corpus):
    """Default and ``--split train`` yield the same path, parameters, and documents as before."""
    p = G.build_parser()
    implicit = p.parse_args(_args(corpus, "--max-windows", "1"))
    explicit = p.parse_args(_args(corpus, "--max-windows", "1", "--split", "train"))
    assert G.split_of(implicit) == G.split_of(explicit) == "train"
    assert G.run_dir(implicit) == corpus / "synth" / "train-p3-luna-t1"
    assert G.run_dir(explicit) == G.run_dir(implicit)
    assert G.run_name(implicit) == "train-p3-luna-t1"
    assert G.locked_params(implicit) == {
        "prompt_version": "p3l2",
        "questions_per_window": 4,
        "window_tokens": 400,
        "model": "openai-codex/gpt-6-luna",
        "thinking": "low",
        "split": "train",
    }
    assert G.document_sets() == G.document_sets("train")
    rows, others = G.document_sets()
    assert [r["doc_id"] for r in rows] == sorted(TRAIN) and others == {DEV, TEST}
    assert [d.doc_id for d in G.load_train()] == sorted(TRAIN)
    assert all(d.split == "train" for d in G.load_train())


def test_dev_sets_only_dev_rows_disjoint_from_train_and_test(corpus):
    rows, others = G.document_sets("dev")
    assert [r["doc_id"] for r in rows] == [DEV]
    # train and test, all rows of those splits (including controllo_facile and excluded): not dev
    assert others == {*TRAIN, EXCLUDED, CONTRACT, TEST} and DEV not in others
    docs = G.load_train("dev")
    assert [d.doc_id for d in docs] == [DEV] and docs[0].split == "dev"


def test_dev_only_principale_role(corpus):
    csv_path = corpus / "splits" / "documents.csv"
    base = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(
        base + f"{'8' * 16},dev,controllo_facile,contratto,en,Altro,g-8,8,x.pdf\n",
        encoding="utf-8",
    )
    rows, _ = G.document_sets("dev")
    assert [r["doc_id"] for r in rows] == [DEV]


def test_dev_does_not_check_against_dev_v1(corpus):
    # DEV_V1 contains dev itself: check must not trigger
    (corpus / "dev.jsonl").write_text(json.dumps({"doc_id": DEV}) + "\n", encoding="utf-8")
    rows, _ = G.document_sets("dev")
    assert [r["doc_id"] for r in rows] == [DEV]


def test_dev_rejects_overlap_with_train_or_test(corpus):
    csv_path = corpus / "splits" / "documents.csv"
    base = csv_path.read_text(encoding="utf-8")
    cases = [
        f"{DEV},train,principale,scheda,it,Beta Industriale,g-x,8,x.pdf\n",  # doc_id also in train
        f"{DEV},test,principale,scheda,it,Beta Industriale,g-x,8,x.pdf\n",  # doc_id also in test
        f"{'9' * 16},train,principale,scheda,it,Beta Industriale,g-d,8,x.pdf\n",  # group also in train
    ]
    for row in cases:
        csv_path.write_text(base + row, encoding="utf-8")
        with pytest.raises(ValueError, match="present in train/test"):
            G.document_sets("dev")


def test_unknown_split_rejected():
    with pytest.raises(ValueError, match="not allowed"):
        G.document_sets("test")


def test_lock_rejects_run_with_other_split(corpus):
    assert G.main(_args(corpus, "--max-windows", "1"), executor=MockExecutor()) == 0
    # Direct check: dev namespace on a train directory is blocked (no writes)
    a_dev = G.build_parser().parse_args(_args(corpus, "--max-windows", "1", "--split", "dev"))
    with pytest.raises(ValueError, match="locked to different parameters"):
        G.check_lock(_run_dir(corpus), a_dev)
    # CLI resume: same run, run.json says dev
    p = _run_dir(corpus) / "run.json"
    run = json.loads(p.read_text("utf-8"))
    assert run["split"] == "train"
    run["split"] = "dev"
    p.write_text(json.dumps(run), encoding="utf-8")
    f = MockExecutor()
    assert G.main(_args(corpus, "--max-windows", "1"), executor=f) == 1 and not f.calls


def test_prior_run_without_split_resumes_as_train(corpus):
    assert G.main(_args(corpus, "--max-windows", "1"), executor=MockExecutor()) == 0
    p = _run_dir(corpus) / "run.json"
    run = json.loads(p.read_text("utf-8"))
    del run["split"]  # like blocco1/blocco2: run.json written before --split existed
    p.write_text(json.dumps(run), encoding="utf-8")
    f = MockExecutor()
    assert G.main(_args(corpus, "--max-windows", "1"), executor=f) == 0 and not f.calls
    assert json.loads(p.read_text("utf-8"))["split"] == "train"


def test_dev_prefix_and_end_to_end_dev_run(corpus):
    p = G.build_parser()
    assert G.run_prefix(p.parse_args(_args(corpus, "--split", "dev"))) == "dev-p3-luna-"
    assert G.run_prefix(p.parse_args(_args(corpus))) == "train-p3-luna-"
    f = MockExecutor()
    assert G.main(_args(corpus, "--split", "dev"), executor=f) == 0
    rdir = corpus / "synth" / "dev-p3-luna-t1"
    assert rdir.is_dir() and not (corpus / "synth" / "train-p3-luna-t1").exists()
    assert len(f.calls) == 6  # single dev doc: 6 single-page windows
    questions = synth._read_jsonl(rdir / "dev-p3-luna-t1.jsonl")
    assert len(questions) == 6
    assert {q["doc_id"] for q in questions} == {DEV} and {q["split"] for q in questions} == {"dev"}
    assert all(q["qid"].startswith("sy-") for q in questions)
    assert json.loads((rdir / "run.json").read_text("utf-8"))["split"] == "dev"
    # Quality sample uses the same dev ID guard
    argv = _args(corpus, "--split", "dev", "--n", "3", cmd="quality-sample")
    assert G.main(argv, executor=MockAudit()) == 0
    assert (rdir / "qualita" / "report.json").is_file()


def test_dry_run_dev_does_not_write_and_reports_split(corpus, capsys):
    f = MockExecutor()
    assert G.main(_args(corpus, "--split", "dev", "--dry-run"), executor=f) == 0
    out = capsys.readouterr().out
    assert not f.calls and not (corpus / "synth").exists()
    assert "dev documents: 1 (disjoint from train/test: verified)" in out
    assert "training documents" not in out


def test_overlap_and_replay_do_not_support_dev(corpus, capsys):
    assert G.main(_args(corpus, "--split", "dev", cmd="overlap")) == 2
    assert G.main(_args(corpus, "--split", "dev", cmd="replay")) == 2
    assert "only supports the train split" in capsys.readouterr().err


def test_dev_disjointness_on_real_data():
    if not G.DOCUMENTS_CSV.is_file() or not G.EXTRACTED_DIR.is_dir():
        pytest.skip("data not present")
    rows, others = G.document_sets("dev")  # raises if dev and train/test overlap
    assert rows and not ({r["doc_id"] for r in rows} & others)
