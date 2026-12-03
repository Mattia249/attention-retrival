"""``cr.train.data``: char->token mapping, context cropping, exclusions, splits, query encoding."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from cr.train import data as D

ROOT = Path(__file__).resolve().parents[1]
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


class FakeTok:
    """One token = spaces + word, or newlines, mimicking a coarse BPE."""

    name_or_path = "fake"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        pieces = list(self._RE.finditer(text))
        out = {"input_ids": [(hash(m.group()) % 997) for m in pieces]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pieces]
        return out


@pytest.fixture(scope="module")
def real_tok():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            "Qwen/Qwen3.5-0.8B", revision=REVISION, local_files_only=True
        )
    except Exception:  # noqa: BLE001 (tokenizer not in HF cache: skip)
        pytest.skip("Qwen3.5-0.8B tokenizer not in HF cache")


def _doc_text(n_paragraphs: int, seed: int = 0) -> tuple[str, list[tuple[int, int, str]]]:
    """Text with page markers and blank lines; also returns paragraphs (start, end, text)."""
    rng = np.random.default_rng(seed)
    parts, paragraphs, pos = [], [], 0
    for i in range(n_paragraphs):
        if i % 5 == 0:
            m = f"[[page {i // 5 + 1}]]\n"
            parts.append(m)
            pos += len(m)
        p = " ".join(f"p{i}w{int(x)}" for x in rng.integers(0, 50, 40))
        paragraphs.append((pos, pos + len(p), p))
        parts.append(p + "\n\n")
        pos += len(p) + 2
    return "".join(parts), paragraphs


def _question(qid, doc_id, par, k=0, win=(0, 0), qtype="puntuale", **extra):
    a, b, p = par
    words = p.split(" ")
    ans = " ".join(words[3:9])
    start = a + p.index(ans)
    return {
        "qid": qid,
        "doc_id": doc_id,
        "type": qtype,
        "question": f"question {qid}?",
        "answer_char_spans": [[start, start + len(ans)]],
        "answer_text": ans,
        "header_text": None,
        "lingua": "it",
        "finestra": list(win),
        **extra,
    }


@pytest.fixture()
def extracted_docs(tmp_path):
    """Two documents: ``long`` (many paragraphs) and ``short``."""
    ext = tmp_path / "extracted"
    docs = {}
    for name, n in (("long", 120), ("short", 6)):
        text, par = _doc_text(n, seed=len(name))
        (ext / name).mkdir(parents=True)
        (ext / name / "text.txt").write_bytes(text.replace("\n", "\r\n").encode())
        docs[name] = (text, par)
    return ext, docs


# ---------------------------------------------------------------------------


def test_read_text_uses_universal_newlines(extracted_docs):
    ext, docs = extracted_docs
    assert D.read_text("long", ext) == docs["long"][0]
    assert "\r" not in D.read_text("long", ext)


def test_excluded_mask_drops_page_markers_and_blank_lines():
    text = "hello world\n[[page 2]]\nsecond line\n\nthird line\n"
    off = np.array([(m.start(), m.end()) for m in FakeTok._RE.finditer(text)], dtype=np.int32)
    m = D.excluded_token_mask(text, off)
    toks = [text[a:b] for a, b in off]
    excluded = {t for t, x in zip(toks, m, strict=True) if x}
    assert "[[page" in excluded and " 2]]" in excluded
    assert "\n\n" in excluded  # blank line merged by tokenizer
    assert "hello" not in excluded and " world" not in excluded and " line" not in excluded
    # A normal single-line newline is not excluded
    assert not m[toks.index("\n")]


def test_span_to_tokens_boundaries():
    off = np.array([(0, 3), (3, 7), (7, 12), (12, 15)], dtype=np.int32)
    assert D.span_to_tokens(off, 0, 15) == (0, 4)
    assert D.span_to_tokens(off, 4, 8) == (1, 3)  # partially covered tokens included
    assert D.span_to_tokens(off, 3, 7) == (1, 2)
    assert D.span_to_tokens(off, 7, 7) is None
    assert D.span_to_tokens(off, 20, 30) is None


def test_matches_ignores_whitespace_but_not_words():
    text = "one two  three\nfour five"
    off = np.array([(0, 3), (3, 7), (7, 14), (14, 19), (19, 24)], dtype=np.int32)
    assert D.matches(text, off, (1, 4), "two three four")
    assert not D.matches(text, off, (1, 3), "two three four")


def test_contexts_cropping_and_spans(extracted_docs):
    ext, docs = extracted_docs
    text, par = docs["long"]
    tok = FakeTok()
    win = (par[50][0], par[53][1])
    questions = [
        _question("q1", "long", par[50], win=win),
        _question("q2", "long", par[52], win=win),
        _question("q3", "long", par[100], win=(par[99][0], par[101][1])),
    ]
    contexts, st = D.build_contexts(
        questions, tok, context_tokens=300, seed=1, epoch=0, extracted=ext
    )
    assert len(contexts) == 2 and st["n_questions"] == 3 and st["n_dropped_total"] == 0
    c = next(c for c in contexts if len(c.questions) == 2)  # q1 and q2 in the same window
    assert len(c.ids) == len(c.excluded) == 300
    doc = D.DocumentCache(tok, extracted=ext).get("long")
    # Crop is contiguous and matches the document's tokens
    assert np.array_equal(c.ids, doc.ids[c.token_start : c.token_start + 300])
    assert np.array_equal(c.excluded, doc.excluded[c.token_start : c.token_start + 300])
    for d in c.questions:  # token span (within crop) covers the answer
        a, b = c.token_start + d.span[0], c.token_start + d.span[1]
        covered = text[doc.offsets[a, 0] : doc.offsets[b - 1, 1]]
        ans = next(x for x in questions if x["qid"] == d.qid)["answer_text"]
        assert ans in covered
    # Entire window fits inside the crop
    fw = D.span_to_tokens(doc.offsets, *win)
    assert c.token_start <= fw[0] and fw[1] <= c.token_start + 300


def test_contexts_deterministic_per_seed_and_epoch(extracted_docs):
    ext, docs = extracted_docs
    _, par = docs["long"]
    tok = FakeTok()
    q = [_question("q1", "long", par[60], win=(par[59][0], par[61][1]))]

    def start(**kw):
        c, _ = D.build_contexts(q, tok, context_tokens=400, extracted=ext, **kw)
        return c[0].token_start

    assert start(seed=3, epoch=0) == start(seed=3, epoch=0)
    varies = {start(seed=3, epoch=e) for e in range(8)} | {
        start(seed=s, epoch=0) for s in range(8)
    }
    assert len(varies) > 3  # offset varies with epoch and seed


def test_document_shorter_than_context_stays_whole(extracted_docs):
    ext, docs = extracted_docs
    _, par = docs["short"]
    tok = FakeTok()
    q = [_question("q1", "short", par[2], win=(par[1][0], par[3][1]))]
    c, _ = D.build_contexts(q, tok, context_tokens=8192, extracted=ext)
    n = len(D.DocumentCache(tok, extracted=ext).get("short").ids)
    assert len(c[0].ids) == n and c[0].token_start == 0


def test_drops_and_counts_mismatched_examples(extracted_docs):
    ext, docs = extracted_docs
    _, par = docs["long"]
    tok = FakeTok()
    win = (par[10][0], par[12][1])
    good = _question("good", "long", par[10], win=win)
    # Answer differs from text[span]
    bad = _question("bad", "long", par[11], win=win)
    bad["answer_text"] = "words not in text"
    # Span outside document (no tokens)
    empty = _question("empty", "long", par[10], win=win)
    empty["answer_char_spans"] = [[10**7, 10**7 + 5]]
    empty["answer_text"] = ""
    # Span outside crop: window does not contain it
    far = _question("far", "long", par[110], win=win)
    contexts, st = D.build_contexts(
        [good, bad, empty, far], tok, context_tokens=200, extracted=ext
    )
    assert [d.qid for c in contexts for d in c.questions] == ["good"]
    assert st["n_questions_in"] == 4 and st["n_questions"] == 1 and st["n_dropped_total"] == 3
    assert st["dropped_span_mismatch"] == 1
    assert st["dropped_empty_span"] == 1
    assert st["dropped_out_of_crop"] == 1


def test_table_header_span(extracted_docs):
    ext, docs = extracted_docs
    _, par = docs["long"]
    tok = FakeTok()
    win = (par[20][0], par[23][1])
    q = _question("t1", "long", par[22], win=win, qtype="tabella")
    h = par[20]
    q["answer_char_spans"].append([h[0], h[0] + 12])
    q["header_text"] = h[2][:12]
    c, _ = D.build_contexts([q], tok, context_tokens=300, extracted=ext)
    d = c[0].questions[0]
    assert d.header_span is not None and d.header_span[1] <= d.span[0]


def test_batches_deterministic_and_complete(extracted_docs):
    ext, docs = extracted_docs
    _, par = docs["long"]
    qs = [
        _question(f"q{i}", "long", par[i], win=(par[i - 1][0], par[i + 1][1]))
        for i in range(2, 100, 7)
    ]
    ds = D.TrainDataset(qs, FakeTok(), context_tokens=200, seed=5, extracted=ext)
    n = len(ds)
    order = [[c.questions[0].qid for c in b.contexts] for b in ds.batches(0, 4)]
    assert [len(b) for b in order[:-1]] == [4] * (len(order) - 1)
    flat = [q for b in order for q in b]
    assert len(flat) == n and len(set(flat)) == n
    assert flat == [q for b in ds.batches(0, 4) for q in [c.questions[0].qid for c in b.contexts]]
    other = [c.questions[0].qid for b in ds.batches(1, 4) for c in b.contexts]
    assert other != flat and sorted(other) == sorted(flat)
    assert sum(1 for _ in ds.batches(0, 4, drop_last=True)) == n // 4
    st = ds.stats(0)
    assert st["n_contexts"] == n and st["mean_context_length"] == 200


def test_disk_cache(tmp_path, extracted_docs):
    ext, _ = extracted_docs
    tok = FakeTok()
    c1 = D.DocumentCache(tok, extracted=ext, cache_dir=tmp_path / "cache")
    a = c1.get("long")
    assert c1.n_tokenizations == 1
    c2 = D.DocumentCache(tok, extracted=ext, cache_dir=tmp_path / "cache")
    b = c2.get("long")
    assert c2.n_tokenizations == 0 and c2.n_disk_reads == 1
    assert np.array_equal(a.ids, b.ids) and np.array_equal(a.offsets, b.offsets)
    assert np.array_equal(a.excluded, b.excluded)
    # Text changed: cache is invalidated
    (ext / "long" / "text.txt").write_text("completely different text\n", "utf-8")
    c3 = D.DocumentCache(tok, extracted=ext, cache_dir=tmp_path / "cache")
    assert len(c3.get("long").ids) == 4 and c3.n_tokenizations == 1


# ---------------------------------------------------------------------------
# Questions and splits
# ---------------------------------------------------------------------------


def write_csv(p: Path, rows: list[tuple[str, str, str, str]]):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "split", "ruolo", "gruppo"])
        w.writerows(rows)


def write_jsonl(p: Path, recs: list[dict]):
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), "utf-8")


def rec(qid, doc, qtype="puntuale", **extra):
    return {"qid": qid, "doc_id": doc, "type": qtype, "answer_char_spans": [[0, 5]], **extra}


def test_load_questions_filters_by_split(tmp_path):
    csvp = tmp_path / "documents.csv"
    write_csv(
        csvp,
        [
            ("a", "train", "principale", "g1"),
            ("b", "dev", "principale", "g2"),
            ("c", "train", "principale", "g3"),
        ],
    )
    j1, j2 = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    write_jsonl(j1, [rec("q1", "a"), rec("q2", "b"), rec("q3", "c", "figura")])
    write_jsonl(
        j2, [rec("q1", "a"), rec("q4", "c"), rec("q5", "x"), rec("q6", "a", answer_char_spans=[])]
    )
    dr: dict = {}
    out = D.load_questions([j1, j2], "train", documents_csv=csvp, dropped=dr)
    assert [q["qid"] for q in out] == ["q1", "q4"]
    assert dr["wrong_split"] == 2 and dr["type"] == 1 and dr["duplicate"] == 1
    assert dr["no_span"] == 1 and dr["kept"] == 2
    assert [q["qid"] for q in D.load_questions(j1, "dev", documents_csv=csvp)] == ["q2"]


def test_verify_disjointness_cases(tmp_path):
    csvp = tmp_path / "documents.csv"
    write_csv(
        csvp,
        [
            ("a", "train", "principale", "g1"),
            ("b", "dev", "principale", "g2"),
            ("c", "test", "principale", "g3"),
            ("d", "train", "principale", "g2"),  # same group as a dev doc: leakage
        ],
    )
    ok = {"train": [rec("1", "a")], "dev": [rec("2", "b")], "test": [rec("3", "c")]}
    sets = D.verify_disjointness(ok, csvp)
    assert sets["train"] == {"a"} and sets["dev"] == {"b"}
    with pytest.raises(ValueError, match="split dev inside 'train'"):
        D.verify_disjointness({"train": [rec("1", "b")]}, csvp)
    with pytest.raises(ValueError, match="missing from documents.csv"):
        D.verify_disjointness({"train": [rec("1", "zzz")]}, csvp)
    with pytest.raises(ValueError, match="shared doc_id"):
        D.verify_disjointness({"train": [rec("1", "a")], "other": [rec("2", "a")]}, csvp)
    with pytest.raises(ValueError, match="split=dev"):
        D.verify_disjointness({"train": [rec("1", "a", split="dev")]}, csvp)
    with pytest.raises(ValueError, match="group g2"):
        D.verify_disjointness({"train": [rec("1", "d")], "dev": [rec("2", "b")]}, csvp)
    # Without group check, group leakage passes
    D.verify_disjointness(
        {"train": [rec("1", "d")], "dev": [rec("2", "b")]}, csvp, check_groups=False
    )


@pytest.mark.skipif(
    not (ROOT / "data" / "splits" / "documents.csv").is_file()
    or not D.default_train_paths()[0].is_file(),
    reason="real data not present",
)
def test_disjointness_on_real_data():
    csvp = ROOT / "data" / "splits" / "documents.csv"
    train = D.load_questions(D.default_train_paths(), "train", documents_csv=csvp)
    dev = D.read_jsonl(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    assert len(train) > 10_000 and len(dev) == 1115
    sets = D.verify_disjointness({"train": train, "dev": dev}, csvp)
    assert not sets["train"] & sets["dev"]
    di = D.document_splits(csvp)
    test_docs = {d for d, s in di.items() if s == "test"}
    assert not sets["train"] & test_docs and not sets["dev"] & test_docs


# ---------------------------------------------------------------------------
# Question encoding
# ---------------------------------------------------------------------------


def test_encode_question_fake():
    ids, start = D.encode_question(FakeTok(), "what is expected?")
    assert len(ids) == 4 and start == 1 and ids.dtype == np.int32  # "Query:" is one token
    ids, start = D.encode_question(FakeTok(), "one two three four", max_tokens=3)
    assert len(ids) == 3 and start == 1
    tr = D.count_truncated(FakeTok(), [{"question": "a b"}, {"question": "a " * 80}], max_tokens=64)
    assert tr["n"] == 2 and tr["truncated"] == 1


def test_encode_question_real(real_tok):
    ids, start = D.encode_question(real_tok, "How does the refund work?")
    pieces = [real_tok.decode([i]) for i in ids]
    assert "".join(pieces) == "Query: How does the refund work?"
    assert "".join(pieces[:start]) == "Query:" and pieces[start] == " How"
    long_q = "word " * 200
    ids, start = D.encode_question(real_tok, long_q, max_tokens=64)
    assert len(ids) == 64 and start == 2


def test_char_token_mapping_real(real_tok):
    text = "The 2023 report was approved.\n\n[[page 2]]\nNet profit: 1,234.5 million."
    ids, off = D.tokenize_document(real_tok, text)
    assert len(ids) == len(off) and off[0, 0] == 0
    a = text.index("Net profit")
    b = a + len("Net profit: 1,234.5")
    i, j = D.span_to_tokens(off, a, b)
    covered = text[off[i, 0] : off[j - 1, 1]]
    assert "Net profit: 1,234.5" in covered
    assert off[i, 0] <= a < off[i, 1] and off[j - 1, 0] < b <= off[j - 1, 1]
    m = D.excluded_token_mask(text, off)
    excluded = "".join(text[x:y] for (x, y), e in zip(off, m, strict=True) if e)
    assert "page" in excluded and "2]]" in excluded
    assert "Net" not in excluded and "report" not in excluded


@pytest.mark.skipif(not (ROOT / "data" / "extracted").is_dir(), reason="real data not present")
def test_real_examples_match_answer_text(real_tok):
    """On 60 real dev questions: all token spans cover answer_text."""
    p = ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"
    if not p.is_file():
        pytest.skip("dev not present")
    qs = D.read_jsonl(p)
    chosen = [q for q in qs if q["doc_id"] in {"77353be2be9cdebc", "1434723f5ac49636"}][:60]
    if not chosen:
        pytest.skip("small docs not present")
    _, st = D.build_contexts(chosen, real_tok, context_tokens=4096)
    assert st["n_dropped_total"] == 0 and st["n_questions"] == len(chosen)


def test_batches_avoid_two_crops_from_same_document(extracted_docs):
    ext, docs = extracted_docs
    _, par = docs["long"]
    _, par_s = docs["short"]
    qs = [
        _question(f"l{i}", "long", par[i], win=(par[i - 1][0], par[i + 1][1]))
        for i in range(2, 100, 14)
    ]
    qs += [_question("s1", "short", par_s[2], win=(par_s[1][0], par_s[3][1]))]
    ds = D.TrainDataset(qs, FakeTok(), context_tokens=150, seed=2, extracted=ext)
    for epoch in range(3):
        batches = list(ds.batches(epoch, 2))
        seen = [c.questions[0].qid for b in batches for c in b.contexts]
        assert sorted(seen) == sorted(q["qid"] for q in qs)
        assert len({c.doc_id for c in batches[0].contexts}) == len(batches[0].contexts)
