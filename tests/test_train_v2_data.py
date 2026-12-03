"""``cr.train.data``, v2 dataset: explicit header, multihop, question_alt, same-base batching,
in-base duplicate filtering, v2 reader, and disjointness in ``make_dataset(questions=...)``.

Small synthetic data; deterministic fake tokenizer across processes (crc32, not hash())."""

from __future__ import annotations

import json
import random
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cr.train import data as D

ROOT = Path(__file__).resolve().parents[1]


class FakeTok:
    """One token = spaces + word, or newlines: like a coarse BPE."""

    name_or_path = "fake-v2"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        pieces = list(self._RE.finditer(text))
        out = {"input_ids": [zlib.crc32(m.group().encode()) % 997 for m in pieces]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pieces]
        return out


def _document(n_par: int, seed: int) -> tuple[str, list[tuple[int, int, str]]]:
    """Text with page markers and blank lines; paragraphs as (start, end, text)."""
    rng = np.random.default_rng(seed)
    parts, par, pos = [], [], 0
    for i in range(n_par):
        if i % 5 == 0:
            m = f"[[page {i // 5 + 1}]]\n"
            parts.append(m)
            pos += len(m)
        p = " ".join(f"p{i}w{int(x)}" for x in rng.integers(0, 50, 30))
        par.append((pos, pos + len(p), p))
        parts.append(p + "\n\n")
        pos += len(p) + 2
    return "".join(parts), par


def _answer(par_k) -> tuple[int, int, str]:
    """Span and text of the answer: words 3..8 of the paragraph."""
    a, _, p = par_k
    ans = " ".join(p.split(" ")[3:9])
    start = a + p.index(ans)
    return start, start + len(ans), ans


def _question(qid, doc, par, k, *, win=None, qtype="puntuale", **extra) -> dict:
    start, end, ans = _answer(par[k])
    a, b, _ = par[k]
    return {
        "qid": qid,
        "doc_id": doc,
        "type": qtype,
        "question": f"question {qid}?",
        "answer_char_spans": [[start, end]],
        "answer_text": ans,
        "lingua": "it",
        "finestra": list(win or (a, b)),
        **extra,
    }


def _write_jsonl(p: Path, recs: list[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), "utf-8")


@pytest.fixture()
def ext(tmp_path):
    """``extracted/doc0``..``doc12`` (30 paragraphs each): (root, {doc: (text, par)})."""
    root = tmp_path / "extracted"
    docs = {}
    for i in range(13):
        text, par = _document(30, seed=i)
        (root / f"doc{i}").mkdir(parents=True)
        (root / f"doc{i}" / "text.txt").write_bytes(text.replace("\n", "\r\n").encode())
        docs[f"doc{i}"] = (text, par)
    return root, docs


# ---------------------------------------------------------------------------
# 1. Table header
# ---------------------------------------------------------------------------


def test_explicit_header_and_legacy_record_rules(ext):
    root, docs = ext
    _, par = docs["doc0"]
    tok = FakeTok()
    doc = D.DocumentCache(tok, extracted=root).get("doc0")
    win = (par[20][0], par[23][1])
    hdr = (par[20][0], par[20][0] + 12)  # header: 12 chars at start of paragraph 20
    ans = _answer(par[22])[:2]
    tab_legacy = _question("tab-legacy", "doc0", par, 22, win=win, qtype="tabella")
    tab_legacy["answer_char_spans"] = [list(ans), list(hdr)]  # pre-v2 record: [1] = header
    tab_v2 = _question(
        "tab-v2",
        "doc0",
        par,
        22,
        win=win,
        qtype="tabella",
        header_char_spans=[list(hdr)],
    )
    tab_v2["answer_char_spans"] = [list(ans), list(hdr)]
    punt_hdr = _question("punt-hdr", "doc0", par, 22, win=win, header_char_spans=[list(hdr)])
    two_span_punt = _question("two-span", "doc0", par, 22, win=win)
    two_span_punt["answer_char_spans"] = [list(ans), list(hdr)]  # puntuale: [1] is NOT header

    contexts, _ = D.build_contexts(
        [tab_legacy, tab_v2, punt_hdr, two_span_punt],
        tok,
        context_tokens=600,
        seed=0,
        extracted=root,
    )
    assert len(contexts) == 1
    c = contexts[0]
    expected_tok = D.span_to_tokens(doc.offsets, *hdr)
    expected = (expected_tok[0] - c.token_start, expected_tok[1] - c.token_start)
    by_qid = {d.qid: d for d in c.questions}
    assert by_qid["tab-legacy"].header_span == expected
    assert by_qid["tab-v2"].header_span == expected
    assert by_qid["punt-hdr"].header_span == expected
    assert by_qid["two-span"].header_span is None
    assert by_qid["tab-v2"].qtype == "tabella"


# ---------------------------------------------------------------------------
# 2. multihop2
# ---------------------------------------------------------------------------


def test_multihop_dropped_by_default_and_first_hop_with_include(ext):
    root, docs = ext
    _, par = docs["doc1"]
    tok = FakeTok()
    win = (par[3][0], par[4][1])
    mh = _question("mh", "doc1", par, 3, win=win, qtype="multihop2")
    b_start, b_end, _ = _answer(par[25])  # distant second hop: outside window
    mh["hop_spans"] = [list(mh["answer_char_spans"][0]), [b_start, b_end]]
    mh["answer_char_spans"] = [list(mh["answer_char_spans"][0]), [b_start, b_end]]
    mh["header_char_spans"] = []
    ok = _question("ok", "doc1", par, 3, win=win)

    contexts, st = D.build_contexts([mh, ok], tok, context_tokens=300, seed=0, extracted=root)
    assert st["dropped_multihop"] == 1 and st["n_dropped_total"] == 1
    assert [d.qid for c in contexts for d in c.questions] == ["ok"]

    contexts, st = D.build_contexts(
        [mh, ok], tok, context_tokens=300, seed=0, extracted=root, include_multihop=True
    )
    assert st["dropped_multihop"] == 0 and st["n_dropped_total"] == 0
    c = next(c for c in contexts if any(d.qid == "mh" for d in c.questions))
    d = next(x for x in c.questions if x.qid == "mh")
    doc = D.DocumentCache(tok, extracted=root).get("doc1")
    i, j = d.span[0] + c.token_start, d.span[1] + c.token_start
    covered = docs["doc1"][0][doc.offsets[i, 0] : doc.offsets[j - 1, 1]]
    assert mh["answer_text"] in covered  # first hop is the answer
    assert d.header_span is None  # second hop is not a header


# ---------------------------------------------------------------------------
# 3. question_alt as query
# ---------------------------------------------------------------------------


def test_question_alt_deterministic_fraction(ext):
    root, docs = ext
    _, par = docs["doc2"]
    tok = FakeTok()
    qs = [
        _question(f"q{k}", "doc2", par, k, question_alt=f"alt {k}?", lingua_alt="en")
        for k in range(30)
    ]
    qs.append(_question("no-alt", "doc2", par, 0))

    def texts(epoch=1, **kw):
        cs, st = D.build_contexts(
            qs, tok, context_tokens=300, seed=4, epoch=epoch, extracted=root, **kw
        )
        return {d.qid: (d.text, d.lang) for c in cs for d in c.questions}, st

    base, st0 = texts()
    zero, st_zero = texts(alt_fraction=0.0)
    assert base == zero and st0 == st_zero  # fraction 0 = default behavior
    assert st0["n_query_alt"] == 0
    assert all(base[f"q{k}"] == (f"question q{k}?", "it") for k in range(30))

    all_alt, st1 = texts(alt_fraction=1.0)
    assert all(all_alt[f"q{k}"] == (f"alt {k}?", "en") for k in range(30))
    assert all_alt["no-alt"] == ("question no-alt?", "it")  # no question_alt: unchanged
    assert st1["n_query_alt"] == 30

    half, _ = texts(alt_fraction=0.5)
    assert half == texts(alt_fraction=0.5)[0]  # deterministic
    chosen = {q for q, (t, _) in half.items() if t.startswith("alt")}
    assert 5 <= len(chosen) <= 25  # roughly half, within 30-question variance
    other_epoch, _ = texts(epoch=2, alt_fraction=0.5)
    assert chosen != {q for q, (t, _) in other_epoch.items() if t.startswith("alt")}

    # Does not touch global RNG
    np.random.seed(0)
    random.seed(0)
    x = texts(alt_fraction=0.5)[0]
    np.random.seed(1)
    random.seed(99)
    assert x == texts(alt_fraction=0.5)[0]

    with pytest.raises(ValueError, match="alt_fraction"):
        texts(alt_fraction=1.5)


# ---------------------------------------------------------------------------
# 4. Same-base batching
# ---------------------------------------------------------------------------

BASES = [
    ["doc0", "doc1", "doc2", "doc3"],
    ["doc4", "doc5", "doc6", "doc7"],
    ["doc8", "doc9", "doc10", "doc11", "doc0"],  # doc0 is also here: first base wins
]


def _questions_per_doc(docs, names) -> list[dict]:
    """Three questions per document, each in its own window (= one context each)."""
    qs = []
    for name in names:
        _, par = docs[name]
        for k in (3, 13, 23):
            qs.append(_question(f"{name}-{k}", name, par, k))
    return qs


def test_same_base_batching(ext):
    root, docs = ext
    tok = FakeTok()
    qs = _questions_per_doc(docs, [f"doc{i}" for i in range(13)])  # doc12: not in any base
    ds = D.TrainDataset(qs, tok, context_tokens=300, seed=2, extracted=root, bases=BASES)
    assert ds.bases == BASES
    batches = list(ds.batches(0, 4))
    assert sorted(c.questions[0].qid for b in batches for c in b.contexts) == sorted(
        q["qid"] for q in qs
    )  # every context appears once
    # Same doc never twice in a batch while alternatives exist: only last 3 batches may repeat
    assert all(len({c.doc_id for c in b.contexts}) == len(b.contexts) for b in batches[:-3])
    assert ds.batch_stats(0, 4)["batches_with_duplicate_doc"] <= 3

    def order(d, e):
        return [[c.questions[0].qid for c in b.contexts] for b in d.batches(e, 4)]

    assert order(ds, 0) == order(ds, 0) and order(ds, 0) != order(ds, 1)

    full = [len(b.contexts) for b in ds.batches(0, 4, drop_last=True)]
    assert all(n == 4 for n in full) and sum(full) == (len(qs) // 4) * 4


def test_same_base_share_beats_random(ext):
    root, docs = ext
    tok = FakeTok()
    # doc0 is in two bases: first (B1) wins. If counted in B3, B1 would have 9 contexts
    # (not a multiple of 4) and share would drop below 1.
    qs = _questions_per_doc(docs, [f"doc{i}" for i in range(12)])
    with_bases = D.TrainDataset(qs, tok, context_tokens=300, seed=2, extracted=root, bases=BASES)
    q_base = with_bases.batch_stats(0, 4)["same_base_share"]
    assert q_base == pytest.approx(1.0)
    # Baseline: random batches on the same dataset
    random_shares = []
    for s in range(5):
        d = D.TrainDataset(qs, tok, context_tokens=300, seed=s, extracted=root)
        random_shares.append(d.batch_stats(0, 4, bases=BASES)["same_base_share"])
    q_rand = float(np.mean(random_shares))
    assert q_rand < 0.6 and q_base > q_rand + 0.3
    # Without bases, share is None
    plain = D.TrainDataset(qs, tok, context_tokens=300, seed=2, extracted=root)
    assert plain.batch_stats(0, 4)["same_base_share"] is None
    # With an orphan doc (3 orphan contexts: batch starting from it scores 0)
    qs13 = _questions_per_doc(docs, [f"doc{i}" for i in range(13)])
    with_orphan = D.TrainDataset(qs13, tok, context_tokens=300, seed=2, extracted=root, bases=BASES)
    assert with_orphan.batch_stats(0, 4)["same_base_share"] > 0.6


# ---------------------------------------------------------------------------
# 5. In-base answer duplicates
# ---------------------------------------------------------------------------


def _text_question(qid, doc, answer) -> dict:
    return {"qid": qid, "doc_id": doc, "answer_text": answer, "question": "q", "type": "puntuale"}


def test_filter_in_base_duplicates(tmp_path):
    ext_dir = tmp_path / "extracted"
    texts = {
        "a": (
            "Introduction. The maximum  limit is 500 euros\nper year for each client, by rule."
        ),
        "b": "Other text. THE MAXIMUM LIMIT IS 500 EUROS PER YEAR FOR EACH CLIENT, by rule.",
        "c": "Third document: the maximum limit is 500 euros per year for each client.",
        "d": "Short unrelated text.",
        "x": "Another document with no bases.",
    }
    for name, t in texts.items():
        (ext_dir / name).mkdir(parents=True)
        (ext_dir / name / "text.txt").write_text(t, "utf-8")
    lim = "The maximum  limit is 500 euros\nper year for each client"
    phrase = "the maximum limit is 500 euros per year for each client"
    qs = [
        _text_question("qa", "a", lim),  # in b, same base: dropped
        _text_question("qb", "b", "THE MAXIMUM LIMIT IS 500 EUROS PER YEAR FOR EACH CLIENT"),
        _text_question("qc", "c", phrase),  # in c itself, but d (its base) does not contain it
        _text_question("qshort", "a", "500 euros"),  # below min_chars: kept
        _text_question("qonly", "a", "this sentence appears only in document a and nowhere else"),
        _text_question("qx", "x", phrase),  # doc not in any base
    ]
    bases = [["a", "b"], ["c", "d"]]
    kept, st = D.filter_in_base_duplicates(qs, bases, extracted=ext_dir)
    assert [q["qid"] for q in kept] == ["qc", "qshort", "qonly", "qx"]
    assert st["dropped"] == 2 and st["n_questions_out"] == 4 and st["n_questions_in"] == 6
    assert st["no_neighbors"] == 1 and st["candidates"] == 5
    assert {e["qid"]: e["found_in"] for e in st["examples"]} == {"qa": "b", "qb": "a"}
    assert st["missing_doc_text"] == 0


def test_filter_duplicates_matches_direct_comparison(tmp_path):
    """8-gram prefilter produces the exact same result as direct substring search."""
    rng = np.random.default_rng(7)
    names = [f"d{i}" for i in range(8)]
    words = [f"word{k}" for k in range(9)]
    ext_dir = tmp_path / "extracted"
    toks = {}
    for name in names:
        toks[name] = [words[k] for k in rng.integers(0, len(words), 300)]
        text = " ".join(toks[name])
        (ext_dir / name).mkdir(parents=True)
        # Some docs uppercase: comparison is case-insensitive
        (ext_dir / name / "text.txt").write_text(
            text.upper() if name in ("d1", "d4") else text, "utf-8"
        )
    qs = []
    for name in names:
        for j in range(6):
            src = names[int(rng.integers(0, len(names)))]  # answer copied from src
            a = int(rng.integers(0, 280))
            ans = " ".join(toks[src][a : a + int(rng.integers(10, 14))])
            qs.append(_text_question(f"{name}-{j}", name, ans))
    qs.append(_text_question("invented", "d0", "this answer does not appear in any text"))
    bases = [["d0", "d1", "d2", "d3"], ["d3", "d4", "d5"], ["d6", "d7", "d0"]]

    # Reference: direct comparison, doc by doc
    neighbors: dict[str, set[str]] = {}
    for base in bases:
        for d in base:
            neighbors.setdefault(d, set()).update(x for x in base if x != d)
    norm_texts = {n: D.normalize_spaces(D.read_text(n, ext_dir)).lower() for n in names}
    expected = []
    for q in qs:
        r = D.normalize_spaces(q["answer_text"])
        dup = len(r) >= 40 and any(
            r.lower() in norm_texts[e] for e in neighbors.get(q["doc_id"], ())
        )
        if not dup:
            expected.append(q["qid"])

    kept, st = D.filter_in_base_duplicates(qs, bases, extracted=ext_dir)
    assert [q["qid"] for q in kept] == expected
    assert 0 < st["dropped"] < len(qs)


# ---------------------------------------------------------------------------
# 6. Reading v2 dataset
# ---------------------------------------------------------------------------


def test_read_v2_questions_validity_filter_and_p3_sample(tmp_path):
    v2, valid_p, p3 = tmp_path / "v2.jsonl", tmp_path / "valid.jsonl", tmp_path / "p3.jsonl"

    def rec(qid, qtype="puntuale", spans=((0, 5),)):
        return {
            "qid": qid,
            "doc_id": "d",
            "split": "train",
            "type": qtype,
            "answer_char_spans": [list(s) for s in spans],
            "answer_text": "xxxxx",
            "question": "q",
        }

    good = [rec(f"v2-{i}", "puntuale" if i % 2 else "tabella") for i in range(40)]
    mh = rec("v2-mh", "multihop2", spans=((0, 5), (9, 12)))
    extra = [
        rec("v2-amb"),
        rec("v2-nr"),
        rec("v2-nojudg"),
        rec("v2-null"),
        rec("v2-0"),  # duplicate of first v2-0
        rec("v2-span", spans=()),
        rec("v2-fig", qtype="figura"),
    ]
    judg = [
        {"qid": f"v2-{i}", "qualita": {"risponde": "si", "ambigua": "no", "naturale": 4}}
        for i in range(40)
    ]
    judg += [
        {"qid": "v2-mh", "qualita": {"risponde": "si", "ambigua": "no", "naturale": 4}},
        {"qid": "v2-amb", "qualita": {"risponde": "si", "ambigua": "si", "naturale": 4}},
        {"qid": "v2-nr", "qualita": {"risponde": "no", "ambigua": "no", "naturale": 4}},
        {"qid": "v2-null", "qualita": None},
    ]
    _write_jsonl(v2, good + [mh] + extra)
    _write_jsonl(valid_p, judg)
    pool = [rec(f"p3-{i}", "puntuale" if i % 3 else "tabella") for i in range(30)]
    pool += [
        rec("p3-fig", qtype="figura"),
        rec("p3-nospan", spans=()),
        rec("v2-0"),  # qid already in v2: not repeated
    ]
    _write_jsonl(p3, pool)

    qs, st = D.read_v2_questions([v2], valid_p, [p3], p3_share=0.15, seed=1)
    assert st["n_v2_in"] == 40 + 1 + 7
    assert st["n_v2_kept"] == 41
    assert st["dropped_invalid"] == 2 and st["dropped_no_judgment"] == 2
    assert st["duplicate"] == 1 and st["no_span"] == 1 and st["type"] == 1
    assert st["n_p3_available"] == 30
    expected = round(41 * 0.15 / 0.85)
    assert st["n_p3_requested"] == expected and st["n_p3"] == expected
    qids = [q["qid"] for q in qs]
    assert qids[:41] == [f"v2-{i}" for i in range(40)] + ["v2-mh"]
    assert all(q.startswith("p3-") for q in qids[41:]) and len(qids) == 41 + expected
    assert "v2-null" not in qids and "v2-amb" not in qids and "p3-fig" not in qids

    assert [q["qid"] for q in D.read_v2_questions([v2], valid_p, [p3], seed=1)[0]] == qids
    assert [q["qid"] for q in D.read_v2_questions([v2], valid_p, [p3], seed=2)[0][41:]] != qids[41:]

    only_v2, st0 = D.read_v2_questions([v2], valid_p, [p3], p3_share=0.0)
    assert st0["n_p3"] == 0 and len(only_v2) == 41
    _, st6 = D.read_v2_questions([v2], None, [p3], p3_share=0.6)
    assert st6["n_p3"] == 30 and st6["dropped_no_judgment"] == 0  # without valid_p: no filter
    with pytest.raises(ValueError, match="p3_share"):
        D.read_v2_questions([v2], valid_p, [p3], p3_share=1.0)


# ---------------------------------------------------------------------------
# 7. basi.json and make_dataset(questions=...)
# ---------------------------------------------------------------------------


def test_load_bases_regimes(tmp_path):
    p = tmp_path / "basi.json"
    p.write_text(
        json.dumps(
            {
                "per_split": {
                    "train": [
                        {"id": "t0", "regime": "tipica", "doc_ids": ["a", "b"]},
                        {"id": "d0", "regime": "difficile", "doc_ids": ["c"]},
                        {"id": "g", "regime": "grande", "doc_ids": ["a", "b", "c"]},
                    ],
                    "dev": [],
                }
            }
        ),
        "utf-8",
    )
    assert D.load_bases(p) == [["a", "b"], ["c"]]  # all except grande, file order
    assert D.load_bases(p, regimes=("difficile",)) == [["c"]]
    assert D.load_bases(p, regimes="grande") == [["a", "b", "c"]]
    assert D.load_bases(p, "dev") == []
    with pytest.raises(ValueError, match="test"):
        D.load_bases(p, "test")


@pytest.mark.skipif(not (ROOT / "data/synth-v2/basi.json").is_file(), reason="v2 bases not present")
def test_load_bases_real_data():
    bases = D.load_bases(ROOT / "data/synth-v2/basi.json")
    assert len(bases) == 300 + 150 and all(b for b in bases)


def test_make_dataset_questions_enforces_disjointness(tmp_path):
    csvp = tmp_path / "documents.csv"
    csvp.write_text(
        "doc_id,split,ruolo,gruppo\na,train,principale,g1\nb,dev,principale,g2\n", "utf-8"
    )
    ext_dir = tmp_path / "extracted"
    text, par = _document(20, seed=1)
    (ext_dir / "a").mkdir(parents=True)
    (ext_dir / "a" / "text.txt").write_text(text, "utf-8")
    cfg = SimpleNamespace(
        train=SimpleNamespace(seed=3, teacher=SimpleNamespace(length_tokens={"short": 300})),
        search=SimpleNamespace(
            query=SimpleNamespace(template=D.QUERY_TEMPLATE, max_vectors=D.MAX_QUERY_TOKENS)
        ),
    )
    kw = dict(
        tokenizer=FakeTok(),
        extracted=ext_dir,
        cache_dir=tmp_path / "cache",
        documents_csv=csvp,
        include_multihop=True,
        alt_fraction=0.25,
        bases=[["a"]],
    )
    ds = D.make_dataset(cfg, questions=[_question("ok", "a", par, 3)], **kw)
    assert len(ds.questions) == 1 and ds.include_multihop and ds.alt_fraction == 0.25
    assert ds.bases == [["a"]] and ds.seed == 3
    with pytest.raises(ValueError, match="disjointness"):  # doc 'b' is in dev
        D.make_dataset(cfg, questions=[_question("leak", "b", par, 3)], **kw)
    with pytest.raises(ValueError, match="mutually exclusive"):
        D.make_dataset(cfg, questions=[], paths=[tmp_path / "x.jsonl"], **kw)
