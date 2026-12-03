"""``cr.train.loop``: context hidden-state cache (HiddenContexts), plateau, best.pt, parser.

Fake data like in test_train_loop.py: backbone is an embedding table (each token independent
of context), so slicing the full-document hidden states matches the crop forward EXACTLY.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cr.indexer.head import IndexerHead  # noqa: E402
from cr.train import data as D  # noqa: E402
from cr.train import hidden as H  # noqa: E402
from cr.train import loop as LP  # noqa: E402

HIDDEN = 1024
ROOT = Path(__file__).resolve().parents[1]


class CrcTok:
    """One token = spaces + word (or newline); id = crc32 % 997 (deterministic across processes)."""

    name_or_path = "crc"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        pieces = list(self._RE.finditer(text))
        out = {"input_ids": [zlib.crc32(m.group().encode()) % 997 for m in pieces]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pieces]
        return out


class FakeBackbone:
    """``encode(ids) -> [1, T, 1024]`` bf16: fixed random embedding, no context mixing."""

    def __init__(self):
        g = torch.Generator().manual_seed(123)
        self.emb = torch.nn.Embedding(997, HIDDEN)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(997, HIDDEN, generator=g))
        self.emb.weight.requires_grad_(False)
        self.n_encode = 0

    def encode(self, ids):
        self.n_encode += 1
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        with torch.no_grad():
            return self.emb(ids).to(torch.bfloat16)


def _paragraph(i: int, n: int = 40) -> str:
    return " ".join(f"p{i}w{(i * 7 + k * 13) % 97}k{k}" for k in range(n))


@pytest.fixture()
def world(tmp_path):
    """3 docs of 20 paragraphs; one question every two (question text equals answer text)."""
    ext = tmp_path / "extracted"
    questions = []
    for dn in range(3):
        parts, pos, pars = [], 0, []
        for i in range(20):
            p = _paragraph(dn * 100 + i)
            pars.append((pos, pos + len(p), p))
            parts.append(p + "\n")
            pos += len(p) + 1
        (ext / f"d{dn}").mkdir(parents=True)
        (ext / f"d{dn}" / "text.txt").write_text("".join(parts), "utf-8")
        for i in range(0, 20, 2):
            a, b, p = pars[i]
            words = p.split(" ")
            ans = " ".join(words[3:9])
            start = a + p.index(ans)
            questions.append(
                {
                    "qid": f"d{dn}-{i}",
                    "doc_id": f"d{dn}",
                    "type": "puntuale",
                    "question": ans,
                    "answer_char_spans": [[start, start + len(ans)]],
                    "answer_text": ans,
                    "lingua": "it" if i % 4 == 0 else "en",
                    "finestra": [a, b],
                }
            )
    return ext, questions


def _dataset(world):
    ext, questions = world
    return D.TrainDataset(questions, CrcTok(), context_tokens=250, seed=1, extracted=ext)


def _head():
    torch.manual_seed(0)
    return IndexerHead(hidden=HIDDEN, n_heads=2, dim=16)


def _cfg():
    return SimpleNamespace(
        train=SimpleNamespace(epochs=2, lr=1e-3, weight_decay=0.0, seed=0, lambda_kl=1.0),
        search=SimpleNamespace(stage1=SimpleNamespace(smoothing_width=5)),
    )


def _opts(**kw):
    base = dict(
        epochs=2,
        batch_contexts=3,
        lr=1e-3,
        weight_decay=0.0,
        tau=1.0,
        smoothing=5,
        checkpoint_every=0,
        n_hard_same=2,
        warmup_frac=0.1,
    )
    base.update(kw)
    return LP.TrainOptions(**base)


def _log(run_dir):
    rows = [json.loads(r) for r in (run_dir / "train_log.jsonl").read_text("utf-8").splitlines()]
    return [r for r in rows if r.get("event_type") == "train"]


def _run(world, tmp_path, name, **kw):
    bb = FakeBackbone()
    head = kw.pop("head", None) or _head()
    return (
        LP.train(
            _cfg(),
            _dataset(world),
            head,
            backbone=bb,
            name=name,
            runs_dir=tmp_path / "runs",
            day="2026-01-01",
            printer=None,
            **kw,
        ),
        head,
        bb,
    )


def build_cache(ds, folder: Path) -> None:
    """Like ``scripts/hidden_dev.py``: FULL-document hidden states, one file per document."""
    folder.mkdir(parents=True, exist_ok=True)
    bb = FakeBackbone()
    manifest: dict = {"documents": {}}
    for d in sorted({c.doc_id for c in ds.contexts(0)}):
        doc = ds.cache.get(d)
        with torch.no_grad():
            h = bb.encode(torch.from_numpy(doc.ids.astype(np.int64)).unsqueeze(0))[0]
        H.write_npy_atomic(folder / f"{d}.npy", H.from_torch_bf16(h))
        H.write_npy_atomic(folder / f"{d}.offsets.npy", doc.offsets)
        manifest["documents"][d] = {
            "n_tokens": len(doc.ids),
            "sha256_text": D.sha256_text(ds.cache.text(d)),
        }
    H.write_manifest(folder, manifest)


def _fake_eval(values: list[float]):
    """Replacement for ``_evaluate``: returns scripted recall values, one per eval."""
    it = iter(values)

    def fake(head, ev, step, run_dir, ev_state, device):
        v = next(it)
        return {
            "recall": {"head": v},
            "coverage": {},
            "by_type_head": {},
            "comparisons": {},
            "recall_2K": {"total": v, "A": v, "B": v, "mean": v},
            "by_block": {},
            "by_language": {},
            "seconds": 0.0,
        }

    return fake


def _fake_ev():
    return SimpleNamespace(
        available=lambda: (True, ""),
        dev_questions=[],
        hidden_dir="unused",
        question_hidden={},
        tokenizer=None,
        extracted=None,
    )


# ---------------------------------------------------------------------------------------------
# Context hidden-state cache
# ---------------------------------------------------------------------------------------------


def test_cache_slice_matches_crop_forward(world, tmp_path):
    ds = _dataset(world)
    folder = tmp_path / "hid"
    build_cache(ds, folder)
    hc = LP.HiddenContexts(folder, ds, "cpu")
    hc.verify(c.doc_id for c in ds.contexts(0))
    bb = FakeBackbone()
    ctxs = ds.contexts(0)
    assert any(c.token_start > 0 for c in ctxs)  # non-zero offset case is covered
    for ctx in ctxs:
        h = hc(ctx)
        assert h.dtype == torch.bfloat16 and h.shape == (len(ctx), HIDDEN)
        expected = bb.encode(torch.from_numpy(ctx.ids.astype(np.int64)).unsqueeze(0))[0]
        assert torch.equal(h, expected), ctx.doc_id
    assert len(hc._mm) <= hc.max_documents  # LRU: at most 2 open documents


def test_loss_and_grads_identical_with_and_without_cache_and_backbone_runs_only_on_queries(world, tmp_path):
    ds = _dataset(world)
    folder = tmp_path / "hid"
    build_cache(ds, folder)
    batch = next(iter(ds.batches(0, 3)))
    results = []
    for use_cache in (False, True):
        head = _head()
        op = _opts().resolve(_cfg())
        bb = FakeBackbone()
        hc = LP.HiddenContexts(folder, ds, "cpu") if use_cache else None
        loss, _ = LP.compute_loss(
            head,
            bb,
            batch,
            LP.HiddenQuestions(bb, ds, "cpu"),
            op,
            "cpu",
            hidden_contexts=hc,
        )
        loss.backward()
        grad = [p.grad.clone() for p in head.parameters()]
        results.append((float(loss.detach()), grad, bb.n_encode))
        n_q = len({d.qid for c in batch.contexts for d in c.questions})
        if use_cache:
            assert bb.n_encode == n_q  # backbone encodes questions only
        else:
            assert bb.n_encode == n_q + len(batch.contexts)
    (l0, g0, _), (l1, g1, _) = results
    assert l0 == pytest.approx(l1, rel=1e-6, abs=1e-9)
    for a, b in zip(g0, g1, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)


def test_cached_training_matches_backbone_training(world, tmp_path):
    ds = _dataset(world)
    folder = tmp_path / "hid"
    build_cache(ds, folder)
    without, _, bb0 = _run(world, tmp_path, "without", options=_opts(epochs=2))
    with_c, _, bb1 = _run(
        world, tmp_path, "with_c", options=_opts(epochs=2, hidden_train_dir=str(folder))
    )
    la = torch.tensor([r["loss"] for r in _log(without.run_dir)])
    lb = torch.tensor([r["loss"] for r in _log(with_c.run_dir)])
    torch.testing.assert_close(la, lb, rtol=1e-5, atol=1e-7)
    assert bb1.n_encode == 30 and bb0.n_encode > bb1.n_encode  # 30 questions; uncached also encodes contexts
    meta = json.loads((with_c.run_dir / "meta.json").read_text("utf-8"))
    assert meta["hidden_train_dir"] == str(folder) and meta["stop_reason"] == "completed"


def test_question_with_different_text_does_not_reuse_cache(world):
    """alt_fraction: same qid, original text in one epoch and question_alt in another."""
    ds = _dataset(world)
    bb = FakeBackbone()
    hq = LP.HiddenQuestions(bb, ds, "cpu")
    orig = D.TrainQuestion("d0-0", "alpha beta gamma", (0, 1), "puntuale", "it")
    alt = D.TrainQuestion("d0-0", "delta epsilon zeta eta", (0, 1), "puntuale", "en")
    h1, _ = hq(orig)
    h2, _ = hq(alt)
    assert bb.n_encode == 2  # two encodings, one per text
    assert not (h1.shape == h2.shape and torch.equal(h1, h2))
    h1b, _ = hq(orig)  # same (qid, text) pair: no new encoding
    assert bb.n_encode == 2 and torch.equal(h1, h1b)


def test_inconsistent_token_count_raises_with_doc_id(world, tmp_path):
    ds = _dataset(world)
    folder = tmp_path / "hid"
    build_cache(ds, folder)
    man = json.loads((folder / "manifest.json").read_text("utf-8"))
    man["documents"]["d1"]["n_tokens"] += 1  # modify manifest only
    H.write_manifest(folder, man)
    hc = LP.HiddenContexts(folder, ds, "cpu")
    with pytest.raises(ValueError, match="d1: token mismatch"):
        hc.verify(c.doc_id for c in ds.contexts(0))


def test_doc_missing_from_manifest_or_changed_text(world, tmp_path):
    ds = _dataset(world)
    folder = tmp_path / "hid"
    build_cache(ds, folder)
    man = json.loads((folder / "manifest.json").read_text("utf-8"))
    del man["documents"]["d2"]
    H.write_manifest(folder, man)
    with pytest.raises(ValueError, match="d2: missing manifest entry"):
        LP.HiddenContexts(folder, ds, "cpu").verify(["d2"])

    folder2 = tmp_path / "hid2"
    build_cache(ds, folder2)
    man = json.loads((folder2 / "manifest.json").read_text("utf-8"))
    man["documents"]["d0"]["sha256_text"] = "0" * 64  # as if text.txt changed
    H.write_manifest(folder2, man)
    with pytest.raises(ValueError, match="d0: text.txt changed"):
        LP.HiddenContexts(folder2, ds, "cpu").verify(["d0"])


def test_cache_option_as_str_and_serializable(tmp_path):
    op = _opts(hidden_train_dir=tmp_path).resolve(_cfg())
    assert isinstance(op.hidden_train_dir, str)
    import yaml

    assert "hidden_train_dir" in yaml.safe_load(LP._yaml({"o": dataclasses.asdict(op)}))["o"]


def test_without_cache_legacy_path_unchanged(world):
    ds = _dataset(world)
    batch = next(iter(ds.batches(0, 3)))
    op = _opts().resolve(_cfg())
    assert op.hidden_train_dir is None and op.stop_plateau == 0 and op.eval_metric == "total"
    bb = FakeBackbone()
    LP.compute_loss(_head(), bb, batch, LP.HiddenQuestions(bb, ds, "cpu"), op, "cpu")
    assert bb.n_encode == len({d.qid for c in batch.contexts for d in c.questions}) + len(
        batch.contexts
    )


# ---------------------------------------------------------------------------------------------
# Plateau rule, best.pt, block and language summaries
# ---------------------------------------------------------------------------------------------


def _first_stop(values: list[float], n: int, delta: float) -> int | None:
    for i in range(len(values)):
        if LP.should_stop_plateau(values[: i + 1], n, delta):
            return i
    return None


def test_should_stop_plateau_triggers_at_expected_eval():
    # Best of previous 2: 0.55 at step 2 (idx 1) then 0.56; idx 2: +1 pt -> continue
    values = [0.50, 0.55, 0.56, 0.56, 0.5601]
    assert _first_stop(values, 2, 0.5) == 3  # 0.56 < max(0.55, 0.56) + 0.005
    assert _first_stop([0.50, 0.55, 0.56], 2, 0.5) is None  # +1 pt over 0.55: keep going
    assert _first_stop([0.50, 0.505, 0.506], 2, 0.5) == 2  # +0.1 pt: stop
    assert _first_stop([0.5, 0.5, 0.5], 0, 0.5) is None  # rule disabled
    assert not LP.should_stop_plateau([0.5, 0.5], 2, 0.5)  # window not full: no decision


def test_summarize_blocks_parity_rule_and_languages():
    assert LP.document_blocks(["d3", "d0", "d1", "d2", "d0"]) == {
        "d0": "A",
        "d1": "B",
        "d2": "A",
        "d3": "B",
    }
    rows = [
        {"doc_id": "d0", "language": "it", "recall": 1.0},
        {"doc_id": "d2", "language": "en", "recall": 0.0},
        {"doc_id": "d1", "language": "it", "recall": 1.0},
        {"doc_id": "d3", "language": "en", "recall": 0.5},
    ]
    r = LP.summarize_blocks(rows, ["d0", "d1", "d2", "d3"])
    assert r["recall_2K"]["total"] == pytest.approx(0.625)
    assert r["recall_2K"]["A"] == pytest.approx(0.5)  # d0, d2
    assert r["recall_2K"]["B"] == pytest.approx(0.75)  # d1, d3
    assert r["recall_2K"]["mean"] == pytest.approx(0.625)
    assert r["by_block"]["A"]["n"] == 2
    assert r["by_language"]["it"]["recall_2K"] == pytest.approx(1.0)
    assert r["by_language"]["en"]["recall_2K"] == pytest.approx(0.25)


def test_plateau_stops_training_and_writes_latest_and_best(world, tmp_path, monkeypatch):
    # Evals every 2 steps (2, 4, 6, 8, ...); recall 0.40, 0.50, 0.52, 0.52, ...
    # On 4th eval (step 8), 0.52 fails to beat best of previous 2 (0.52) by 0.5 pts
    monkeypatch.setattr(LP, "_evaluate", _fake_eval([0.40, 0.50, 0.52, 0.52, 0.52, 0.52]))
    res, _, _ = _run(
        world,
        tmp_path,
        "plateau",
        options=_opts(epochs=3, eval_every=2, stop_plateau=2, plateau_delta=0.5),
        evaluation=_fake_ev(),
    )
    assert res.stop_reason == "plateau" and res.steps == 8
    meta = json.loads((res.run_dir / "meta.json").read_text("utf-8"))
    assert meta["stop_reason"] == "plateau" and meta["stopped_at_max_steps"] is False
    assert meta["stopped_plateau"]["step"] == 8
    assert meta["best"]["step"] == 6 and meta["best"]["metric"] == pytest.approx(0.52)
    assert LP.load_checkpoint(res.run_dir / "latest.pt")["step"] == 8
    assert LP.load_checkpoint(res.run_dir / "best.pt")["step"] == 6
    # Resume reads history from log: at step 10 plateau triggers immediately
    fin, _, _ = _run(
        world,
        tmp_path,
        "resumed",
        options=_opts(epochs=3, eval_every=2, stop_plateau=2, plateau_delta=0.5),
        evaluation=_fake_ev(),
        head=IndexerHead(hidden=HIDDEN, n_heads=2, dim=16),
        resume=res.run_dir / "latest.pt",
    )
    assert fin.steps == 10 and fin.stop_reason == "plateau"


def test_without_plateau_training_runs_to_completion(world, tmp_path, monkeypatch):
    monkeypatch.setattr(LP, "_evaluate", _fake_eval([0.40] + [0.52] * 14))
    res, _, _ = _run(
        world, tmp_path, "full", options=_opts(epochs=3, eval_every=2), evaluation=_fake_ev()
    )
    assert res.stop_reason == "completed" and res.steps == 30
    meta = json.loads((res.run_dir / "meta.json").read_text("utf-8"))
    assert meta["stopped_plateau"] is None and meta["best"]["step"] == 4  # first 0.52


def test_plateau_requires_in_training_evaluations():
    with pytest.raises(ValueError, match="eval_every"):
        _opts(stop_plateau=3, eval_every=0).resolve(_cfg())
    with pytest.raises(ValueError, match="eval_metric"):
        _opts(eval_metric="X").resolve(_cfg())


# ---------------------------------------------------------------------------------------------
# Parser of scripts/train_indexer.py (no backbone, no dataset)
# ---------------------------------------------------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location(
        "train_indexer_test", ROOT / "scripts" / "train_indexer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parser_defaults_unchanged_and_hidden_dev_alias():
    mod = _script()
    a = mod.parser().parse_args([])
    assert a.hidden_dev == str(mod.HIDDEN_DIR) and a.hidden_train is None
    assert a.cache_dev_questions is None and a.v2_questions is None and a.stop_plateau == 0
    assert a.alt_fraction == 0.0 and a.include_multihop is False and a.p3_reuse_share == 0.15
    b = mod.parser().parse_args(["--hidden-dir", "X", "--hidden-train", "T"])
    assert b.hidden_dev == "X" and b.hidden_train == "T"
    c = mod.parser().parse_args(["--hidden-dev", "Y", "--cache-dev-questions", "Z.pt"])
    assert c.hidden_dev == "Y" and c.cache_dev_questions == "Z.pt"


def test_load_data_default_calls_make_dataset_as_before(tmp_path, monkeypatch):
    from cr.train import data as D

    spec = _script()
    p3 = tmp_path / "p3.jsonl"
    p3.write_text(json.dumps({"qid": "q"}) + "\n", "utf-8")
    called = {}
    monkeypatch.setattr(D, "default_train_paths", lambda: [p3])
    monkeypatch.setattr(D, "load_questions", lambda paths, split: [{"qid": "q", "doc_id": "d"}])
    monkeypatch.setattr(D, "read_jsonl", lambda p: [])
    monkeypatch.setattr(D, "document_splits", lambda: {})
    monkeypatch.setattr(
        D, "verify_disjointness", lambda *a, **k: {"train": set(), "dev": set(), "test": set()}
    )
    monkeypatch.setattr(
        D,
        "make_dataset",
        lambda cfg, **kw: called.update(kw=kw) or SimpleNamespace(),
    )
    a = spec.parser().parse_args([])
    spec.load_data(SimpleNamespace(), a)
    assert called["kw"] == {"paths": [p3], "question_limit": None, "context_tokens": None}


def test_load_v2_data_wires_apis_and_records_stats(tmp_path, monkeypatch):
    from cr.train import data as D

    spec = _script()
    v2 = tmp_path / "v2.jsonl"
    v2.write_text("", "utf-8")
    vp = tmp_path / "valid.jsonl"
    calls: dict = {}

    def read_v2(v2_paths, valid_path=None, p3_paths=None, p3_share=0.15, seed=0):
        calls.update(valid_path=valid_path, quota=p3_share, p3=p3_paths)
        return [{"qid": "q1", "doc_id": "d0"}, {"qid": "q2", "doc_id": "d1"}], {"dropped": 1}

    def make(cfg, **kw):
        calls["kw"] = kw
        return SimpleNamespace(batches=lambda epoch, n: [SimpleNamespace(contexts=[])])

    monkeypatch.setattr(D, "read_v2_questions", read_v2)
    monkeypatch.setattr(D, "default_train_paths", lambda: [tmp_path / "p3.jsonl"])
    monkeypatch.setattr(D, "load_bases", lambda path, split, regimes: [["d0", "d1"]])
    monkeypatch.setattr(
        D, "filter_in_base_duplicates", lambda qs, bases, extracted=None: (qs[:1], {"removed": 1})
    )
    monkeypatch.setattr(D, "read_jsonl", lambda p: [])
    monkeypatch.setattr(D, "document_splits", lambda: {})
    monkeypatch.setattr(
        D, "verify_disjointness", lambda *a, **k: {"train": set(), "dev": set(), "test": set()}
    )
    monkeypatch.setattr(D, "same_base_share", lambda batches, bases: 0.5)
    monkeypatch.setattr(D, "make_dataset", make)
    a = spec.parser().parse_args(
        [
            "--v2-questions", str(v2), "--valid-train", str(vp), "--bases", "b.json",
            "--base-regimes", "tipica", "--alt-fraction", "0.3333", "--include-multihop",
        ]
    )  # fmt: skip
    ds, dev, stat = spec.load_v2_data(SimpleNamespace(train=SimpleNamespace(seed=0)), a, D)
    assert calls["valid_path"] == str(vp) and calls["quota"] == 0.15
    assert calls["kw"]["questions"] == [{"qid": "q1", "doc_id": "d0"}]  # after filtering
    assert calls["kw"]["bases"] == [["d0", "d1"]] and calls["kw"]["alt_fraction"] == 0.3333
    assert calls["kw"]["include_multihop"] is True
    assert stat["v2_questions"] == {"dropped": 1} and stat["in_base_duplicates"] == {"removed": 1}
    assert stat["train_questions"] == 1 and stat["same_base_batch_share"] == 0.5
