"""``cr.train.loop``: mini CPU training with a fake backbone (deterministic hidden states from ids)."""

from __future__ import annotations

import json
import re
import zlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cr.indexer.head import IndexerHead  # noqa: E402
from cr.train import data as D  # noqa: E402
from cr.train import loop as LP  # noqa: E402

HIDDEN = 1024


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
    """``encode(ids) -> [1, T, 1024]`` bf16: fixed random embedding table (no grad)."""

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
                    "lingua": "it",
                    "finestra": [a, b],
                }
            )
    return ext, questions


def _dataset(world, **kw):
    ext, questions = world
    return D.TrainDataset(questions, CrcTok(), context_tokens=250, seed=1, extracted=ext, **kw)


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
        checkpoint_every=4,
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


# ---------------------------------------------------------------------------------------------


def test_lr_warmup_and_decay():
    v = [LP.lr_at_step(p, 100, 1.0, 0.1, 0.1) for p in range(100)]
    assert v[0] == pytest.approx(0.1) and v[9] == pytest.approx(1.0)
    assert all(a >= b - 1e-12 for a, b in zip(v[9:], v[10:], strict=False))
    assert v[-1] == pytest.approx(0.1, abs=0.02)
    assert LP.lr_at_step(0, 10, 1.0, 0.0, 0.5) == pytest.approx(1.0)


def test_loss_decreases_and_gradients_stay_in_head_only(world, tmp_path):
    res, head, bb = _run(world, tmp_path, "decreases", options=_opts(epochs=3, checkpoint_every=0))
    log = _log(res.run_dir)
    assert len(log) == res.steps == 3 * LP.batches_per_epoch(len(_dataset(world).contexts(0)), 3, None)
    first = [r["loss"] for r in log[:4]]
    last = [r["loss"] for r in log[-4:]]
    assert sum(last) / 4 < 0.6 * sum(first) / 4, (first, last)
    assert log[-1]["acc_top1"] > log[0]["acc_top1"] or log[-1]["acc_top1"] == 1.0
    # Backbone is untouched
    assert bb.emb.weight.grad is None and not bb.emb.weight.requires_grad
    assert all(r["lr"] > 0 for r in log) and "examples_per_s" in log[0]
    meta = json.loads((res.run_dir / "meta.json").read_text("utf-8"))
    for k in ("commit", "seed", "gpu", "duration_s", "data_hash", "head_params"):
        assert k in meta
    assert (res.run_dir / "config.yaml").is_file()


def test_head_only_gradients_and_grad_checkpoint_equivalence(world):
    ds = _dataset(world)
    batch = next(iter(ds.batches(0, 3)))
    grads = []
    for ck in (True, False):
        head = _head()
        op = _opts(grad_checkpoint=ck).resolve(_cfg())
        bb = FakeBackbone()
        loss, diag = LP.compute_loss(head, bb, batch, LP.HiddenQuestions(bb, ds, "cpu"), op, "cpu")
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
        assert diag["n_queries"] > 0 and diag["n_contexts"] == 3
        grads.append([p.grad.clone() for p in head.parameters()])
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_checkpoint_and_resume_reproduce_continuous_run(world, tmp_path):
    cont, h_cont, _ = _run(world, tmp_path, "continuous", options=_opts())
    part, _, _ = _run(world, tmp_path, "resumed", options=_opts(max_steps=5))
    assert part.steps == 5 and (part.run_dir / "latest.pt").is_file()
    ck = LP.load_checkpoint(part.run_dir)
    for k in ("head", "opt", "step", "epoch", "batch_in_epoch", "seed", "data_hash", "cfg"):
        assert k in ck
    assert ck["step"] == 5 and ck["head_config"]["n_heads"] == 2
    assert list(part.run_dir.glob("ckpt-step*.pt"))
    # Resume: initial head differs (re-initialized): only checkpoint weights should matter
    h2 = IndexerHead(hidden=HIDDEN, n_heads=2, dim=16)
    fin, _, _ = _run(
        world, tmp_path, "x", options=_opts(), head=h2, resume=part.run_dir / "latest.pt"
    )
    assert fin.run_dir == part.run_dir and fin.steps == cont.steps
    for (n, a), (_, b) in zip(h_cont.state_dict().items(), h2.state_dict().items(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, msg=n)
    # Log continues seamlessly with identical losses
    lc = [r["loss"] for r in _log(cont.run_dir)]
    lr_ = [r["loss"] for r in _log(fin.run_dir)]
    assert [r["step"] for r in _log(fin.run_dir)] == list(range(1, cont.steps + 1))
    torch.testing.assert_close(torch.tensor(lr_), torch.tensor(lc), rtol=1e-4, atol=1e-6)


def test_resume_rejects_mismatched_data_or_batch_size(world, tmp_path):
    part, _, _ = _run(world, tmp_path, "a", options=_opts(max_steps=2))
    with pytest.raises(ValueError, match="batch_contexts"):
        _run(world, tmp_path, "b", options=_opts(batch_contexts=2), resume=part.run_dir)
    ext, questions = world
    other = D.TrainDataset(questions[:-1], CrcTok(), context_tokens=250, seed=1, extracted=ext)
    with pytest.raises(ValueError, match="data_hash"):
        LP.train(
            _cfg(), other, _head(), backbone=FakeBackbone(), options=_opts(),
            runs_dir=tmp_path / "runs", resume=part.run_dir, printer=None,
        )  # fmt: skip


def test_lambda_kl_zero_without_labels_and_kl_with_labels(world, tmp_path):
    res, _, _ = _run(world, tmp_path, "nokl", options=_opts(epochs=1, lambda_kl=0.0))
    assert all(r["loss_kl"] == 0.0 for r in _log(res.run_dir))
    with pytest.raises(ValueError, match="labels"):
        _run(world, tmp_path, "kl-missing", options=_opts(epochs=1, lambda_kl=1.0))

    def labels(q, ctx):
        i, j = q.span
        return SimpleNamespace(
            topk_idx=list(range(i, j)), topk_p=[0.9 / (j - i)] * (j - i), residual_mass=0.1
        )

    res2, _, _ = _run(
        world,
        tmp_path,
        "kl",
        options=_opts(epochs=1, lambda_kl=1.0, lambda_tok=0.0, max_steps=2),
        labels=labels,
    )
    r = _log(res2.run_dir)[0]
    assert r["loss_kl"] > 0 and r["loss"] == pytest.approx(
        r["loss_infonce"] + r["loss_kl"], rel=1e-4
    )


def test_listwise_ce_adds_to_infonce(world, tmp_path):
    res, _, _ = _run(world, tmp_path, "tok", options=_opts(epochs=1, max_steps=2))
    r = _log(res.run_dir)[0]
    assert r["loss_tok"] > 0
    assert r["loss"] == pytest.approx(r["loss_infonce"] + r["loss_tok"], rel=1e-4)


def test_tok_cross_widens_listwise_ce_denominator(world):
    ds = _dataset(world)
    ctxs = ds.contexts(0)
    pair = [ctxs[0], next(c for c in ctxs if c.doc_id != ctxs[0].doc_id)]
    bb = FakeBackbone()
    val = {}
    for cross in (False, True):
        op = _opts(lambda_tok=1.0, tok_cross=cross).resolve(_cfg())
        _, diag = LP.compute_loss(
            _head(), bb, D.Batch(pair), LP.HiddenQuestions(bb, ds, "cpu"), op, "cpu"
        )
        val[cross] = diag["loss_tok"]
    assert val[True] > val[False] > 0  # larger denominator cannot lower CE


def test_no_negatives_from_same_document_context(world):
    ds = _dataset(world)
    ctxs = [c for c in ds.contexts(0) if c.doc_id == "d0"][:2]
    assert len(ctxs) == 2
    bb = FakeBackbone()
    op = _opts(n_hard_same=0, n_cross_topk=1).resolve(_cfg())
    _, diag = LP.compute_loss(
        _head(), bb, D.Batch(ctxs), LP.HiddenQuestions(bb, ds, "cpu"), op, "cpu"
    )
    assert diag["n_queries"] == 0 and diag["n_skipped"] == diag["n_questions"]  # no negatives
    others = [ctxs[0], next(c for c in ds.contexts(0) if c.doc_id == "d1")]
    _, diag = LP.compute_loss(
        _head(), bb, D.Batch(others), LP.HiddenQuestions(bb, ds, "cpu"), op, "cpu"
    )
    assert diag["n_queries"] == diag["n_questions"]


def test_max_contexts_and_question_cache(world, tmp_path):
    res, _, bb = _run(world, tmp_path, "max", options=_opts(epochs=2, max_contexts=7))
    assert res.steps == 2 * LP.batches_per_epoch(99, 3, 7) == 6
    assert res.n_contexts == 14
    # One forward per context + one per unique question (cached across epochs)
    assert bb.n_encode <= 14 + 2 * 7


def test_unavailable_fast_eval_skips_with_warning(world, tmp_path):
    msg: list[str] = []
    ev = LP.FastEvalSpec(tmp_path / "empty", [{"doc_id": "d0", "qid": "q"}], {})
    assert ev.available()[0] is False
    LP.train(
        _cfg(), _dataset(world), _head(), backbone=FakeBackbone(),
        options=_opts(epochs=1, max_steps=2, eval_every=1), runs_dir=tmp_path / "runs",
        evaluation=ev, printer=msg.append,
    )  # fmt: skip
    assert any("fast eval skipped" in m for m in msg)
