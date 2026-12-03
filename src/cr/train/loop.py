"""Indexer training loop and checkpointing (M3-S10-T3/T4).

Contract: docs/01-architecture-and-repository.md (``cr.train``),
docs/phases/M3-indexer-training.md (S10-T3, S10-T4), and data/jobs/indexer-training-plan.md.

One STEP = one batch of ``B`` contexts (``TrainDataset.batches``), one optimizer update:

1. the frozen backbone (``torch.no_grad``, bf16) encodes each context ONCE (hidden states at
   layer L) and each question STANDALONE with template ``"Query: {q}"`` (same across all
   epochs: cached in RAM);
2. the head computes context keys (with grad) and question ``q, w``; only real question
   tokens (``q[start:]``) participate in scoring, excluding template tokens;
3. for each (question, batch context) pair, ``head.score`` -> box smoothing with excluded-token
   mask (``smooth_scores``) -> ``infonce_span``: positive = answer span
   (``answer_char_spans[0]``; table headers are NOT positives), negatives = out-of-span peaks
   in the same context + peak of every OTHER context in the batch;
4. loss = InfoNCE + ``lambda_kl`` * KL (+ ``lambda_tok`` * listwise token CE).

Design choices:

* Precision: head in fp32, no autocast; backbone stays bf16 without grad.
* Memory: each (question, context) pair uses ``torch.utils.checkpoint`` on ``head.score`` alone
  so only [S] smoothed scores stay live rather than [Tq*H_I, S]. Exact (no approximation).
  Disable via ``grad_checkpoint=False``.
* Cross-context negatives: never drawn from another crop of the same document (another crop
  may contain the answer: false negative); ``TrainDataset.batches`` avoids this when possible,
  and the loss skips same-doc pairs.
* Scheduler: linear warmup over ``warmup_frac`` of total steps, then cosine decay to
  ``lr_min_frac * lr``. Total steps are computed from epoch 0 and saved in the checkpoint.
* Resume: checkpoints hold head + optimizer + (epoch, batch_in_epoch) + data hash; batch order
  is deterministic in (seed, epoch).
* ``hidden_train_dir`` (optional): context hidden states loaded from disk cache
  (``HiddenContexts``: slice of full-doc 32K sliding windows matching production) instead of
  ``backbone.encode(crop)``. Backbone is then only used for questions.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cr.train import data as D
from cr.train import hidden as H
from cr.train import losses as L

CHECKPOINT_FORMAT = 1
EVAL_METRICS = ("total", "A", "B", "mean")  # metric for plateau stopping & best.pt


# ---------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------


@dataclass
class TrainOptions:
    """Training loop hyperparameters. ``None`` = inherit from ``cfg.train``."""

    epochs: int | None = None
    batch_contexts: int = 4  # provisional for 3090 (M3-S10-T3)
    max_contexts: int | None = None
    max_steps: int | None = None  # stop early after N total steps (and save): tests, smoke runs
    lr: float | None = None
    weight_decay: float | None = None
    seed: int | None = None
    tau: float = 1.0  # score temperature with unconstrained w
    lambda_kl: float = 0.0  # first model: InfoNCE only
    lambda_tok: float = 1.0  # listwise token CE (see compute_loss); 0 = off
    tau_tok: float = 0.2  # temperature for listwise token CE
    tok_cross: bool = False  # token CE denominator also includes other contexts in batch
    warmup_frac: float = 0.05
    lr_min_frac: float = 0.1
    clip_norm: float = 1.0
    smoothing: int | None = None  # default cfg.search.stage1.smoothing_width (15)
    n_hard_same: int = 4
    n_cross_topk: int = 1
    chunk_score: int = 4096
    grad_checkpoint: bool = True
    checkpoint_every: int = 200
    eval_every: int = 0  # 0 = no mid-run fast eval (only final if eval_final)
    eval_final: bool = True
    log_every: int = 1
    cache_query_max: int = 30000
    # Disk cache dir for context hidden states (``<doc_id>.npy``, see HiddenContexts);
    # None = recompute context crops with backbone every step
    hidden_train_dir: str | None = None
    # Plateau rule: 0 = off; N = stop if latest eval fails to exceed best of previous N
    # evals by at least ``plateau_delta`` percentage points (see should_stop_plateau)
    stop_plateau: int = 0
    plateau_delta: float = 0.5  # percentage points (recall in [0, 100])
    eval_metric: str = "total"  # total | A | B | mean: for plateau & best.pt

    def resolve(self, cfg: Any) -> TrainOptions:
        t = getattr(cfg, "train", None)
        s1 = getattr(getattr(cfg, "search", None), "stage1", None)
        o = dataclasses.replace(self)
        if o.epochs is None:
            o.epochs = int(getattr(t, "epochs", 1))
        if o.lr is None:
            o.lr = float(getattr(t, "lr", 3e-4))
        if o.weight_decay is None:
            o.weight_decay = float(getattr(t, "weight_decay", 0.01))
        if o.seed is None:
            o.seed = int(getattr(t, "seed", 0))
        if o.smoothing is None:
            o.smoothing = int(getattr(s1, "smoothing_width", 15))
        if o.batch_contexts < 1 or o.epochs < 1 or o.tau <= 0:
            raise ValueError("batch_contexts >= 1, epochs >= 1, and tau > 0 required")
        if o.hidden_train_dir is not None:
            o.hidden_train_dir = str(o.hidden_train_dir)
        legacy_map = {"totale": "total", "media": "mean"}
        if o.eval_metric in legacy_map:
            o.eval_metric = legacy_map[o.eval_metric]
        if o.eval_metric not in EVAL_METRICS:
            raise ValueError(f"eval_metric {o.eval_metric!r} not in {EVAL_METRICS}")
        if o.stop_plateau < 0 or o.plateau_delta < 0:
            raise ValueError("stop_plateau and plateau_delta must be >= 0")
        if o.stop_plateau and o.eval_every <= 0:
            raise ValueError("plateau rule requires eval_every > 0")
        return o


@dataclass
class FastEvalSpec:
    """Inputs needed by ``fast_eval.eval_checkpoint`` when the 51 dev hidden states exist."""

    hidden_dir: str | Path
    dev_questions: list[dict]
    question_hidden: dict
    tokenizer: Any = None
    extracted: str | Path | None = None

    def available(self) -> tuple[bool, str]:
        m = H.read_manifest(self.hidden_dir)
        docs = {q["doc_id"] for q in self.dev_questions}
        done = set((m.get("documents") or m.get("documenti") or {}).keys())
        if not m:
            return False, f"no manifest in {self.hidden_dir}"
        if not docs <= done:
            return False, f"missing hidden states for {len(docs - done)}/{len(docs)} dev docs"
        return True, ""


@dataclass
class TrainResult:
    run_dir: Path
    steps: int
    epoch: int
    n_questions: int
    n_contexts: int
    n_tokens: int
    seconds: float
    examples_per_s: float
    peak_vram_mib: float | None
    last_checkpoint: Path | None
    final_loss: float | None
    n_skipped: int = 0
    evals: list[dict] = field(default_factory=list)
    stop_reason: str = "completed"  # completed | max_steps | plateau


# ---------------------------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------------------------


def data_hash(dataset) -> str:
    """Fingerprint of training data: sorted qids, context length, seed, template."""
    h = hashlib.sha256()
    for q in sorted(d["qid"] for d in dataset.questions):
        h.update(q.encode("utf-8"))
        h.update(b"\0")
    h.update(
        f"{dataset.context_tokens}|{dataset.seed}|{dataset.template}|{dataset.max_query_tokens}".encode()
    )
    return h.hexdigest()


def lr_at_step(step: int, total: int, base: float, warmup_frac: float, min_frac: float) -> float:
    """Linear warmup (0-based ``step``) followed by cosine decay down to ``min_frac * base``."""
    warm = max(1, int(round(total * warmup_frac))) if warmup_frac > 0 else 0
    if warm and step < warm:
        return base * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return base * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _git_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        return r.stdout.strip() or "no-git"
    except OSError:
        return "no-git"


def _num(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _sync(device) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _h2(x: torch.Tensor) -> torch.Tensor:
    """``Backbone.encode`` returns [1, T, H] (hook captures input to final norm)."""
    return x[0] if x.dim() == 3 else x


def document_blocks(doc_ids) -> dict[str, str]:
    """Split sorted unique ``doc_ids`` into alternating A/B validation blocks."""
    return {d: "AB"[i % 2] for i, d in enumerate(sorted(set(doc_ids)))}


def _mean_recall(rows: list[dict]) -> tuple[float | None, int]:
    v = [float(r["recall"]) for r in rows if r.get("recall") is not None]
    return (float(np.mean(v)) if v else None), len(v)


def summarize_blocks(rows: list[dict], doc_ids) -> dict:
    """Head recall@2K broken down by A/B block and by language."""
    blocks = document_blocks(doc_ids)
    tot, _ = _mean_recall(rows)
    a, n_a = _mean_recall([r for r in rows if blocks.get(r["doc_id"]) == "A"])
    b, n_b = _mean_recall([r for r in rows if blocks.get(r["doc_id"]) == "B"])
    by_language = {}
    for lg in sorted({str(r.get("language") or r.get("lingua")) for r in rows}):
        v, n = _mean_recall(
            [r for r in rows if str(r.get("language") or r.get("lingua")) == lg]
        )
        by_language[lg] = {"n": n, "recall_2K": v}
    return {
        "recall_2K": {
            "total": tot,
            "A": a,
            "B": b,
            "mean": (a + b) / 2 if a is not None and b is not None else None,
        },
        "by_block": {"A": {"n": n_a, "recall_2K": a}, "B": {"n": n_b, "recall_2K": b}},
        "by_language": by_language,
    }


def should_stop_plateau(history: list[float], n: int, delta_points: float) -> bool:
    """Return True if the latest evaluation fails to improve over the previous ``n`` by >= ``delta_points``."""
    if n <= 0 or len(history) < n + 1:
        return False
    prev_best = max(history[-n - 1 : -1])
    return history[-1] < prev_best + delta_points / 100.0


def _evals_from_log(path: Path) -> list[dict]:
    """Read prior evaluation events recorded in ``train_log.jsonl`` (supports resume)."""
    if not path.is_file():
        return []
    rows = [json.loads(r) for r in path.read_text("utf-8").splitlines() if r.strip()]
    return [r for r in rows if r.get("event_type", r.get("tipo")) == "eval"]


def _best_eval(history: list[dict]) -> dict | None:
    """Return the evaluation event with the highest metric (earliest on ties)."""
    vals = [r for r in history if r.get("metric", r.get("metrica")) is not None]
    if not vals:
        return None
    b = max(vals, key=lambda r: r.get("metric", r.get("metrica")))
    return {
        "step": b.get("step", b.get("passo")),
        "metric": b.get("metric", b.get("metrica")),
        "metric_name": b.get("metric_name", b.get("metrica_nome")),
    }


def batches_per_epoch(n_contexts: int, batch_contexts: int, max_contexts: int | None) -> int:
    n = min(n_contexts, max_contexts) if max_contexts else n_contexts
    return math.ceil(n / batch_contexts)


def _epoch_batches(dataset, epoch: int, op: TrainOptions):
    """Yield epoch batches truncated at ``op.max_contexts`` total contexts."""
    seen = 0
    for b in dataset.batches(epoch, op.batch_contexts):
        if op.max_contexts:
            rem = op.max_contexts - seen
            if rem <= 0:
                return
            if len(b.contexts) > rem:
                b = D.Batch(b.contexts[:rem])
        seen += len(b.contexts)
        yield b


# ---------------------------------------------------------------------------------------------
# Single step
# ---------------------------------------------------------------------------------------------


class HiddenContexts:
    """Slice context hidden states from an on-disk cache (``hidden_train_dir``).

    Replaces ``backbone.encode(ctx.ids)`` with ``[token_start, token_start + T)`` sliced
    from full-document 32K sliding-window hidden states cached on disk (``cr.train.hidden``).
    Uses mmap with a bounded LRU cache of open documents so RAM stays flat.
    """

    def __init__(self, directory: str | Path, dataset, device, max_documents: int = 2):
        self.directory = Path(directory)
        self.dataset = dataset
        self.device = device
        self.max_documents = max_documents
        manifest_raw = H.read_manifest(self.directory)
        self._manifest = manifest_raw.get("documents") or manifest_raw.get("documenti") or {}
        if not self._manifest:
            raise ValueError(f"no documents manifest found in {self.directory}")
        self._mm: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ok: set[str] = set()

    def verify(self, doc_ids) -> None:
        """Validate every listed document upfront before training begins."""
        for d in sorted(set(doc_ids)):
            self._open(d)

    def _check(self, doc_id: str) -> None:
        entry = self._manifest.get(doc_id)
        if entry is None:
            raise ValueError(f"{doc_id}: missing manifest entry in {self.directory}")
        if not (
            (self.directory / f"{doc_id}.npy").is_file()
            and (self.directory / f"{doc_id}.offsets.npy").is_file()
        ):
            raise ValueError(f"{doc_id}: missing hidden or offsets file in {self.directory}")
        mm = H.read_hidden(self.directory, doc_id)
        off = H.read_offsets(self.directory, doc_id)
        n_ds = len(self.dataset.cache.get(doc_id).ids)
        n_man = entry["n_tokens"] if "n_tokens" in entry else entry.get("n_token")
        if not (n_man == n_ds == mm.shape[0] == off.shape[0]):
            raise ValueError(
                f"{doc_id}: token mismatch: manifest {n_man}, dataset {n_ds}, "
                f"hidden {mm.shape[0]}, offsets {off.shape[0]}"
            )
        if mm.ndim != 2 or mm.shape[1] != H.HIDDEN or mm.dtype != np.uint16:
            raise ValueError(f"{doc_id}: unexpected hidden shape/dtype {mm.shape} {mm.dtype}")
        expected_sha = entry.get("sha256_text") or entry.get("sha256_testo")
        if expected_sha != D.sha256_text(self.dataset.cache.text(doc_id)):
            raise ValueError(f"{doc_id}: text.txt changed after hidden states were computed")

    def _open(self, doc_id: str) -> np.ndarray:
        if doc_id in self._mm:
            self._mm.move_to_end(doc_id)
            return self._mm[doc_id]
        if doc_id not in self._ok:
            self._check(doc_id)
            self._ok.add(doc_id)
        mm = H.read_hidden(self.directory, doc_id)  # mmap: zero copy in RAM
        self._mm[doc_id] = mm
        while len(self._mm) > self.max_documents:
            self._mm.popitem(last=False)
        return mm

    def __call__(self, ctx) -> torch.Tensor:
        """bf16 [T, 1024] tensor on device for ``ctx`` (``TrainContext``)."""
        mm = self._open(ctx.doc_id)
        a, T = int(ctx.token_start), len(ctx)
        if a + T > mm.shape[0]:
            raise ValueError(
                f"{ctx.doc_id}: context [{a}, {a + T}) exceeds hidden length {mm.shape[0]}"
            )
        return H.to_torch_bf16(mm[a : a + T], self.device)


class HiddenQuestions:
    """In-RAM cache of standalone encoded question hidden states (independent of head)."""

    def __init__(self, backbone, dataset, device, max_entries: int = 30000):
        self.backbone = backbone
        self.dataset = dataset
        self.device = device
        self.max_entries = max_entries
        self._c: dict[tuple[str, str], tuple[torch.Tensor, int]] = {}

    def __call__(self, d: D.TrainQuestion) -> tuple[torch.Tensor, int]:
        key = (d.qid, d.text)
        entry = self._c.get(key)
        if entry is None:
            ids, start = self.dataset.encode(d.text)
            x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                hq = _h2(self.backbone.encode(x)).detach().to(torch.bfloat16).cpu().clone()
            entry = (hq, start)
            if len(self._c) < self.max_entries:
                self._c[key] = entry
        return entry[0].to(self.device), entry[1]


def compute_loss(
    head,
    backbone,
    batch: D.Batch,
    hq_cache: HiddenQuestions,
    op: TrainOptions,
    device,
    labels: Callable | None = None,
    hidden_contexts: Callable | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute batch loss (gradients on head only) and scalar diagnostics."""
    from torch.utils.checkpoint import checkpoint

    ctxs = batch.contexts
    keys, excluded = [], []
    for ctx in ctxs:
        if hidden_contexts is not None:
            h = hidden_contexts(ctx).detach()
        else:
            x = torch.from_numpy(ctx.ids.astype(np.int64)).unsqueeze(0).to(device)
            with torch.no_grad():
                h = _h2(backbone.encode(x)).detach()
            del x
        keys.append(head.keys(h))  # grad flows to head params only
        excluded.append(torch.from_numpy(ctx.excluded).to(device))
        del h

    questions, home = [], []
    for c, ctx in enumerate(ctxs):
        for d in ctx.questions:
            questions.append((c, d))
            home.append(c)
    hq_l, start_l = zip(*[hq_cache(d) for _, d in questions], strict=True)
    lengths = [h.shape[0] for h in hq_l]
    q_all, w_all = head.queries(torch.cat(hq_l))
    q_i = [t[st:] for t, st in zip(torch.split(q_all, lengths), start_l, strict=True)]
    w_i = [t[st:] for t, st in zip(torch.split(w_all, lengths), start_l, strict=True)]

    def score_fn(q, w, k):
        # Mean (not sum) over query tokens keeps score scale O(1) independent of query length.
        return head.score(q, w, k, chunk=op.chunk_score) / q.shape[0]

    n_q, n_c = len(questions), len(ctxs)
    smoothed: list[list[torch.Tensor | None]] = [[None] * n_c for _ in range(n_q)]
    raw_home: list[torch.Tensor | None] = [None] * n_q
    use_kl = op.lambda_kl > 0
    for i, (c0, _d) in enumerate(questions):
        for c in range(n_c):
            if c != c0 and (op.n_cross_topk == 0 or ctxs[c].doc_id == ctxs[c0].doc_id):
                continue
            if op.grad_checkpoint and torch.is_grad_enabled():
                s = checkpoint(score_fn, q_i[i], w_i[i], keys[c], use_reentrant=False)
            else:
                s = score_fn(q_i[i], w_i[i], keys[c])
            if c == c0 and use_kl:
                raw_home[i] = s
            smoothed[i][c] = L.smooth_scores(s, exclude=excluded[c], width=op.smoothing)

    spans = [[d.span] for _, d in questions]
    loss, diag = L.infonce_span(
        smoothed,
        home,
        spans,
        tau=op.tau,
        n_hard_same=op.n_hard_same,
        n_cross_topk=op.n_cross_topk,
    )
    diag = dict(diag)
    diag["loss_infonce"] = float(loss.detach())
    kl_tot = loss.new_zeros(())
    diag["loss_kl"] = 0.0
    if use_kl:
        if labels is None:
            raise ValueError("lambda_kl > 0 requires teacher labels callback")
        kls = []
        for i, (c0, d) in enumerate(questions):
            lab = labels(d, ctxs[c0])
            if lab is not None:
                kls.append(L.kl_document(raw_home[i], lab, exclude=excluded[c0]))
        if kls:
            kl_tot = torch.stack(kls).mean()
        diag["loss_kl"] = float(kl_tot.detach())
    total = loss + op.lambda_kl * kl_tot if use_kl else loss
    diag["loss_tok"] = 0.0
    if op.lambda_tok > 0:
        # Dense listwise token CE on the home context: -log(softmax mass in answer span).
        tok = []
        for i, (c0, d) in enumerate(questions):
            s_i = smoothed[i][c0]
            a_, b_ = d.span
            if s_i is None or b_ <= a_:
                continue
            z = s_i / op.tau_tok
            den = z
            if op.tok_cross:
                others = [
                    smoothed[i][c] / op.tau_tok
                    for c in range(n_c)
                    if c != c0 and smoothed[i][c] is not None
                ]
                if others:
                    den = torch.cat([z, *others])
            tok.append(torch.logsumexp(den, 0) - torch.logsumexp(z[a_:b_], 0))
        if tok:
            lt = torch.stack(tok).mean()
            diag["loss_tok"] = float(lt.detach())
            total = total + op.lambda_tok * lt
    diag["n_questions"] = float(n_q)
    diag["n_contexts"] = float(n_c)
    diag["n_tokens"] = float(sum(len(c) for c in ctxs))
    return total, diag


# ---------------------------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------------------------


def _head_config(head) -> dict:
    return {
        k: getattr(head, k)
        for k in ("hidden", "n_heads", "dim", "key_norm", "activation", "key_mlp")
        if hasattr(head, k)
    }


def save_checkpoint(
    directory: Path,
    filename: str,
    head,
    opt,
    state: dict,
    data: dict,
    cfg_dict: dict | None,
    *,
    update_latest: bool = True,
) -> Path:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "head": head.state_dict(),
        "opt": opt.state_dict(),
        "head_config": _head_config(head),
        "cfg": cfg_dict,
        "rng": torch.get_rng_state(),
        **state,
        **data,
    }
    dest = directory / filename
    tmp = dest.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dest)
    if not update_latest:  # e.g. best.pt: latest.pt keeps the latest step state
        return dest
    latest = directory / "latest.pt"
    tmp2 = latest.with_suffix(".tmp")
    shutil.copyfile(dest, tmp2)
    os.replace(tmp2, latest)
    return dest


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    p = Path(path)
    if p.is_dir():
        cand = p / "latest.pt"
        p = cand if cand.is_file() else (p / "ultimo.pt")
    return torch.load(p, map_location=map_location, weights_only=False)


# ---------------------------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------------------------


def _run_dir(runs_dir: Path, name: str, day: str) -> Path:
    base = runs_dir / f"{day}-{name}"
    c, k = base, 1
    while c.exists() and any(c.iterdir()):
        k += 1
        c = runs_dir / f"{day}-{name}-{k}"
    c.mkdir(parents=True, exist_ok=True)
    return c


def _write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), "utf-8")


def _evaluate(
    head, ev: FastEvalSpec, step: int, directory: Path, ev_state: dict, device
) -> dict:
    from cr.train import fast_eval as E

    head.eval()
    try:
        out = E.eval_checkpoint(
            head,
            ev.hidden_dir,
            ev.dev_questions,
            f"step{step:06d}",
            question_hidden=ev.question_hidden,
            tokenizer=ev.tokenizer,
            extracted=ev.extracted,
            runs_dir=directory / "eval",
            device=str(device),
            reuse_rows=ev_state.get("reuse"),
            day="eval",
        )
    finally:
        head.train()
    if "reuse" not in ev_state:
        ev_state["reuse"] = {
            k: v for k, v in out["rows"].items() if k in ("bm25_blocks", "random")
        }
    sys_sum = out["summary"]["systems"]
    return {
        "recall": {k: v.get("recall") for k, v in sys_sum.items()},
        "coverage": {k: v.get("coverage") for k, v in sys_sum.items()},
        "by_type_head": {t: b.get("recall") for t, b in sys_sum["head"].get("by_type", {}).items()},
        "comparisons": {
            k: {c: v[c]["verdict"] for c in ("recall", "coverage")}
            for k, v in out["summary"]["comparisons"].items()
        },
        **summarize_blocks(out["rows"]["head"], [q["doc_id"] for q in ev.dev_questions]),
        "seconds": out["summary"]["seconds"],
    }


def train(
    cfg,
    dataset,
    head,
    *,
    backbone,
    options: TrainOptions | None = None,
    name: str = "indexer",
    runs_dir: str | Path | None = None,
    resume: str | Path | None = None,
    evaluation: FastEvalSpec | None = None,
    labels: Callable | None = None,
    day: str | None = None,
    device=None,
    printer: Callable[[str], None] | None = print,
    extra_meta: dict | None = None,
) -> TrainResult:
    """Train ``head`` with ``backbone`` frozen. Returns :class:`TrainResult`.

    ``resume`` accepts ``latest.pt`` (or run directory) to continue in the same folder.
    ``labels(question, context) -> TeacherLabel | None`` is required only when ``lambda_kl > 0``.
    """
    op = (options or TrainOptions()).resolve(cfg)
    if op.lambda_kl > 0 and labels is None:
        raise ValueError("lambda_kl > 0 requires labels callback")
    log = printer or (lambda _s: None)
    device = torch.device(device) if device is not None else next(head.parameters()).device
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=op.lr, weight_decay=op.weight_decay)

    cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else None
    fingerprint = data_hash(dataset)
    n_ctx0 = len(dataset.contexts(0))
    if n_ctx0 == 0:
        raise ValueError("no training contexts")
    hidden_ctx = None
    if op.hidden_train_dir:
        hidden_ctx = HiddenContexts(op.hidden_train_dir, dataset, device)
        hidden_ctx.verify(c.doc_id for c in dataset.contexts(0))
    per_epoch0 = batches_per_epoch(n_ctx0, op.batch_contexts, op.max_contexts)
    total = op.epochs * per_epoch0

    step = epoch = batch0 = 0
    n_skipped = 0
    if resume is not None:
        ck = load_checkpoint(resume, map_location="cpu")
        checks = (
            ("data_hash", "hash_dati", fingerprint),
            ("batch_contexts", "batch_contesti", op.batch_contexts),
            ("max_contexts", "max_contesti", op.max_contexts),
            ("total_steps", "totale_passi", total),
        )
        for en_k, legacy_k, expected in checks:
            val = ck[en_k] if en_k in ck else ck.get(legacy_k)
            if val != expected:
                raise ValueError(f"cannot resume: {en_k} {val!r} != {expected!r}")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"] if "step" in ck else ck["passo"])
        epoch = int(ck["epoch"] if "epoch" in ck else ck["epoca"])
        batch0 = int(ck["batch_in_epoch"] if "batch_in_epoch" in ck else ck["batch_in_epoca"])
        torch.set_rng_state(ck["rng"])
        rp = Path(resume)
        run_dir = rp if rp.is_dir() else rp.parent
        log(f"[train] resuming from {run_dir} at step {step} (epoch {epoch}, batch {batch0})")
    else:
        torch.manual_seed(op.seed)
        base = Path(runs_dir) if runs_dir is not None else _runs_default()
        run_dir = _run_dir(base, name, day or date.today().isoformat())
        (run_dir / "config.yaml").write_text(
            _yaml({"options": dataclasses.asdict(op), "head": _head_config(head), "cfg": cfg_dict}),
            "utf-8",
        )

    meta_f = run_dir / "meta.json"
    meta = json.loads(meta_f.read_text("utf-8")) if meta_f.is_file() else {}
    meta.setdefault("name", name)
    meta.setdefault("commit", _git_commit())
    meta["seed"] = op.seed
    meta["data_hash"] = fingerprint
    meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    meta["torch"] = torch.__version__
    meta["python"] = sys.version.split()[0]
    meta["head_params"] = sum(p.numel() for p in head.parameters())
    meta["total_steps"] = total
    meta["n_contexts_epoch0"] = n_ctx0
    meta["dataset"] = dataset.stats(0)
    meta["hidden_train_dir"] = op.hidden_train_dir
    if extra_meta:
        meta["run_stats"] = extra_meta
    meta.setdefault("resumes", [])
    if resume is not None:
        meta["resumes"].append({"step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    meta["start"] = meta.get("start") or time.strftime("%Y-%m-%d %H:%M:%S")
    _write_json(meta_f, meta)

    ev_active = False
    if evaluation is not None and (op.eval_every > 0 or op.eval_final):
        ok, why = evaluation.available()
        ev_active = ok
        if not ok:
            log(f"[train] WARNING: fast eval skipped ({why})")
    ev_state: dict = {}
    evals: list[dict] = []
    ev_history: list[dict] = _evals_from_log(run_dir / "train_log.jsonl")
    plateau_result: dict = {}

    hq_cache = HiddenQuestions(backbone, dataset, device, op.cache_query_max)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    tot_q = tot_ctx = tot_tok = 0
    t_compute = 0.0
    final_loss = None
    last_ck: Path | None = None
    stopped = False
    reason = "completed"

    ck_data = {
        "data_hash": fingerprint,
        "seed": op.seed,
        "batch_contexts": op.batch_contexts,
        "max_contexts": op.max_contexts,
        "total_steps": total,
        "options": dataclasses.asdict(op),
    }
    log_f = (run_dir / "train_log.jsonl").open("a", encoding="utf-8")

    def save(step_: int, ep: int, b: int) -> Path:
        st = {"step": step_, "epoch": ep, "batch_in_epoch": b}
        return save_checkpoint(
            run_dir, f"ckpt-step{step_:06d}.pt", head, opt, st, ck_data, cfg_dict
        )

    def eval_now(step_: int, ep_: int, b_: int) -> bool:
        """Run fast eval; update ``best.pt`` if improved; return True if plateau stops."""
        r = _evaluate(head, evaluation, step_, run_dir, ev_state, device)
        metric = r["recall_2K"][op.eval_metric]
        r.update(
            {
                "event_type": "eval",
                "step": step_,
                "metric": metric,
                "metric_name": op.eval_metric,
            }
        )
        prev = [x.get("metric", x.get("metrica")) for x in ev_history]
        prev_valid = [v for v in prev if v is not None]
        if metric is not None and (not prev_valid or metric > max(prev_valid)):
            st_m = {"step": step_, "epoch": ep_, "batch_in_epoch": b_}
            st_m.update({"metric": metric, "metric_name": op.eval_metric})
            save_checkpoint(
                run_dir,
                "best.pt",
                head,
                opt,
                st_m,
                ck_data,
                cfg_dict,
                update_latest=False,
            )
            r["best"] = True
        ev_history.append(r)
        evals.append(r)
        log_f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log_f.flush()
        log(
            f"[eval] step {step_}: recall {r['recall']} | 2K A {r['recall_2K']['A']} "
            f"B {r['recall_2K']['B']} tot {r['recall_2K']['total']}"
        )
        if metric is None or op.stop_plateau <= 0:
            return False
        series = [
            x.get("metric", x.get("metrica"))
            for x in ev_history
            if x.get("metric", x.get("metrica")) is not None
        ]
        if not should_stop_plateau(series, op.stop_plateau, op.plateau_delta):
            return False
        plateau_result.update(
            {
                "step": step_,
                "n": op.stop_plateau,
                "delta_points": op.plateau_delta,
                "metric_name": op.eval_metric,
                "series": series,
            }
        )
        log(f"[train] plateau: no improvement >= {op.plateau_delta} pts; stopping")
        return True

    try:
        ep = epoch
        b_idx = batch0
        for ep in range(epoch, op.epochs):
            skip = batch0 if ep == epoch else 0
            b_idx = skip
            for batch in islice(_epoch_batches(dataset, ep, op), skip, None):
                t0 = time.perf_counter()
                lr = lr_at_step(step, total, op.lr, op.warmup_frac, op.lr_min_frac)
                for g in opt.param_groups:
                    g["lr"] = lr
                loss, diag = compute_loss(
                    head,
                    backbone,
                    batch,
                    hq_cache,
                    op,
                    device,
                    labels,
                    hidden_contexts=hidden_ctx,
                )
                opt.zero_grad(set_to_none=True)
                ok = bool(torch.isfinite(loss))
                gnorm = float("nan")
                if ok:
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), op.clip_norm))
                    ok = math.isfinite(gnorm)
                if ok:
                    opt.step()
                else:
                    n_skipped += 1
                    opt.zero_grad(set_to_none=True)
                    log(f"[train] step {step}: non-finite loss/grad, step skipped")
                _sync(device)
                dt = time.perf_counter() - t0
                t_compute += dt
                step += 1
                b_idx += 1
                tot_q += int(diag["n_questions"])
                tot_ctx += int(diag["n_contexts"])
                tot_tok += int(diag["n_tokens"])
                final_loss = _num(loss.detach())
                if op.log_every and step % op.log_every == 0:
                    rec = {
                        "event_type": "train",
                        "step": step,
                        "epoch": ep,
                        "loss": final_loss,
                        "loss_infonce": _num(diag["loss_infonce"]),
                        "loss_kl": _num(diag["loss_kl"]),
                        "loss_tok": _num(diag["loss_tok"]),
                        "acc_top1": _num(diag["acc_top1"]),
                        "margin_mean": _num(diag["margin_mean"]),
                        "pos_mean": _num(diag["pos_mean"]),
                        "neg_mean": _num(diag["neg_mean"]),
                        "n_queries": diag["n_queries"],
                        "n_skipped": diag["n_skipped"],
                        "lr": lr,
                        "grad_norm": _num(gnorm),
                        "skipped": not ok,
                        "n_questions": int(diag["n_questions"]),
                        "n_contexts": int(diag["n_contexts"]),
                        "examples_per_s": diag["n_questions"] / dt,
                        "step_seconds": dt,
                    }
                    if str(device).startswith("cuda"):
                        rec["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
                    log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    log_f.flush()
                    log(
                        f"[train] step {step}/{total} loss {final_loss} acc {rec['acc_top1']} "
                        f"margin {rec['margin_mean']} lr {lr:.2e} {rec['examples_per_s']:.1f} ex/s"
                    )
                if op.checkpoint_every and step % op.checkpoint_every == 0:
                    last_ck = save(step, ep, b_idx)
                if (
                    ev_active
                    and op.eval_every
                    and step % op.eval_every == 0
                    and eval_now(step, ep, b_idx)
                ):
                    stopped, reason = True, "plateau"
                    break
                if op.max_steps is not None and step >= op.max_steps:
                    stopped, reason = True, "max_steps"
                    break
            if stopped:
                break
            batch0 = 0
        # Next-to-execute state: (epoch, batch_in_epoch). batch_in_epoch == len(epoch) skips
        # all batches in that epoch on resume and moves to the next epoch cleanly.
        ep_s, b_s = (ep, b_idx) if stopped else (op.epochs, 0)
        last_ck = save(step, ep_s, b_s)
        if ev_active and op.eval_final and not (op.eval_every and step % op.eval_every == 0):
            eval_now(step, ep_s, b_s)
    finally:
        log_f.close()

    seconds = time.perf_counter() - t_start
    peak = torch.cuda.max_memory_allocated() / 2**20 if str(device).startswith("cuda") else None
    meta = json.loads(meta_f.read_text("utf-8"))
    meta.update(
        {
            "end": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_s": meta.get("duration_s", 0.0) + seconds,
            "steps": step,
            "n_skipped": n_skipped,
            "examples_per_s": tot_q / max(t_compute, 1e-9),
            "peak_vram_mib": peak,
            "last_checkpoint": str(last_ck),
            "stopped_at_max_steps": reason == "max_steps",
            "stop_reason": reason,
            "stopped_plateau": plateau_result or None,
            "best": _best_eval(ev_history),
        }
    )
    _write_json(meta_f, meta)
    return TrainResult(
        run_dir=run_dir,
        steps=step,
        epoch=ep_s,
        n_questions=tot_q,
        n_contexts=tot_ctx,
        n_tokens=tot_tok,
        seconds=seconds,
        examples_per_s=tot_q / max(t_compute, 1e-9),
        peak_vram_mib=peak,
        last_checkpoint=last_ck,
        final_loss=final_loss,
        n_skipped=n_skipped,
        evals=evals,
        stop_reason=reason,
    )


def _runs_default() -> Path:
    from cr.paths import runs_dir

    return runs_dir()


def _yaml(obj) -> str:
    import yaml

    return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
