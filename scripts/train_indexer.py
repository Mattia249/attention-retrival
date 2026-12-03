#!/usr/bin/env python
"""Train the IndexerHead (M3-S10-T3/T4/T5): frozen backbone at L = 12, InfoNCE (lambda_kl = 0).

Before loading the backbone: verify train/dev/test disjointness (documents.csv, groups)
on real data, no active Strata/llama-server, free GPU. Then run ``cr.train.loop.train``:
summary at end of run (questions, contexts, tokens, peak VRAM, examples/s) and record
in ``runs/<date>-<name>/``.

M3-S10-T3 acceptance (1 epoch on 1,000 questions)::

    python scripts/train_indexer.py --name smoke-1000 --epochs 1 --max-questions 1000 --eval-every 0 --no-eval

Full training (3 epochs, fast evaluation every 200 steps if the 51 dev hidden states exist)::

    python scripts/train_indexer.py --name indexer-p3l2 --eval-every 200

Training v2 (contexts from cached train hidden states, dev1 with w32k hidden states, plateau N = 3).
v2 training paths must be chosen explicitly: the full ``train-p4t-luna-full-puntuale`` run
lacks a jsonl so far, and ``pil-*`` runs are excluded (docs/09, decision 8)::

    python scripts/train_indexer.py --name v2-dev1 \\
        --v2-questions data/synth-v2/train-p4t-luna-full-puntuale/<file>.jsonl \\
        --valid-train data/synth-v2/train-p4-valida-<run>/valide.jsonl \\
        --bases data/synth-v2/basi.json --base-regimes tipica difficile --alt-fraction 0.3333 \\
        --tok-cross --hidden-train data/hidden/train-L12-w32k \\
        --dev data/synth-v2/dev-p4-luna-dev1/dev1-valide-singolo-salto.jsonl \\
        --hidden-dev data/hidden/qwen3.5-0.8b-L12-w32k \\
        --cache-dev-questions data/hidden/domande-p4-dev1.pt \\
        --eval-every 200 --stop-plateau 3 --plateau-delta 0.5 --eval-metric A

(``--eval-metric A``: ``best.pt`` and plateau are decided on block A while block B is
reported; alternatives are ``total``, ``B``, or ``mean``.)

CPU-only checks (disjointness + dataset stats, no GPU, no backbone)::

    python scripts/train_indexer.py --checks-only

Resume: ``--resume runs/<date>-<name>`` (or ``latest.pt`` / legacy ``ultimo.pt``); writes
into the same directory. Launch in foreground or detached (``scripts/launch_detached.ps1``).

All newly added flags default to the previous behavior (no flags = identical run).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

DEV_QUESTIONS = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
_COPY_NAME = "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
COPY_L12 = (
    ROOT / "resources" / "truncated" / _COPY_NAME
    if (ROOT / "resources" / "truncated" / _COPY_NAME).is_file()
    else ROOT / "resources" / "troncati" / _COPY_NAME
)
HIDDEN_DIR = ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12"
MEMORY_FRACTION = 0.9  # without a cap WDDM spills VRAM to RAM: "no OOM" would be meaningless
BASE_REGIMES = ("tipica", "difficile")  # "grande" (entire split) excluded: makes all docs neighbors
EVAL_METRICS = ("total", "A", "B", "mean")


def strata_processes() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", default="indexer-p3l2", help="runs/<date>-<name>/")
    p.add_argument(
        "--questions", nargs="*", default=None, help="training jsonl files (default: p3l2 blocks)"
    )
    p.add_argument(
        "--dev", default=str(DEV_QUESTIONS), help="dev questions (disjointness and evaluation)"
    )
    p.add_argument(
        "--max-contexts", type=int, default=None, help="contexts per epoch (shuffled order)"
    )
    p.add_argument(
        "--max-questions", type=int, default=None, help="FIXED subset: first N questions"
    )
    p.add_argument("--epochs", type=int, default=None, help="default cfg.train.epochs")
    p.add_argument("--batch-contexts", type=int, default=4)
    p.add_argument("--tau", type=float, default=1.0, help="InfoNCE temperature (provisional)")
    p.add_argument("--lr", type=float, default=None, help="default cfg.train.lr")
    p.add_argument("--lambda-tok", type=float, default=1.0, help="listwise token CE (0 = off)")
    p.add_argument("--tau-tok", type=float, default=0.2)
    p.add_argument(
        "--context-tokens", type=int, default=None, help="crop length (default cfg: 8192)"
    )
    p.add_argument(
        "--tok-cross", action="store_true", help="include other batch contexts in token CE denominator"
    )
    p.add_argument(
        "--cross-topk", type=int, default=1, help="negative peaks per other context in batch"
    )
    p.add_argument(
        "--lambda-kl", type=float, default=0.0, help="0 = InfoNCE only (no teacher labels)"
    )
    p.add_argument("--checkpoint-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=200, help="0 = final evaluation only")
    p.add_argument("--no-eval", action="store_true", help="skip fast evaluation")
    p.add_argument("--max-steps", type=int, default=None, help="stop after N steps (tests)")
    p.add_argument("--resume", default=None, help="latest.pt (or legacy ultimo.pt) or run directory")
    p.add_argument(
        "--init-head",
        default=None,
        help="checkpoint to copy ONLY head weights from (warm start: optimizer, step, and "
        "scheduler reset to zero); incompatible with --resume",
    )
    p.add_argument("--copy", default=str(COPY_L12), help="truncated backbone copy")
    p.add_argument(
        "--hidden-dev",
        "--hidden-dir",
        dest="hidden_dev",
        default=str(HIDDEN_DIR),
        help="hidden-state directory for fast eval (dev); --hidden-dir is the legacy alias",
    )
    p.add_argument(
        "--cache-dev-questions",
        default=None,
        help="torch cache for dev questions (default: <hidden-dev>/questions.pt or domande.pt)",
    )
    p.add_argument(
        "--hidden-train",
        default=None,
        help="cached hidden states for training contexts (e.g. data/hidden/train-L12-w32k): "
        "backbone skips encoding contexts and runs only on questions",
    )
    p.add_argument(
        "--v2-questions",
        nargs="+",
        default=None,
        help="v2 training jsonl files (p4t); mixed with p3 blocks at --p3-reuse-share",
    )
    p.add_argument(
        "--valid-train",
        default=None,
        help="quality validation jsonl (validate_v2) keyed by qid: filters v2 questions",
    )
    p.add_argument(
        "--p3-reuse-share",
        type=float,
        default=0.15,
        help="share of legacy p3 questions in v2 training (with --v2-questions)",
    )
    p.add_argument(
        "--bases", default=None, help="data/synth-v2/basi.json: batch documents from the same base"
    )
    p.add_argument(
        "--base-regimes",
        nargs="+",
        default=None,
        choices=BASE_REGIMES,
        help="base regimes to include (default: all)",
    )
    p.add_argument(
        "--alt-fraction",
        type=float,
        default=0.0,
        help="probability of using the translated question (question_alt) as query",
    )
    p.add_argument(
        "--include-multihop", action="store_true", help="include multihop2 questions (default: no)"
    )
    p.add_argument(
        "--stop-plateau",
        type=int,
        default=0,
        help="N: stop if latest eval fails to exceed best of previous N evals by "
        "--plateau-delta points (0 = off)",
    )
    p.add_argument(
        "--plateau-delta", type=float, default=0.5, help="recall@2K percentage points"
    )
    p.add_argument(
        "--eval-metric",
        default="total",
        choices=EVAL_METRICS,
        help="metric for plateau and best.pt: total, block A, block B, or mean of blocks",
    )
    p.add_argument("--attn", default="sdpa")
    p.add_argument(
        "--no-grad-checkpoint", action="store_true", help="disable torch.utils.checkpoint"
    )
    p.add_argument("--checks-only", action="store_true", help="CPU only: disjointness + stats")
    p.add_argument(
        "--ignore-busy-gpu", action="store_true", help="do not abort if GPU memory is in use"
    )
    return p


def _v2_kwargs(a, bases) -> dict:
    """``make_dataset`` arguments introduced by v2: only include non-default values."""
    kw: dict = {}
    if a.alt_fraction:
        kw["alt_fraction"] = a.alt_fraction
    if bases is not None:
        kw["bases"] = bases
    if a.include_multihop:
        kw["include_multihop"] = True
    return kw


def load_data(cfg, a):
    """Build training dataset after verifying train/dev/test disjointness on real data.

    Returns ``(dataset, dev_questions, stats)``; stats (empty without v2 flags) are stored
    in ``meta.json``. Without v2 flags, builds the dataset identically to v1.
    """
    from cr.train import data as D

    if a.v2_questions:
        return load_v2_data(cfg, a, D)
    base = D.default_train_paths()
    paths = [Path(x) for x in a.questions] if a.questions else [x for x in base if x.is_file()]
    missing = [x for x in (a.questions or base) if not Path(x).is_file()]
    if missing:
        print(f"[data] missing question files (ignored): {[str(m) for m in missing]}")
    if not paths:
        raise SystemExit("no training question files found")
    ds_all = D.load_questions(paths, "train")
    dev = D.read_jsonl(a.dev)
    splits = D.document_splits()
    test = [{"doc_id": d} for d, s in splits.items() if s == "test"]
    sets = D.verify_disjointness({"train": ds_all, "dev": dev, "test": test})
    print(
        f"[data] disjointness OK: {len(sets['train'])} train docs, "
        f"{len(sets['dev'])} dev, {len(sets['test'])} test; {len(ds_all)} train questions"
    )
    bases = D.load_bases(a.bases, split="train", regimes=a.base_regimes) if a.bases else None
    kw = _v2_kwargs(a, bases)
    ds = D.make_dataset(
        cfg,
        paths=paths,
        question_limit=a.max_questions,
        context_tokens=a.context_tokens,
        **kw,
    )
    stat = {}
    if bases is not None:
        stat["bases"] = {"file": str(a.bases), "regimes": a.base_regimes, "n_bases": len(bases)}
        stat["same_base_batch_share"] = D.same_base_share(
            ds.batches(0, a.batch_contexts), bases
        )
    return ds, dev, stat


def load_v2_data(cfg, a, D):
    """Train v2: v2 questions + p3 share, in-base duplicate filtering, same-base batches.

    Filtered questions enter ``make_dataset(questions=...)``. Train/dev/test disjointness
    is verified on the exact training questions (v2 + p3 after filtering).
    """
    v2_paths = [Path(x) for x in a.v2_questions]
    missing = [str(x) for x in v2_paths if not x.is_file()]
    if missing:
        raise SystemExit(f"missing --v2-questions files: {missing}")
    dev = D.read_jsonl(a.dev)
    questions, st_v2 = D.read_v2_questions(
        v2_paths,
        valid_path=a.valid_train,  # validate_v2 jsonl path (or None: no filter)
        p3_paths=D.default_train_paths(),
        p3_share=a.p3_reuse_share,
        seed=cfg.train.seed,
    )
    stat: dict = {
        "v2_questions": st_v2,
        "p3_reuse_share": a.p3_reuse_share,
        "valid_train": str(a.valid_train) if a.valid_train else None,
        "alt_fraction": a.alt_fraction,
        "include_multihop": a.include_multihop,
    }
    bases = None
    if a.bases:
        bases = D.load_bases(a.bases, split="train", regimes=a.base_regimes)
        questions, st_dup = D.filter_in_base_duplicates(questions, bases, extracted=None)
        stat["in_base_duplicates"] = st_dup
        stat["bases"] = {"file": str(a.bases), "regimes": a.base_regimes, "n_bases": len(bases)}
    stat["train_questions"] = len(questions)
    splits = D.document_splits()
    test = [{"doc_id": d} for d, s in splits.items() if s == "test"]
    sets = D.verify_disjointness({"train": questions, "dev": dev, "test": test})
    print(
        f"[data] v2 disjointness OK: {len(sets['train'])} train docs, "
        f"{len(questions)} training questions (v2 + p3 share)"
    )
    ds = D.make_dataset(
        cfg,
        questions=questions,
        question_limit=a.max_questions,
        context_tokens=a.context_tokens,
        **_v2_kwargs(a, bases),
    )
    if bases is not None:
        stat["same_base_batch_share"] = D.same_base_share(
            ds.batches(0, a.batch_contexts), bases
        )
    print("[data] v2 stats:", json.dumps(stat, ensure_ascii=False, default=str))
    return ds, dev, stat


def _print_with_progress():
    """Progress bar (tqdm) with log lines above: returns ``(printer, close_fn)``.

    ``[train] step i/N ...`` lines update the bar (loss, acc, ex/s, ETA) and print
    one line every 10 steps; all other lines (eval, checkpoint, warnings) print directly.
    """
    import re

    from tqdm import tqdm

    line_re = re.compile(
        r"\[train\] step (\d+)/(\d+) loss ([-\d.e]+|None) acc ([-\d.e]+|None) .*? ([\d.]+) ex/s"
    )
    state: dict = {"bar": None}

    def printer(text: str) -> None:
        m = line_re.search(text)
        if not m:
            tqdm.write(text)
            return
        step, total = int(m[1]), int(m[2])
        if state["bar"] is None:
            state["bar"] = tqdm(total=total, initial=step - 1, unit="step", dynamic_ncols=True)
        bar = state["bar"]
        bar.update(step - bar.n)
        loss_str = f"{float(m[3]):.3f}" if m[3] != "None" else "None"
        acc_str = f"{float(m[4]):.2f}" if m[4] != "None" else "None"
        bar.set_postfix(loss=loss_str, acc=acc_str, ex_s=m[5])
        if step % 10 == 0:
            tqdm.write(text)

    def close() -> None:
        if state["bar"] is not None:
            state["bar"].close()

    return printer, close


def main(argv: list[str] | None = None) -> int:
    p = parser()
    a = p.parse_args(argv)
    if a.stop_plateau and (a.no_eval or a.eval_every <= 0):
        p.error("--stop-plateau requires mid-run evaluation: omit --no-eval and set --eval-every > 0")

    import cr

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    ds, dev, stat_v2 = load_data(cfg, a)
    st = ds.stats(0)
    print("[data] epoch 0 stats:", json.dumps(st, ensure_ascii=False))
    if a.checks_only:
        return 0

    from cr.gpu_guard import gpu_memory_used_mib, reject_if_strata_active

    found = strata_processes()
    if found:
        print("Strata/llama-server running: no GPU jobs allowed.\n" + "\n".join(found))
        return 3
    reject_if_strata_active("train_indexer.py")
    used = gpu_memory_used_mib()
    if used is not None and used > 4096 and not a.ignore_busy_gpu:
        print(f"GPU in use by another job ({used} MiB): aborting (--ignore-busy-gpu to override).")
        return 4

    import torch

    from cr.indexer.head import IndexerHead
    from cr.model.backbone import Backbone
    from cr.train import fast_eval as E
    from cr.train import loop as LP

    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    torch.manual_seed(cfg.train.seed)
    bb = Backbone.from_copy(a.copy, device="cuda", attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"WARNING: attn_implementation={impl}, requested {a.attn}", file=sys.stderr)
        return 5
    head = IndexerHead.from_config(cfg).to("cuda")
    if a.init_head:
        if a.resume:
            raise SystemExit("--init-head and --resume are mutually exclusive")
        _ck = LP.load_checkpoint(a.init_head, map_location="cuda")
        head.load_state_dict(_ck.get("head", _ck))
        print(f"[model] loaded head weights from {a.init_head} (warm start)")
    n_par = sum(p.numel() for p in head.parameters())
    print(f"[model] backbone L={bb.L} attn={impl}; head {n_par:,} params")

    evaluation = None
    if not a.no_eval:
        ev = LP.FastEvalSpec(a.hidden_dev, dev, {}, tokenizer=ds.tokenizer)
        ok, why = ev.available()
        if ok:
            if a.cache_dev_questions:
                cache = Path(a.cache_dev_questions)
            else:
                cache = Path(a.hidden_dev) / "questions.pt"
                if not cache.is_file() and (Path(a.hidden_dev) / "domande.pt").is_file():
                    cache = Path(a.hidden_dev) / "domande.pt"
            ev.question_hidden = E.cached_questions(cache, dev) or E.encode_dev_questions(
                bb, ds.tokenizer, dev, cache=cache
            )
            print(f"[eval] dev questions: {len(ev.question_hidden)} from {cache}")
            evaluation = ev
        else:
            print(f"[eval] fast evaluation skipped: {why}")

    op = LP.TrainOptions(
        epochs=a.epochs,
        batch_contexts=a.batch_contexts,
        max_contexts=a.max_contexts,
        max_steps=a.max_steps,
        lr=a.lr,
        tau=a.tau,
        lambda_kl=a.lambda_kl,
        lambda_tok=a.lambda_tok,
        tau_tok=a.tau_tok,
        tok_cross=a.tok_cross,
        n_cross_topk=a.cross_topk,
        checkpoint_every=a.checkpoint_every,
        eval_every=a.eval_every,
        grad_checkpoint=not a.no_grad_checkpoint,
        hidden_train_dir=a.hidden_train,
        stop_plateau=a.stop_plateau,
        plateau_delta=a.plateau_delta,
        eval_metric=a.eval_metric,
    )
    printer, close_bar = _print_with_progress()
    try:
        res = LP.train(
            cfg,
            ds,
            head,
            backbone=bb,
            options=op,
            name=a.name,
            resume=a.resume,
            evaluation=evaluation,
            printer=printer,
            extra_meta=stat_v2 or None,
        )
    finally:
        close_bar()
    print("\n== summary ==")
    print(
        json.dumps(
            {
                "run_dir": str(res.run_dir),
                "steps": res.steps,
                "epoch_reached": res.epoch,
                "stop_reason": res.stop_reason,
                "questions": res.n_questions,
                "contexts": res.n_contexts,
                "context_tokens": res.n_tokens,
                "seconds": round(res.seconds, 1),
                "examples_per_s": round(res.examples_per_s, 2),
                "peak_vram_mib": round(res.peak_vram_mib) if res.peak_vram_mib else None,
                "final_loss": res.final_loss,
                "steps_skipped": res.n_skipped,
                "last_checkpoint": str(res.last_checkpoint),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
