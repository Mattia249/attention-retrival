"""Final system (head + document BM25 prior + block BM25, RRF) on dev: quality and latency.

Writes to ``runs/2026-11-26-<name>/``:
  per_question.jsonl  one row per question, systems ``rrf_prior`` and ``head_prior``,
                      same format as ``diagnose_indexer`` and ``baseline_rag``
  timings.json        indexing (head keys, BM25 indexes) and per-query latency (p50/p95 by stage,
                      end-to-end with real backbone forward over the full corpus, no routing)

Usage (GPU free, high priority):
  .venv/Scripts/python.exe -X utf8 scripts/final_system.py --name final-system-p2r1 \\
      [--questions <jsonl>] [--checkpoint runs/2026-11-25-indexer-32k/ultimo.pt] [--lam 0.5] [--latency-n 220]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import statistics as stt
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

BUDGETS = (1024, 2048, 4096, 8192, 12288)


def _process_priority() -> str:
    """Elevate current process priority to HIGH (Windows) and return the observed class."""
    if os.name != "nt":
        return "not measured (non-Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00000080)  # HIGH_PRIORITY_CLASS
        observed = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"not measured ({type(e).__name__})"
    if observed == 0:
        return "unread"
    if observed == 0x00000080:
        return "high"
    if observed == 0x00000020:
        return "normal"
    return f"other ({observed:#x})"


class DocBM25:
    """Whole-document BM25 inverted index over extracted texts (prior)."""

    TOK = re.compile(r"\w+", re.U)

    def __init__(self, directory: Path, doc_ids=None):
        self.post: dict[str, dict[str, int]] = collections.defaultdict(dict)
        self.L: dict[str, int] = {}
        for d in sorted(os.listdir(directory) if doc_ids is None else set(doc_ids)):
            p = directory / d / "text.txt"
            if not p.is_file():
                if doc_ids is not None:
                    raise FileNotFoundError(p)
                continue
            c = collections.Counter(self.TOK.findall(p.read_text("utf-8", errors="ignore").lower()))
            self.L[d] = sum(c.values())
            for w, f in c.items():
                self.post[w][d] = f
        self.docs = sorted(self.L)
        self.pos = {d: i for i, d in enumerate(self.docs)}
        self.avg = sum(self.L.values()) / len(self.L)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}

    def scores(self, question: str) -> np.ndarray:
        sc = np.zeros(len(self.docs))
        for w in set(self.TOK.findall(question.lower())):
            p = self.post.get(w)
            if not p:
                continue
            for d, f in p.items():
                sc[self.pos[d]] += self.idf[w] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * self.L[d] / self.avg))
        return sc


def log_softmax_prior(s: np.ndarray) -> np.ndarray:
    """Standard-deviation scaled log-softmax document prior."""
    z = s / (s.std() + 1e-9)
    return z - (np.log(np.exp(z - z.max()).sum()) + z.max())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", default=str(ROOT / "runs/2026-11-25-indexer-32k/ultimo.pt"))
    p.add_argument("--hidden-dir", default=str(ROOT / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument(
        "--questions", default=str(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--latency-n", type=int, default=220)
    p.add_argument("--warmup", type=int, default=20)
    a = p.parse_args(argv)
    priority = _process_priority()
    print("process priority:", priority, flush=True)
    if priority != "high":
        print("WARNING: timing under non-high priority. OBSERVED: " + priority.upper(), flush=True)

    import torch
    from transformers import AutoTokenizer

    import cr
    from cr.gpu_guard import reject_if_strata_active
    from cr.indexer.head import IndexerHead
    from cr.model.backbone import Backbone
    from cr.train import data as D
    from cr.train import fast_eval as E
    from diagnose_indexer import rrf

    reject_if_strata_active("final_system")
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    dev = "cuda"

    def sync():
        torch.cuda.synchronize()

    questions = D.read_jsonl(a.questions)
    doc_ids = sorted({q["doc_id"] for q in questions})
    corpus = E.DevCorpus.load(a.hidden_dir, doc_ids)
    lim = corpus.bounds
    n_tok = int(lim[-1])
    hq = E.cached_questions(Path(a.hidden_dir) / "domande.pt", questions)
    if hq is None:
        raise SystemExit("Question cache missing: run cr.train.fast_eval first")
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    timings: dict = {"corpus_tokens": n_tok, "n_docs": len(doc_ids), "indexing_s": {}}

    # ---- indexing (once per corpus) -------------------------------------------------------------
    sync()
    t = time.perf_counter()
    keys = E.compute_keys(head, corpus, dev)
    sync()
    timings["indexing_s"]["head_keys_from_hidden"] = round(time.perf_counter() - t, 2)
    valid = torch.from_numpy(~corpus.excluded).to(dev)
    lo, hi = E.smoothing_indices(lim, 15, dev)
    t = time.perf_counter()
    index = E.BM25Index(corpus, E.block_pieces(corpus))
    timings["indexing_s"]["block_bm25_index"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    bmdoc = DocBM25(ROOT / "data" / "extracted")
    timings["indexing_s"]["doc_bm25_index"] = round(time.perf_counter() - t, 2)
    timings["n_docs_bm25"] = len(bmdoc.docs)
    pos_dev = np.array([bmdoc.pos[d] for d in doc_ids])
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)

    def prior_per_token(question: str):
        lp = log_softmax_prior(bmdoc.scores(question))
        return torch.tensor(lp[pos_dev], dtype=torch.float32, device=dev)[dtok]

    def head_score(qq, ww):
        sc = E.token_scores(head, qq, ww, keys)
        return E.smooth_scores(sc, valid, lo, hi)

    # ---- quality pass (cached question hidden states) -------------------------------------------
    rows: dict[str, list[dict]] = {"rrf_prior": [], "head_prior": []}
    with torch.no_grad():
        for q in questions:
            h, ini = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            sm = head_score(qq[ini:].float(), ww[ini:].float())
            sig = float(sm[valid].std())
            smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * prior_per_token(q["question"]))
            fh = E.pick_windows(smp, lim, 96, 150)
            lang = q.get("language") or q.get("lingua")
            fb = index.windows(q["question"], lang, 400)
            di = doc_ids.index(q["doc_id"])
            for name, wlist in (("head_prior", fh), ("rrf_prior", rrf([fh, fb]))):
                r = E._base(q, name)
                r.update(E._metrics_row(wlist, corpus, q, list(BUDGETS), 2048))
                r["doc_len"] = int(lim[di + 1] - lim[di])
                r["rel_pos"] = q["answer_char_spans"][0][0] / max(1, len(corpus.texts[q["doc_id"]]))
                rows[name].append(r)
    for name, rs in rows.items():
        print(
            name,
            {f"@{E._budget_name(b)}": round(float(np.mean([r[f"recall@{E._budget_name(b)}"] for r in rs])), 4) for b in BUDGETS},
            flush=True,
        )

    # ---- latency pass (real backbone forward, full corpus, no routing) --------------------------
    tok_ = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.from_copy(
        str(ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"),
        device=dev,
        attn_impl="sdpa",
    )
    sample = questions[:: max(1, len(questions) // a.latency_n)][: a.latency_n]
    timings_ms: dict[str, list[float]] = collections.defaultdict(list)

    def run_one(q, record: bool):
        t0 = time.perf_counter()
        ids, ini = D.encode_question(tok_, q["question"], D.QUERY_TEMPLATE, D.MAX_QUERY_TOKENS)
        t1 = time.perf_counter()
        x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(dev)
        h = bb.encode(x)[0]
        sync()
        t2 = time.perf_counter()
        qq, ww = head.queries(h.to(dt))
        qq, ww = qq[ini:].float(), ww[ini:].float()
        pr = prior_per_token(q["question"])
        sync()
        t3 = time.perf_counter()
        sm = head_score(qq, ww)
        sig = float(sm[valid].std())
        smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * pr)
        fh = E.pick_windows(smp, lim, 96, 150)
        sync()
        t4 = time.perf_counter()
        lang = q.get("language") or q.get("lingua")
        fb = index.windows(q["question"], lang, 400)
        rrf([fh, fb])
        t5 = time.perf_counter()
        if record:
            for k, v in (
                ("1 query tokenization", t1 - t0),
                ("2 query backbone forward (12 layers)", t2 - t1),
                ("3 head.queries + doc BM25 + prior", t3 - t2),
                ("4 full-corpus scoring + smoothing + peaks", t4 - t3),
                ("5 block BM25 + RRF", t5 - t4),
                ("TOTAL end-to-end", t5 - t0),
            ):
                timings_ms[k].append(v * 1e3)

    with torch.no_grad():
        for q in sample[: a.warmup]:
            run_one(q, False)
        for q in sample:
            run_one(q, True)
    timings["query_ms"] = {
        k: {"p50": round(stt.median(v), 1), "p95": round(sorted(v)[int(0.95 * len(v)) - 1], 1)}
        for k, v in timings_ms.items()
    }
    timings["n_latency_questions"] = len(sample)
    timings["process_priority"] = priority
    timings["note"] = (
        f"GPU RTX 3090, process priority {priority} (observed), fp16 keys, "
        "no routing (full corpus)"
    )

    out = ROOT / "runs" / f"2026-11-26-{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rs in rows.values():
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(timings, ensure_ascii=False, indent=1))
    print("record:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
