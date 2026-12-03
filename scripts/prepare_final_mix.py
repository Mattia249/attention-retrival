"""Build the definitive multi-source training mix, OOD validation canary, and 4B teacher scores.

Stages (all resumable and strictly decontaminated):
  1. ``--stage canary``:
     Creates ``data/training_colbert/ood_canary.json`` containing 3 real, unseen OOD dev sets:
       - ``mldr_it_dev`` (Shitao/MLDR Italian long-doc dev, 200 queries + full dev doc pool)
       - ``mldr_en_dev`` (Shitao/MLDR English long-doc dev, 200 queries + full dev doc pool)
       - ``tatqa_dev``   (next-tat/TAT-QA real financial reports + tables dev, 274 docs, 500 queries)
  2. ``--stage build``:
     Assembles ``data/training_colbert/mix_definitivo_candidates.jsonl`` (~30K queries, 8 passages/q):
       - Internal ``p4t_valide`` short windows (11,662 queries, 3 same_doc + 4 cross_doc hard negs)
       - Internal ``p4t_valide`` LONG windows (2,000 queries, ~1,200-1,450 tok windows, ``long_window=True``)
       - Public ``TAT-QA train`` real financial tables + narrative (3,000 queries, BM25 hard negs)
       - Public ``LightOn MLDR`` IT + EN LONG windows (~2,500-2,900 queries, ``long_window=True``)
       - Public ``LightOn`` anchors IT + EN: ``fiqa`` (4K), ``fever`` (3K), ``squadv2`` (3K), ``miracl_en`` (1K)
     Strictly decontaminated against internal ``dev``, OOD canary sets, and ALL external benchmarks
     (``privacy_qa``, ``contractnli``, ``qasper``, ``maud``, ``cuad``, ``financebench``).
     Never reads sealed internal ``test`` (internal train leakage already guarded via ``documents.csv``).
  3. ``--stage score4b``:
     Scores every ``(query, 8 passages)`` with ``Qwen/Qwen3-Reranker-4B`` (Apache 2.0) using our
     Triton + CUTLASS Split Cascade reranker -> ``data/training_colbert/mix_definitivo_distill.jsonl``.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT_DIR = ROOT / "data" / "training_colbert"
_WS_RE = re.compile(r"\s+")
_TOK_RE = re.compile(r"[0-9A-Za-zÀ-ÿ_]{2,}")


def _norm_text(s: str) -> str:
    return _WS_RE.sub(" ", s.lower()).strip()


def _shingle_hashes(text: str, win: int = 80, step: int = 160, max_shingles: int = 40) -> list[bytes]:
    norm = _norm_text(text)
    n = len(norm)
    if n < win:
        return [hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest()] if n >= 24 else []
    out: list[bytes] = []
    # Adaptive stride so huge docs still contribute uniform coverage
    stride = max(step, (n - win) // max(1, max_shingles - 1))
    for i in range(0, n - win + 1, stride):
        out.append(hashlib.blake2b(norm[i : i + win].encode("utf-8"), digest_size=8).digest())
        if len(out) >= max_shingles:
            break
    return out


def _q_hash(q: str) -> bytes:
    return hashlib.blake2b(_norm_text(q).encode("utf-8"), digest_size=8).digest()


def _format_tatqa_doc(doc_obj: dict[str, Any], idx: int) -> str:
    """Format a TAT-QA financial report cleanly as Markdown table + narrative paragraphs."""
    parts: list[str] = [f"[Doc: Financial Report {idx}]"]
    tbl = (doc_obj.get("table") or {}).get("table") or []
    if tbl:
        parts.append("[Table]")
        for r_i, row in enumerate(tbl):
            cells = [_WS_RE.sub(" ", str(c)).strip() for c in row]
            parts.append("| " + " | ".join(cells) + " |")
            if r_i == 0:
                parts.append("| " + " | ".join(["---"] * len(cells)) + " |")
    paras = sorted(doc_obj.get("paragraphs") or [], key=lambda p: int(p.get("order", 0)))
    if paras:
        parts.append("[Notes]")
        for p in paras:
            t = _WS_RE.sub(" ", str(p.get("text", ""))).strip()
            if t:
                parts.append(t)
    return "\n".join(parts)


def _best_lexical_window(query: str, text: str, max_chars: int = 5000, step: int = 900) -> str:
    """Extract a ``max_chars`` window from a long document maximizing query-term overlap."""
    if len(text) <= max_chars:
        return text
    q_toks = set(_TOK_RE.findall(query.lower()))
    if not q_toks:
        return text[:max_chars]
    best_s = 0
    best_sc = -1
    n = len(text)
    for start in range(0, max(1, n - max_chars + 1), step):
        seg = text[start : start + max_chars].lower()
        sc = sum(1 for t in q_toks if t in seg)
        if sc > best_sc:
            best_sc = sc
            best_s = start
            if best_sc == len(q_toks):
                break
    # Also check tail window
    tail_s = max(0, n - max_chars)
    if tail_s != best_s:
        seg = text[tail_s:].lower()
        sc = sum(1 for t in q_toks if t in seg)
        if sc > best_sc:
            best_s = tail_s
    # Snap cleanly to whitespace
    if best_s > 0:
        ws = text.find(" ", best_s, min(n, best_s + 60))
        if ws > best_s:
            best_s = ws + 1
    end = min(n, best_s + max_chars)
    if end < n:
        we = text.rfind(" ", max(best_s, end - 60), end)
        if we > best_s:
            end = we
    return text[best_s:end]


class _SimpleBM25:
    """Lightweight BM25 over a small corpus (e.g. 2,207 TAT-QA train reports) for hard negative mining."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.n_docs = len(docs)
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_lens = np.zeros(self.n_docs, dtype=np.float32)
        for di, txt in enumerate(docs):
            toks = _TOK_RE.findall(txt.lower())
            self.doc_lens[di] = float(len(toks))
            tf = Counter(toks)
            for term, cnt in tf.items():
                self.postings.setdefault(term, []).append((di, cnt))
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs > 0 else 1.0
        self.idf = {
            t: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for t, plist in self.postings.items()
        }

    def top_k(self, query: str, k: int = 12, exclude_idx: int = -1) -> list[int]:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(_TOK_RE.findall(query.lower())):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for di, tf in plist:
                dl = self.doc_lens[di]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
                scores[di] += idf * (tf * (self.k1 + 1.0)) / denom
        if 0 <= exclude_idx < self.n_docs:
            scores[exclude_idx] = -1e9
        kk = min(k, self.n_docs)
        top = np.argpartition(-scores, kk - 1)[:kk]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [int(i) for i in top.tolist() if int(i) != exclude_idx]


# ---------------------------------------------------------------------------
# Stage 1: Build OOD Validation Canary (mldr_it_dev + mldr_en_dev + tatqa_dev)
# ---------------------------------------------------------------------------


def stage_canary(out_dir: Path, *, tatqa_dev_queries: int = 500, seed: int = 42) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    canary: dict[str, Any] = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "sets": {}}

    # 1) MLDR IT & EN dev (real long documents)
    for lang in ("it", "en"):
        p = hf_hub_download("Shitao/MLDR", f"mldr-v1.0-{lang}/dev.jsonl.gz", repo_type="dataset")
        docs_map: dict[str, str] = {}
        queries_list: list[dict[str, Any]] = []
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pos_ids: list[str] = []
                neg_ids: list[str] = []
                for pp in r.get("positive_passages") or []:
                    did = str(pp["docid"])
                    if did not in docs_map:
                        docs_map[did] = pp["text"]
                    pos_ids.append(did)
                for np_p in r.get("negative_passages") or []:
                    did = str(np_p["docid"])
                    if did not in docs_map:
                        docs_map[did] = np_p["text"]
                    neg_ids.append(did)
                if pos_ids:
                    queries_list.append(
                        {
                            "qid": str(r["query_id"]),
                            "query": r["query"].strip(),
                            "pos_doc_ids": pos_ids,
                            "hard_neg_doc_ids": neg_ids,
                        }
                    )
        canary["sets"][f"mldr_{lang}_dev"] = {
            "lang": lang,
            "kind": "long_doc",
            "n_docs": len(docs_map),
            "n_queries": len(queries_list),
            "docs": docs_map,
            "queries": queries_list,
        }
        print(
            f"[CANARY] mldr_{lang}_dev: {len(queries_list)} queries across {len(docs_map)} unique long docs",
            flush=True,
        )

    # 2) TAT-QA dev (real financial reports with Markdown tables + narrative paragraphs)
    p_tat = hf_hub_download("next-tat/TAT-QA", "tatqa_dataset_dev.json", repo_type="dataset")
    tat_raw = json.loads(Path(p_tat).read_text(encoding="utf-8"))
    tat_docs: dict[str, str] = {}
    q_by_from: dict[str, list[dict[str, Any]]] = {"table": [], "table-text": [], "text": []}
    for i, doc_obj in enumerate(tat_raw):
        did = f"tatqa_dev_{i:04d}"
        tat_docs[did] = _format_tatqa_doc(doc_obj, i)
        for q_obj in doc_obj.get("questions") or []:
            af = str(q_obj.get("answer_from", "text")).lower()
            bucket = af if af in q_by_from else "text"
            q_by_from[bucket].append(
                {
                    "qid": str(q_obj["uid"]),
                    "query": str(q_obj["question"]).strip(),
                    "pos_doc_ids": [did],
                    "answer_from": bucket,
                }
            )
    rng = random.Random(seed)
    for lst in q_by_from.values():
        rng.shuffle(lst)
    # Stratified balanced selection (~200 table, ~150 table-text, ~150 text)
    n_tbl = min(len(q_by_from["table"]), int(tatqa_dev_queries * 0.42))
    n_tt = min(len(q_by_from["table-text"]), int(tatqa_dev_queries * 0.30))
    n_txt = min(len(q_by_from["text"]), tatqa_dev_queries - n_tbl - n_tt)
    tat_queries = q_by_from["table"][:n_tbl] + q_by_from["table-text"][:n_tt] + q_by_from["text"][:n_txt]
    canary["sets"]["tatqa_dev"] = {
        "lang": "en",
        "kind": "financial_table",
        "n_docs": len(tat_docs),
        "n_queries": len(tat_queries),
        "docs": tat_docs,
        "queries": tat_queries,
    }
    print(
        f"[CANARY] tatqa_dev: {len(tat_queries)} queries (table={n_tbl}, table-text={n_tt}, text={n_txt}) "
        f"across {len(tat_docs)} financial reports",
        flush=True,
    )

    out_path = out_dir / "ood_canary.json"
    out_path.write_text(json.dumps(canary, ensure_ascii=False), encoding="utf-8")
    print(f"[CANARY] Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return canary


# ---------------------------------------------------------------------------
# Stage 2: Decontaminated Multi-Source Training Mix
# ---------------------------------------------------------------------------


def _build_decontam_sets(out_dir: Path) -> tuple[set[bytes], set[bytes], dict[str, int]]:
    """Build exact query-hash and text-shingle sets for dev, OOD canary, and ALL external benchmarks.

    Never reads sealed internal ``test`` documents (internal train docs are already strictly split
    disjoint from ``dev`` and ``test`` via ``verify_zero_leakage`` on ``documents.csv``).
    """
    from cr.train.colbert_distill import load_split_registry

    q_hashes: set[bytes] = set()
    t_shingles: set[bytes] = set()
    counts: dict[str, int] = {}

    # 1) Internal dev (51 docs + dev1 queries)
    reg = load_split_registry(ROOT / "data" / "splits" / "documents.csv")
    extracted_dir = ROOT / "data" / "extracted"
    dev_docs = [d for d, r in reg.items() if r.get("split") == "dev"]
    for d in dev_docs:
        tp = extracted_dir / d / "text.txt"
        if tp.is_file():
            t_shingles.update(_shingle_hashes(tp.read_text(encoding="utf-8", errors="ignore")))
    for qf in (
        ROOT / "data" / "synth-v2" / "dev1-p4t-luna-puntuale.jsonl",
        ROOT / "data" / "synth-v2" / "dev1-p4t-luna-tabella.jsonl",
    ):
        if qf.is_file():
            for line in qf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("question"):
                        q_hashes.add(_q_hash(r["question"]))
    counts["internal_dev_docs"] = len(dev_docs)

    # 2) All external benchmarks (privacy_qa, contractnli, qasper, maud, cuad, financebench)
    ext_root = ROOT / "data" / "esterno-preparato"
    ext_n_docs = 0
    ext_n_qs = 0
    for src in ("privacy_qa", "contractnli", "qasper", "maud", "cuad", "financebench"):
        sd = ext_root / src
        if not sd.is_dir():
            continue
        dq = sd / "domande.jsonl"
        if dq.is_file():
            for line in dq.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    qtxt = r.get("question") or r.get("domanda") or ""
                    if qtxt:
                        q_hashes.add(_q_hash(qtxt))
                        ext_n_qs += 1
        ed = sd / "estratti"
        if ed.is_dir():
            for txt_p in ed.glob("*/text.txt"):
                t_shingles.update(_shingle_hashes(txt_p.read_text(encoding="utf-8", errors="ignore")))
                ext_n_docs += 1
    counts["external_docs"] = ext_n_docs
    counts["external_queries"] = ext_n_qs

    # 3) OOD Canary dev sets
    canary_p = out_dir / "ood_canary.json"
    if canary_p.is_file():
        can = json.loads(canary_p.read_text(encoding="utf-8"))
        c_docs, c_qs = 0, 0
        for sdata in can.get("sets", {}).values():
            for dtxt in sdata.get("docs", {}).values():
                t_shingles.update(_shingle_hashes(dtxt))
                c_docs += 1
            for qobj in sdata.get("queries", []):
                q_hashes.add(_q_hash(qobj["query"]))
                c_qs += 1
        counts["canary_docs"] = c_docs
        counts["canary_queries"] = c_qs

    counts["total_q_hashes"] = len(q_hashes)
    counts["total_t_shingles"] = len(t_shingles)
    return q_hashes, t_shingles, counts


def _is_contaminated(query: str, passages: list[dict[str, Any]], q_hashes: set[bytes], t_shingles: set[bytes]) -> bool:
    if _q_hash(query) in q_hashes:
        return True
    for p in passages:
        for h in _shingle_hashes(p.get("text", ""), max_shingles=16):
            if h in t_shingles:
                return True
    return False


def _expand_internal_long_window(
    text: str,
    anchor_s: int,
    anchor_e: int,
    *,
    target_chars: int = 4800,
    rng: random.Random,
    forbidden_spans: list[list[int]] | None = None,
) -> tuple[int, int, str]:
    """Expand an internal doc anchor into a ~1,200-1,450 token window with randomized position jitter."""
    n = len(text)
    if n <= target_chars and not forbidden_spans:
        return 0, n, text
    span_len = max(1, anchor_e - anchor_s)
    rem = max(0, target_chars - span_len)
    # Randomize position of answer inside long window (between 15% and 85% across window)
    left_frac = rng.uniform(0.15, 0.85)
    left_pad = int(rem * left_frac)
    cs = max(0, anchor_s - left_pad)
    ce = min(n, cs + max(target_chars, span_len))
    if ce - cs < target_chars and cs > 0:
        cs = max(0, ce - target_chars)

    # For same-doc negatives, strictly clip away from any gold span (with 120-char safety margin)
    if forbidden_spans:
        for ga, gb in forbidden_spans:
            fa, fb = int(ga) - 120, int(gb) + 120
            if cs < fb and ce > fa:
                # Clip on whichever side leaves the anchor intact and larger window
                if anchor_e <= fa:
                    ce = min(ce, fa)
                elif anchor_s >= fb:
                    cs = max(cs, fb)
                else:
                    return anchor_s, anchor_e, text[anchor_s:anchor_e]

    if cs > 0:
        ws = text.rfind(" ", max(0, cs - 40), cs + 1)
        if ws >= 0 and ws <= anchor_s:
            cs = ws + 1
    if ce < n:
        we = text.find(" ", ce, min(n, ce + 40))
        if we > anchor_e:
            ce = we
    return cs, ce, text[cs:ce]


def _load_lighton_split(
    repo: str,
    split: str,
    *,
    max_queries: int,
    long_window: bool,
    doc_shards: list[str],
    q_hashes: set[bytes],
    t_shingles: set[bytes],
    seed: int = 42,
    n_passages: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    """Load a curated LightOn filtered parquet split into unified 8-passage distillation candidates."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    p_q = hf_hub_download(repo, f"queries/{split}-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)
    p_s = hf_hub_download(repo, f"scores/{split}-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)

    q_tbl = pq.read_table(p_q)
    q_map = dict(zip(q_tbl["query_id"].to_pylist(), q_tbl["query"].to_pylist()))

    s_tbl = pq.read_table(p_s)
    # Deduplicate by query_id, keeping the row with highest rerank_scores[0]
    best_by_qid: dict[int, tuple[float, list[int], list[float]]] = {}
    s_qids = s_tbl["query_id"].to_pylist()
    s_dids = s_tbl["document_ids"].to_pylist()
    s_rr = s_tbl["rerank_scores"].to_pylist()
    for qid, dids, rr in zip(s_qids, s_dids, s_rr):
        if not dids or len(dids) < n_passages or qid not in q_map:
            continue
        r0 = float(rr[0])
        prev = best_by_qid.get(qid)
        if prev is None or r0 > prev[0]:
            best_by_qid[qid] = (r0, dids, rr)

    # Load document texts from available parquet shard(s)
    doc_map: dict[int, str] = {}
    for sh in doc_shards:
        p_d = hf_hub_download(repo, f"documents/{sh}", repo_type="dataset", local_files_only=True)
        d_tbl = pq.read_table(p_d)
        for did, dtxt in zip(d_tbl["document_id"].to_pylist(), d_tbl["document"].to_pylist()):
            doc_map[int(did)] = dtxt

    rng = random.Random(seed)
    items = list(best_by_qid.items())
    rng.shuffle(items)

    lang = "it" if split.endswith("_it") else "en"
    out: list[dict[str, Any]] = []
    n_dropped_decontam = 0
    for qid, (r0, dids, rr) in items:
        if len(out) >= max_queries:
            break
        qtxt = str(q_map[qid]).strip()
        if len(qtxt) < 8:
            continue
        pos_id = int(dids[0])
        if pos_id not in doc_map:
            continue
        # Pick top (n_passages - 1) hard negatives available in doc_map (excluding exact dup of pos)
        neg_cands = [
            (float(rr[i]), int(dids[i]))
            for i in range(1, len(dids))
            if int(dids[i]) != pos_id and int(dids[i]) in doc_map
        ]
        # Prefer hardest negatives while discarding obvious false positives above gold score
        neg_cands = [x for x in neg_cands if x[0] <= r0 - 0.25] or neg_cands
        neg_cands.sort(key=lambda x: -x[0])
        if len(neg_cands) < n_passages - 1:
            continue

        chosen_ids = [pos_id] + [d for _, d in neg_cands[: n_passages - 1]]
        chosen_rr = [r0] + [sc for sc, _ in neg_cands[: n_passages - 1]]
        passages: list[dict[str, Any]] = []
        valid = True
        for pi, did in enumerate(chosen_ids):
            raw = str(doc_map[did]).strip()
            if len(raw) < 40:
                valid = False
                break
            if long_window:
                body = _best_lexical_window(qtxt, raw, max_chars=4600, step=800)
            else:
                body = _best_lexical_window(qtxt, raw, max_chars=1500, step=400) if len(raw) > 1600 else raw
            passages.append(
                {
                    "doc_id": f"{split}_{did}",
                    "prefix": "",
                    "text": body,
                    "is_pos": (pi == 0),
                    "neg_type": "gold" if pi == 0 else "lighton_hard_neg",
                }
            )
        if not valid:
            continue
        if _is_contaminated(qtxt, passages, q_hashes, t_shingles):
            n_dropped_decontam += 1
            continue
        rec_item: dict[str, Any] = {
            "qid": f"pub_{split}_{qid}",
            "doc_id": f"{split}_{pos_id}",
            "source": f"lighton_{split}",
            "type": "long_doc" if long_window else "public_anchor",
            "lingua": lang,
            "long_window": bool(long_window),
            "question": qtxt,
            "question_alt": "",
            "passages": passages,
        }
        # Preserve LightOn's official mxbai-rerank-large-v2 (1.5B) scores on short replay anchors
        # (shifted by -6.0 to align decision boundary 0.0 with Qwen3-Reranker-4B; KL & MarginMSE
        # are shift-invariant, and FN-masking becomes identically calibrated). Long MLDR windows are
        # always re-scored fresh on their extracted 1280-tok window by Qwen3-Reranker-4B.
        if not long_window:
            rec_item["precomputed_teacher_logits"] = [round(float(x) - 6.0, 4) for x in chosen_rr]
        out.append(rec_item)
    return out, n_dropped_decontam


def stage_build(
    out_dir: Path,
    *,
    n_internal_long: int = 2000,
    n_tatqa: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download
    from cr.search import colbert_long as CL
    from cr.train.colbert_distill import load_split_registry, verify_zero_leakage
    import prepare_colbert_training as PTC

    if not (out_dir / "ood_canary.json").is_file():
        stage_canary(out_dir, seed=seed)

    print("[BUILD] Building decontamination index (dev + 6 externals + OOD canary)...", flush=True)
    q_hashes, t_shingles, dec_counts = _build_decontam_sets(out_dir)
    print(f"[BUILD] Decontamination index ready: {dec_counts}", flush=True)

    rng = random.Random(seed)
    all_rows: list[dict[str, Any]] = []
    stats_by_src: dict[str, dict[str, int]] = {}

    # ------------------------------------------------------------------
    # 1) Internal p4t_valide (11,662 short + 2,000 long_window = 13,662)
    # ------------------------------------------------------------------
    mined_p = out_dir / "mined_candidates.jsonl"
    assert mined_p.is_file(), f"Missing {mined_p}"
    train_q_p = out_dir / "train_queries.jsonl"
    raw_mined = PTC._load_jsonl(mined_p)
    q_meta_by_qid = {r["qid"]: r for r in PTC._load_jsonl(train_q_p) if r.get("source") == "p4t_valide"}
    registry = load_split_registry(ROOT / "data" / "splits" / "documents.csv")
    audit_int = verify_zero_leakage(raw_mined, registry)
    assert audit_int["dev_test_doc_overlap"] == 0 and audit_int["dev_test_group_overlap"] == 0

    # Stratified pick of n_internal_long queries (50/50 IT/EN) to expand into long windows
    it_idxs = [i for i, r in enumerate(raw_mined) if (r.get("lang") or r.get("lingua")) == "it"]
    en_idxs = [i for i, r in enumerate(raw_mined) if (r.get("lang") or r.get("lingua")) == "en"]
    rng.shuffle(it_idxs)
    rng.shuffle(en_idxs)
    long_set = set(it_idxs[: n_internal_long // 2] + en_idxs[: n_internal_long - n_internal_long // 2])

    # Load texts + layouts ONLY for internal train docs to expand the 2,000 long windows
    extracted_dir = ROOT / "data" / "extracted"
    train_doc_ids = sorted({r["doc_id"] for r in raw_mined} | {p["doc_id"] for r in raw_mined for p in r["passages"]})
    train_texts: dict[str, str] = {}
    train_layouts: dict[str, CL.DocLayout] = {}
    for did in train_doc_ids:
        tp = extracted_dir / did / "text.txt"
        if tp.is_file():
            txt = tp.read_text(encoding="utf-8", errors="ignore")
            train_texts[did] = txt
            train_layouts[did] = CL.load_doc_layout(did, txt, extracted_dir)

    n_int_short, n_int_long = 0, 0
    for idx, r in enumerate(raw_mined):
        rec = dict(r)
        if idx in long_set and r["qid"] in q_meta_by_qid:
            qm = q_meta_by_qid[r["qid"]]
            did = r["doc_id"]
            txt = train_texts.get(did, "")
            lay = train_layouts.get(did)
            gold_spans = list(qm.get("answer_char_spans") or [])
            hdr_spans = list(qm.get("header_char_spans") or [])
            gold_all = gold_spans + hdr_spans
            new_passages: list[dict[str, Any]] = []
            # Gold long window
            if gold_spans and txt:
                ga, gb = int(gold_spans[0][0]), int(gold_spans[0][1])
                if hdr_spans:
                    ha, hb = int(hdr_spans[0][0]), int(hdr_spans[0][1])
                    if abs(ha - ga) <= 450 or abs(hb - gb) <= 450:
                        ga, gb = min(ga, ha), max(gb, hb)
                cs, ce, body = _expand_internal_long_window(txt, ga, gb, target_chars=4800, rng=rng)
                pref = lay.hierarchical_prefix(cs) if lay is not None else r["passages"][0].get("prefix", "")
                new_passages.append({"doc_id": did, "prefix": pref, "text": body, "is_pos": True, "neg_type": "gold"})
            else:
                new_passages.append(dict(r["passages"][0]))

            # Expand each mined negative around its anchor inside its document
            for p in r["passages"][1:]:
                pdid = p["doc_id"]
                ptxt = train_texts.get(pdid, "")
                play = train_layouts.get(pdid)
                anchor_pos = ptxt.find(p["text"][:100]) if ptxt and p.get("text") else -1
                if anchor_pos >= 0:
                    a0, b0 = anchor_pos, anchor_pos + len(p["text"])
                    forb = gold_all if pdid == did else None
                    cs, ce, body = _expand_internal_long_window(
                        ptxt, a0, b0, target_chars=4500, rng=rng, forbidden_spans=forb
                    )
                    pref = play.hierarchical_prefix(cs) if play is not None else p.get("prefix", "")
                    new_passages.append(
                        {
                            "doc_id": pdid,
                            "prefix": pref,
                            "text": body,
                            "is_pos": False,
                            "neg_type": p.get("neg_type", "neg"),
                        }
                    )
                else:
                    new_passages.append(dict(p))
            rec["passages"] = new_passages
            rec["long_window"] = True
            rec["source"] = "p4t_valide_long"
            n_int_long += 1
        else:
            rec["long_window"] = False
            n_int_short += 1
        all_rows.append(rec)
    del train_texts, train_layouts
    stats_by_src["p4t_valide_short"] = {"kept": n_int_short, "dropped_decontam": 0}
    stats_by_src["p4t_valide_long"] = {"kept": n_int_long, "dropped_decontam": 0}
    print(f"[BUILD] Internal p4t_valide: short={n_int_short:,}, long_window={n_int_long:,}", flush=True)

    # ------------------------------------------------------------------
    # 2) Public TAT-QA train (real financial tables + narrative, BM25 hard negs)
    # ------------------------------------------------------------------
    p_tat = hf_hub_download("next-tat/TAT-QA", "tatqa_dataset_train.json", repo_type="dataset", local_files_only=True)
    tat_raw = json.loads(Path(p_tat).read_text(encoding="utf-8"))
    tat_docs = [_format_tatqa_doc(d, i) for i, d in enumerate(tat_raw)]
    bm25_tat = _SimpleBM25(tat_docs)

    tat_cands: list[tuple[int, int, str, str]] = []  # (priority, doc_idx, qid, query)
    for di, doc_obj in enumerate(tat_raw):
        qs = list(doc_obj.get("questions") or [])
        rng.shuffle(qs)
        # Prioritize table / table-text first, max 2 questions per financial report for broad diversity
        qs.sort(key=lambda x: 0 if "table" in str(x.get("answer_from", "")).lower() else 1)
        for q_obj in qs[:2]:
            qtxt = str(q_obj.get("question", "")).strip()
            if len(qtxt) < 10:
                continue
            af = str(q_obj.get("answer_from", "text")).lower()
            prio = 0 if "table" in af else 1
            tat_cands.append((prio, di, str(q_obj["uid"]), qtxt))
    rng.shuffle(tat_cands)
    tat_cands.sort(key=lambda x: x[0])

    tat_rows: list[dict[str, Any]] = []
    tat_drop = 0
    for _, di, uid, qtxt in tat_cands:
        if len(tat_rows) >= n_tatqa:
            break
        neg_idxs = bm25_tat.top_k(qtxt, k=10, exclude_idx=di)[:7]
        if len(neg_idxs) < 7:
            continue
        passages = [
            {
                "doc_id": f"tatqa_tr_{di:04d}",
                "prefix": "",
                "text": tat_docs[di][:1800],
                "is_pos": True,
                "neg_type": "gold",
            }
        ]
        for ni in neg_idxs:
            passages.append(
                {
                    "doc_id": f"tatqa_tr_{ni:04d}",
                    "prefix": "",
                    "text": tat_docs[ni][:1800],
                    "is_pos": False,
                    "neg_type": "tatqa_bm25_neg",
                }
            )
        if _is_contaminated(qtxt, passages, q_hashes, t_shingles):
            tat_drop += 1
            continue
        tat_rows.append(
            {
                "qid": f"pub_tatqa_{uid}",
                "doc_id": f"tatqa_tr_{di:04d}",
                "source": "tatqa_train",
                "type": "tabella",
                "lingua": "en",
                "long_window": False,
                "question": qtxt,
                "question_alt": "",
                "passages": passages,
            }
        )
    all_rows.extend(tat_rows)
    stats_by_src["tatqa_train"] = {"kept": len(tat_rows), "dropped_decontam": tat_drop}
    print(f"[BUILD] TAT-QA train: kept={len(tat_rows):,} (decontam dropped={tat_drop})", flush=True)

    # ------------------------------------------------------------------
    # 3) Curated LightOn IT + EN public splits (long-doc MLDR + financial/NLI/QA anchors)
    # ------------------------------------------------------------------
    lighton_specs = [
        ("lightonai/embeddings-fine-tuning-filtered-it", "mldr_it", 1400, True, ["mldr_it-00000-of-00001.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-en", "mldr_en", 1500, True, ["mldr_en-00000-of-00003.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-it", "fiqa_it", 2000, False, ["fiqa_it-00000-of-00001.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-en", "fiqa_en", 2000, False, ["fiqa_en-00000-of-00001.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-it", "fever_it", 1500, False, ["fever_it-00000-of-00001.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-en", "fever_en", 1500, False, ["fever_en-00000-of-00001.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-it", "squadv2_it", 1500, False, ["squadv2_it-00000-of-00001.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-en", "squadv2_en", 1500, False, ["squadv2_en-00000-of-00001.parquet"]),
        ("lightonai/embeddings-fine-tuning-filtered-en", "miracl_en", 1000, False, ["miracl_en-00000-of-00001.parquet"]),
    ]
    for idx_s, (repo, split, cap, is_long, shards) in enumerate(lighton_specs):
        rows_s, drop_s = _load_lighton_split(
            repo,
            split,
            max_queries=cap,
            long_window=is_long,
            doc_shards=shards,
            q_hashes=q_hashes,
            t_shingles=t_shingles,
            seed=seed + idx_s + 1,
        )
        all_rows.extend(rows_s)
        stats_by_src[f"lighton_{split}"] = {"kept": len(rows_s), "dropped_decontam": drop_s}
        print(
            f"[BUILD] LightOn {split:11s} (long={str(is_long):5s}): kept={len(rows_s):5,} (decontam dropped={drop_s})",
            flush=True,
        )

    rng.shuffle(all_rows)
    out_path = out_dir / "mix_definitivo_candidates.jsonl"
    PTC._write_jsonl(out_path, all_rows)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": seed,
        "total_queries": len(all_rows),
        "n_long_window": sum(1 for r in all_rows if r.get("long_window")),
        "by_lang": dict(Counter(r.get("lang") or r.get("lingua") for r in all_rows)),
        "by_type": dict(Counter(r.get("type") for r in all_rows)),
        "by_source": stats_by_src,
        "internal_leakage_audit": audit_int,
        "decontamination_index": dec_counts,
    }
    (out_dir / "mix_definitivo_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[BUILD DONE] {len(all_rows):,} total queries "
        f"(long={manifest['n_long_window']:,}, lang={manifest['by_lang']}) -> {out_path}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Stage 3: Offline 4B Teacher Scoring (Qwen/Qwen3-Reranker-4B)
# ---------------------------------------------------------------------------


def stage_score4b(
    out_dir: Path,
    *,
    teacher_model: str = "Qwen/Qwen3-Reranker-4B",
    allow_fp16_accum: bool = True,
    reuse_lighton_anchors: bool = True,
    long_doc_cap: int = 1280,
    limit: int | None = None,
) -> None:
    from cr.search import colbert_long as CL
    import prepare_colbert_training as PTC

    cand_path = out_dir / "mix_definitivo_candidates.jsonl"
    assert cand_path.is_file(), f"Run --stage build first (missing {cand_path})"
    rows = PTC._load_jsonl(cand_path)
    if limit is not None:
        rows = rows[: int(limit)]

    out_path = out_dir / "mix_definitivo_distill.jsonl"
    done_qids = {r["qid"] for r in PTC._load_jsonl(out_path)}
    todo_all = [r for r in rows if r["qid"] not in done_qids]

    # Immediately write zero-drift LightOn replay-anchor rows that already carry calibrated
    # mxbai-rerank-large-v2 (1.5B) scores, then run Qwen3-Reranker-4B on all remaining rows.
    todo: list[dict[str, Any]] = []
    reused = 0
    if todo_all:
        with out_path.open("a", encoding="utf-8") as fp:
            for r in todo_all:
                if reuse_lighton_anchors and r.get("precomputed_teacher_logits") is not None:
                    rec_out = dict(r)
                    rec_out["teacher_model"] = "mxbai-rerank-large-v2_shifted"
                    rec_out["teacher_logits"] = rec_out.pop("precomputed_teacher_logits")
                    fp.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                    reused += 1
                else:
                    todo.append(r)
            fp.flush()

    print(
        f"[SCORE4B] teacher={teacher_model} fp16_acc={allow_fp16_accum} long_cap={long_doc_cap} | "
        f"total={len(rows):,} | done={len(done_qids):,} | reused_anchors={reused:,} | gpu_todo={len(todo):,}",
        flush=True,
    )
    if not todo:
        return

    # Process short rows first, then long rows (different max_doc_tokens & batch token budgets)
    todo_short = [r for r in todo if not r.get("long_window", False)]
    todo_long = [r for r in todo if bool(r.get("long_window", False))]

    rr = CL.QwenPrefixCachedRerankerGPU(
        model_name=teacher_model,
        device="cuda",
        batch_size=32,
        max_batch_tokens=4096,
        max_doc_tokens=448,
        use_cascade=True,
        allow_fp16_accum=allow_fp16_accum,
        local_files_only=True,
    )
    print(
        f"[SCORE4B] Loaded {teacher_model} dtype={rr.dtype} cascade={rr.use_cascade} triton={rr._use_triton_ops}",
        flush=True,
    )

    t_wall = time.perf_counter()
    scored = 0
    pos_top1 = 0
    pos_gt0 = 0

    def _run_group(group_rows: list[dict[str, Any]], doc_cap: int, tok_budget: int, label: str) -> None:
        nonlocal scored, pos_top1, pos_gt0
        if not group_rows:
            return
        rr.max_doc_tokens = int(doc_cap)
        rr.max_batch_tokens = int(tok_budget)
        with out_path.open("a", encoding="utf-8") as fp:
            for rec in group_rows:
                p_texts = [
                    (p["prefix"] + p["text"]) if p.get("prefix") else p["text"]
                    for p in rec["passages"]
                ]
                logits = rr.score_logits(rec["question"], p_texts)
                rec_out = dict(rec)
                rec_out.pop("precomputed_teacher_logits", None)
                rec_out["teacher_model"] = teacher_model
                rec_out["teacher_logits"] = [round(float(x), 4) for x in logits.tolist()]
                if len(logits) >= 2:
                    if float(logits[0]) > float(np.max(logits[1:])):
                        pos_top1 += 1
                    if float(logits[0]) > 0.0:
                        pos_gt0 += 1
                fp.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                scored += 1
                if scored % 200 == 0 or scored == len(todo):
                    fp.flush()
                    el = time.perf_counter() - t_wall
                    rate = scored / max(el, 1e-3)
                    eta_m = (len(todo) - scored) / max(rate, 1e-3) / 60.0
                    print(
                        f"  [SCORE4B {label}] {scored:,}/{len(todo):,} ({el:.0f}s, {rate:.2f} q/s, "
                        f"ETA {eta_m:.1f}m | top1_pos={100.0 * pos_top1 / scored:.1f}% "
                        f"pos>0={100.0 * pos_gt0 / scored:.1f}%)",
                        flush=True,
                    )

    _run_group(todo_short, doc_cap=448, tok_budget=4096, label="short")
    _run_group(todo_long, doc_cap=int(long_doc_cap), tok_budget=5600, label="long")

    del rr
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[SCORE4B DONE] Scored {scored:,} queries in {(time.perf_counter() - t_wall)/60.0:.1f}m", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("canary", "build", "score4b", "all"), default="all")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--n-internal-long", type=int, default=2000)
    p.add_argument("--n-tatqa", type=int, default=3000)
    p.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-Reranker-4B")
    p.add_argument("--no-fp16-accum", action="store_true", help="Force bf16 instead of fp16+fp16_accum")
    p.add_argument("--rescore-all-anchors", action="store_true", help="Also re-score LightOn short anchors with 4B")
    p.add_argument("--long-doc-cap", type=int, default=1280)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    if args.stage in ("canary", "all"):
        stage_canary(args.out_dir, seed=args.seed)
    if args.stage in ("build", "all"):
        stage_build(args.out_dir, n_internal_long=args.n_internal_long, n_tatqa=args.n_tatqa, seed=args.seed)
    if args.stage in ("score4b", "all"):
        from probe6_common import gpu_guard

        gpu_guard("score4b_teacher")
        stage_score4b(
            args.out_dir,
            teacher_model=args.teacher_model,
            allow_fp16_accum=not args.no_fp16_accum,
            reuse_lighton_anchors=not args.rescore_all_anchors,
            long_doc_cap=args.long_doc_cap,
            limit=args.limit,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
