"""SOTA Contextual Hybrid Chunk RAG + Reranker benchmark (dev1 lock + 5 external benchmarks).

Implements a genuinely strong, no-strawman modern Chunk RAG pipeline (100% Apache 2.0) on the
EXACT same corpora, Qwen3.5 token offsets, gold spans, budgets, and paired cluster-bootstrap
metrics as ``scripts/eval_colbert_externals.py``:

  1. Contextual chunking (Anthropic-style): contiguous Qwen-token chunks (default 256 tok,
     overlap 64, stride 192) enriched with clean document-start context (<=320 chars from
     text.txt) + active section/table header when present.
  2. Dense embeddings: ``Qwen/Qwen3-Embedding-0.6B`` (Apache 2.0, MTEB top-tier 0.6B, 1024-d,
     L2-normalized, official query instruction prompt; exact cosine search — zero ANN loss).
  3. Lexical index: ``bm25s`` BM25 over the exact same contextualized chunks.
  4. Hybrid Stage 1:
       - ``RAG_Hybrid_RRF``: standard RRF (k=60) over Dense top-256 + Contextual BM25 top-256.
       - ``RAG_Hybrid_Stage1``: SOTA Convex Score Fusion (Bruch et al. 2022) combining
         z(Dense) + w_bm25 * z(BM25_chunk) + w_doc * DocBM25_lp (locked on dev1 only!).
  5. Stage 2 GPU Rerankers (shared top-K Stage 1 pool, contextualized chunk text):
       - ``RAG_Hybrid_Rerank06B``: ``Qwen/Qwen3-Reranker-0.6B`` Cascade GPU (top_k=64,
         100% apples-to-apples with our ``B3_gpu_plaid_k64``).
       - ``RAG_Hybrid_Rerank4B``: ``Qwen/Qwen3-Reranker-4B`` Cascade GPU fp16_accum
         (top_k=32, ~8K token pool = 4x 2K budget; SOTA heavy-reranker ceiling).

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/eval_rag_sota_externals.py --phase dev1
  .venv/Scripts/python.exe -X utf8 scripts/eval_rag_sota_externals.py --phase all
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

SOURCES = ("privacy_qa", "contractnli", "qasper", "maud", "cuad")
EMB_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RR06_MODEL = "Qwen/Qwen3-Reranker-0.6B"
RR4B_MODEL = "Qwen/Qwen3-Reranker-4B"
INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+")


def _clean_doc_context(text: str, max_chars: int = 320) -> str:
    s = " ".join(text[: max_chars * 2].replace("\ufeff", " ").split())
    if len(s) <= max_chars:
        return s
    cut = s.rfind(" ", 0, max_chars)
    return s[: cut if cut > max_chars // 2 else max_chars]


def _bm25_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def build_contextual_chunks(
    corpus,
    layouts: dict[str, Any] | None,
    *,
    chunk_tokens: int = 256,
    overlap: int = 64,
    doc_ctx_chars: int = 320,
) -> tuple[list[tuple[int, int, int]], list[str], np.ndarray]:
    """Build contiguous Qwen-token chunks + Anthropic-style contextualized text."""
    from cr.eval.baselines import chunk_rag as CR

    chunks = CR.build_chunks(corpus, chunk_tokens=chunk_tokens, overlap=overlap)
    doc_ctx = [_clean_doc_context(corpus.texts[did], doc_ctx_chars) for did in corpus.doc_ids]

    texts: list[str] = []
    chunk_docs = np.empty(len(chunks), dtype=np.int64)
    for i, (di, a, b) in enumerate(chunks):
        chunk_docs[i] = di
        body = CR.chunk_text(corpus, (di, a, b))
        parts = []
        if doc_ctx[di]:
            parts.append(f"Document: {doc_ctx[di]}")
        if layouts is not None:
            lay = layouts.get(corpus.doc_ids[di])
            if lay is not None:
                s0 = int(corpus.bounds[di])
                off = corpus.offsets[di]
                c0, c1 = int(off[a - s0, 0]), int(off[b - s0 - 1, 1])
                hdg = lay.active_heading(c0)
                if hdg:
                    parts.append(f"Section: {hdg}")
                hdr = lay.table_header_for_char_span(c0, c1)
                if hdr is not None:
                    ht = " ".join(corpus.texts[corpus.doc_ids[di]][hdr[0] : hdr[1]].split())[:180]
                    if ht:
                        parts.append(f"Table header: {ht}")
        if parts:
            texts.append("[" + " | ".join(parts) + "]\n" + body)
        else:
            texts.append(body)
    return chunks, texts, chunk_docs


class FastQwenEmbedder:
    """Batched dynamic-length Qwen3-Embedding-0.6B encoder (GPU indexing or CPU query timing)."""

    def __init__(self, model_name: str = EMB_MODEL, *, device: str = "cuda") -> None:
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        if device.startswith("cuda") and torch.cuda.is_available():
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
                dtype = torch.float16
            else:
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.mod = (
            AutoModel.from_pretrained(
                model_name,
                dtype=dtype,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .eval()
            .to(device)
        )

    @torch.inference_mode()
    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        max_length: int = 512,
        max_batch_tokens: int = 6144,
        max_batch_size: int = 32,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if is_query:
            proc = [f"Instruct: {INSTRUCT}\nQuery: {t}" for t in texts]
        else:
            proc = texts

        # Tokenize in chunks to avoid giant Python overhead, then sort by length
        enc_ids: list[list[int]] = []
        for s in range(0, len(proc), 2048):
            batch_ids = self.tok(
                proc[s : s + 2048],
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
            )["input_ids"]
            enc_ids.extend(batch_ids)

        order = sorted(range(len(enc_ids)), key=lambda i: len(enc_ids[i]))
        out: np.ndarray | None = None
        pad_id = int(self.tok.pad_token_id)

        idx = 0
        n = len(order)
        last_log = 0
        t_enc = time.perf_counter()
        while idx < n:
            b_idx: list[int] = []
            max_l = 0
            while idx < n and len(b_idx) < max_batch_size:
                orig_i = order[idx]
                l_i = len(enc_ids[orig_i])
                new_max = max(max_l, l_i)
                if b_idx and new_max * (len(b_idx) + 1) > max_batch_tokens:
                    break
                b_idx.append(orig_i)
                max_l = new_max
                idx += 1

            # Left-pad so last token is always at position -1
            B = len(b_idx)
            ids_t = torch.full((B, max_l), pad_id, dtype=torch.long)
            mask_t = torch.zeros((B, max_l), dtype=torch.long)
            for r, orig_i in enumerate(b_idx):
                seq = enc_ids[orig_i]
                L = len(seq)
                ids_t[r, max_l - L :] = torch.tensor(seq, dtype=torch.long)
                mask_t[r, max_l - L :] = 1

            ids_t = ids_t.to(self.device, non_blocking=True)
            mask_t = mask_t.to(self.device, non_blocking=True)
            h = self.mod(
                input_ids=ids_t, attention_mask=mask_t, use_cache=False
            ).last_hidden_state[:, -1, :].float()
            v = F.normalize(h, p=2, dim=-1).cpu().numpy()
            if out is None:
                out = np.empty((n, v.shape[1]), dtype=np.float32)
            out[b_idx] = v
            if not is_query and n >= 5000 and idx - last_log >= 5000:
                last_log = idx
                print(f"    [emb] {idx:,}/{n:,} ({time.perf_counter() - t_enc:.0f}s)", flush=True)

        assert out is not None
        return out


def build_bm25s_index(texts: list[str]) -> bm25s.BM25:
    corpus_toks = [_bm25_tokens(t) for t in texts]
    retriever = bm25s.BM25(method="lucene")
    retriever.index(corpus_toks, show_progress=False)
    return retriever


def hybrid_stage1_search(
    q_embs: np.ndarray,
    chunk_embs: np.ndarray,
    chunk_docs: np.ndarray,
    bm25_idx: bm25s.BM25,
    questions: list[str],
    lps: list[np.ndarray],
    *,
    w_bm25: float = 0.35,
    w_doc: float = 0.25,
    top_k_dense: int = 256,
    top_k_bm25: int = 256,
    n_out: int = 160,
    mode: str = "convex",
) -> tuple[list[list[int]], list[list[float]], list[float]]:
    """Run exact Dense + BM25s hybrid retrieval on CPU, returning chunk indices, scores, and latency."""
    n_q = len(questions)
    n_c = len(chunk_docs)
    # Chunk embeddings in fp32 for exact CPU matmul
    C_f32 = np.ascontiguousarray(chunk_embs, dtype=np.float32)
    kd = min(top_k_dense, n_c)
    kb = min(top_k_bm25, n_c)

    out_ids: list[list[int]] = []
    out_scs: list[list[float]] = []
    lats_ms: list[float] = []

    for qi in range(n_q):
        t0 = time.perf_counter()
        # 1. Exact dense cosine over all chunks
        d_sc = C_f32 @ q_embs[qi]
        if kd < n_c:
            d_top = np.argpartition(-d_sc, kd - 1)[:kd]
            d_top = d_top[np.argsort(-d_sc[d_top], kind="stable")]
        else:
            d_top = np.argsort(-d_sc, kind="stable")

        # 2. Contextual chunk BM25 via bm25s
        qtoks = _bm25_tokens(questions[qi])
        if qtoks and kb > 0:
            res_idx, res_sc = bm25_idx.retrieve([qtoks], k=kb, show_progress=False)
            b_top = res_idx[0].astype(np.int64)
            b_vals = res_sc[0].astype(np.float64)
            # Keep only positive BM25 hits
            pos_m = b_vals > 0
            b_top = b_top[pos_m]
            b_vals = b_vals[pos_m]
        else:
            b_top = np.zeros(0, dtype=np.int64)
            b_vals = np.zeros(0, dtype=np.float64)

        if mode == "rrf":
            scores_map: dict[int, float] = {}
            for r, cid in enumerate(d_top.tolist()):
                scores_map[cid] = scores_map.get(cid, 0.0) + 1.0 / (60.0 + r + 1.0)
            for r, cid in enumerate(b_top.tolist()):
                scores_map[cid] = scores_map.get(cid, 0.0) + 1.0 / (60.0 + r + 1.0)
            ranked = sorted(scores_map.items(), key=lambda x: -x[1])[:n_out]
            cids = [c for c, _ in ranked]
            scs = [float(s) for _, s in ranked]
        else:
            # SOTA Convex Fusion (Bruch et al. 2022) over union of Dense U BM25 candidates
            cand = np.unique(np.concatenate([d_top, b_top]))
            if len(cand) == 0:
                cids, scs = [], []
            else:
                # Dense z-score using full-corpus mean/std (calibrated across queries!)
                d_mean = float(d_sc.mean())
                d_std = max(float(d_sc.std()), 1e-4)
                z_d = (d_sc[cand].astype(np.float64) - d_mean) / d_std

                # BM25 normalized score on [0, 1] scaled to z-like range (~3*s/max)
                b_map = {int(c): float(v) for c, v in zip(b_top.tolist(), b_vals.tolist())}
                b_arr = np.asarray([b_map.get(int(c), 0.0) for c in cand], dtype=np.float64)
                if b_arr.max() > 0:
                    b_norm = 3.0 * (b_arr / float(b_arr.max()))
                else:
                    b_norm = np.zeros_like(b_arr)

                # Document-level BM25 log-prior (same DocBM25 as ColBERT pipeline)
                lp = lps[qi]
                lp_c = lp[chunk_docs[cand]].astype(np.float64)
                # Shift so max doc prior is 0 (log-ratio <= 0), clip tail at -8
                lp_rel = np.clip(lp_c - float(lp.max()), -8.0, 0.0)

                comb = z_d + float(w_bm25) * b_norm + float(w_doc) * lp_rel
                ord_i = np.argsort(-comb, kind="stable")[:n_out]
                cids = cand[ord_i].tolist()
                scs = comb[ord_i].tolist()

        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        out_ids.append(cids)
        out_scs.append(scs)
    return out_ids, out_scs, lats_ms


def rerank_chunk_pool(
    rr,
    question: str,
    cids: list[int],
    stage1_scs: list[float],
    chunks: list[tuple[int, int, int]],
    chunk_texts: list[str],
    *,
    top_k: int = 64,
    s1_weight: float = 0.0,
) -> list[tuple[int, int, int]]:
    n = min(int(top_k), len(cids))
    if n == 0:
        return [chunks[c] for c in cids]
    texts = [chunk_texts[c] for c in cids[:n]]
    if s1_weight > 0.0:
        rr_sc = np.asarray(rr.score_logits(question, texts), dtype=np.float64)
        s1 = np.asarray(stage1_scs[:n], dtype=np.float64)
        s1_z = (s1 - s1.mean()) / max(float(s1.std()), 1e-4)
        final = rr_sc + float(s1_weight) * s1_z
    else:
        final = np.asarray(rr.score(question, texts), dtype=np.float64)
    order = np.argsort(-final, kind="stable").tolist()
    head = [chunks[cids[j]] for j in order]
    tail = [chunks[c] for c in cids[n:]]
    return head + tail


def run_dev1_lock(out_dir: Path) -> dict[str, Any]:
    """Validate chunk size, hybrid fusion, and reranker fusion STRICTLY on dev1 (zero external peeking)."""
    import baseline_colbert as BC
    from cr.search import colbert_long as CL

    print("\n================ SOTA HYBRID CHUNK RAG — LOCKING CONFIG ON DEV1 ONLY ================", flush=True)
    dev_corpus, dev_items = BC._load_dev1()
    dev_layouts = CL.load_doc_layouts(dev_corpus, ROOT / "data" / "extracted")
    questions = [it["question"] for it in dev_items]
    lps = [it["lp_clean"] for it in dev_items]

    emb = FastQwenEmbedder(EMB_MODEL, device="cuda")
    q_embs = emb.encode(questions, is_query=True, max_length=512)

    dev_res: dict[str, Any] = {}
    best_cfg: dict[str, Any] | None = None
    best_s1_2k = -1.0
    saved_chunks = None
    saved_texts = None
    saved_pool = None

    for csize, ov in ((256, 64), (512, 64)):
        t0 = time.perf_counter()
        chunks, texts, cdocs = build_contextual_chunks(
            dev_corpus, dev_layouts, chunk_tokens=csize, overlap=ov
        )
        c_embs = emb.encode(texts, is_query=False, max_length=csize + 160)
        enc_s = round(time.perf_counter() - t0, 1)
        bm25 = build_bm25s_index(texts)
        print(f"dev1 chunk={csize}/{ov}: {len(chunks)} chunks encoded in {enc_s}s", flush=True)

        for tag, kwargs in (
            (f"c{csize}_rrf", dict(mode="rrf")),
            (f"c{csize}_convex_w035_d025", dict(mode="convex", w_bm25=0.35, w_doc=0.25)),
            (f"c{csize}_convex_w050_d040", dict(mode="convex", w_bm25=0.50, w_doc=0.40)),
            (f"c{csize}_convex_w035_d000", dict(mode="convex", w_bm25=0.35, w_doc=0.00)),
        ):
            p_ids, p_scs, lats = hybrid_stage1_search(
                q_embs, c_embs, cdocs, bm25, questions, lps, **kwargs
            )
            recs = []
            for it, cids in zip(dev_items, p_ids):
                wins = CL._attach_table_headers([chunks[c] for c in cids], dev_corpus, dev_layouts)
                recs.append(
                    {
                        "qid": it["qid"],
                        "doc_id": it["doc_id"],
                        "lingua": it["lingua"],
                        "type": it["type"],
                        "gruppo": it["gruppo"],
                        **BC._eval_window_list(wins, dev_corpus, it),
                    }
                )
            s = BC._summarize_records(tag, recs)
            p2 = s["all"]["primo_2k"][0]
            p128 = s["all"]["pool128"][0]
            print(
                f"  [dev1 {tag:26s}] 2K={p2:.2f} (IT={s['it']['primo_2k'][0]:.2f} EN={s['en']['primo_2k'][0]:.2f} | "
                f"punt={s['puntuale']['primo_2k'][0]:.2f} tab={s['tabella']['primo_2k'][0]:.2f}) | p128={p128:.2f}",
                flush=True,
            )
            dev_res[tag] = s
            if p2 > best_s1_2k:
                best_s1_2k = p2
                best_cfg = {"chunk_tokens": csize, "overlap": ov, "tag": tag, **kwargs}
                saved_chunks, saved_texts, saved_pool = chunks, texts, (p_ids, p_scs)

    del emb
    gc.collect()
    torch.cuda.empty_cache()

    assert best_cfg is not None and saved_chunks is not None and saved_texts is not None and saved_pool is not None
    print(f"\n[DEV1 LOCKED STAGE 1] {best_cfg}", flush=True)

    # Check Qwen3-Reranker-0.6B with s1_weight in {0.0, 0.5, 1.0} on dev1
    rr06 = CL.QwenPrefixCachedRerankerGPU(
        model_name=RR06_MODEL,
        device="cuda",
        batch_size=64,
        max_batch_tokens=6144,
        max_doc_tokens=512,
        use_cascade=True,
        local_files_only=True,
    )
    p_ids, p_scs = saved_pool
    best_s1w = 0.0
    best_rr06_2k = -1.0
    for s1w in (0.0, 0.5, 1.0):
        recs = []
        lats = []
        for it, cids, scs in zip(dev_items, p_ids, p_scs):
            t0 = time.perf_counter()
            wins = rerank_chunk_pool(
                rr06, it["question"], cids, scs, saved_chunks, saved_texts, top_k=64, s1_weight=s1w
            )
            wins = CL._attach_table_headers(wins, dev_corpus, dev_layouts)
            lats.append((time.perf_counter() - t0) * 1000.0)
            recs.append(
                {
                    "qid": it["qid"],
                    "doc_id": it["doc_id"],
                    "lingua": it["lingua"],
                    "type": it["type"],
                    "gruppo": it["gruppo"],
                    **BC._eval_window_list(wins, dev_corpus, it),
                }
            )
        s = BC._summarize_records(f"rr06_s1w{s1w:g}", recs)
        s["p50_ms"] = round(float(np.median(lats)), 1)
        p2 = s["all"]["primo_2k"][0]
        print(
            f"  [dev1 Rerank06B s1w={s1w:g}] 2K={p2:.2f} (IT={s['it']['primo_2k'][0]:.2f} EN={s['en']['primo_2k'][0]:.2f} | "
            f"punt={s['puntuale']['primo_2k'][0]:.2f} tab={s['tabella']['primo_2k'][0]:.2f}) p50={s['p50_ms']}ms",
            flush=True,
        )
        dev_res[f"rr06_s1w{s1w:g}"] = s
        if p2 > best_rr06_2k:
            best_rr06_2k = p2
            best_s1w = s1w

    del rr06
    gc.collect()
    torch.cuda.empty_cache()

    # Also test Qwen3-Reranker-4B (top_k=32) on dev1 with locked s1w
    rr4b = CL.QwenPrefixCachedRerankerGPU(
        model_name=RR4B_MODEL,
        device="cuda",
        batch_size=32,
        max_batch_tokens=6144,
        max_doc_tokens=512,
        use_cascade=True,
        allow_fp16_accum=True,
        local_files_only=True,
    )
    recs4, lats4 = [], []
    for it, cids, scs in zip(dev_items, p_ids, p_scs):
        t0 = time.perf_counter()
        wins = rerank_chunk_pool(
            rr4b, it["question"], cids, scs, saved_chunks, saved_texts, top_k=32, s1_weight=best_s1w
        )
        wins = CL._attach_table_headers(wins, dev_corpus, dev_layouts)
        lats4.append((time.perf_counter() - t0) * 1000.0)
        recs4.append(
            {
                "qid": it["qid"],
                "doc_id": it["doc_id"],
                "lingua": it["lingua"],
                "type": it["type"],
                "gruppo": it["gruppo"],
                **BC._eval_window_list(wins, dev_corpus, it),
            }
        )
    s4 = BC._summarize_records(f"rr4b_s1w{best_s1w:g}", recs4)
    s4["p50_ms"] = round(float(np.median(lats4)), 1)
    print(
        f"  [dev1 Rerank4B  s1w={best_s1w:g}] 2K={s4['all']['primo_2k'][0]:.2f} "
        f"(IT={s4['it']['primo_2k'][0]:.2f} EN={s4['en']['primo_2k'][0]:.2f} | "
        f"punt={s4['puntuale']['primo_2k'][0]:.2f} tab={s4['tabella']['primo_2k'][0]:.2f}) p50={s4['p50_ms']}ms",
        flush=True,
    )
    dev_res[f"rr4b_s1w{best_s1w:g}"] = s4
    del rr4b
    gc.collect()
    torch.cuda.empty_cache()

    locked = {**best_cfg, "rr_s1_weight": best_s1w, "rr06_top_k": 64, "rr4b_top_k": 32}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dev1_lock.json").write_text(
        json.dumps({"locked": locked, "dev1": dev_res}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[SAVED] {out_dir / 'dev1_lock.json'}", flush=True)
    return locked


def _save_ext(out_dir: Path, sorgente: str, sys_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    d = out_dir / sorgente
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sys_name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (d / f"{sys_name}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_external_stage1(
    out_dir: Path, locked: dict[str, Any], sources: tuple[str, ...], skip_done: bool = True
) -> None:
    import cr
    from cr.search import colbert_long as CL
    from eval_colbert_externals import _eval_windows_external, _load_external_corpus, _print_ext_summary, _summarize_external
    from transformers import AutoTokenizer

    print("\n================ SOTA HYBRID CHUNK RAG — PHASE 1: STAGE 1 (QWEN3-EMB-0.6B + CONTEXTUAL BM25) ================", flush=True)
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)

    # Measure CPU query-encoding latency once (50 queries) on Qwen3-Embedding-0.6B (8 threads)
    torch.set_num_threads(8)
    cpu_q_ms_path = out_dir / "cpu_qenc_latency.json"
    if cpu_q_ms_path.is_file():
        cpu_q_p50 = json.loads(cpu_q_ms_path.read_text("utf-8"))["cpu_8t_qenc_p50_ms"]
    else:
        print("Measuring CPU 8-thread Qwen3-Embedding-0.6B single-query latency (30 queries)...", flush=True)
        emb_cpu = FastQwenEmbedder(EMB_MODEL, device="cpu")
        sample_qs = [
            "Consider the Acquisition Agreement between Acme Corp and Beta Inc; what is the termination fee?"
            for _ in range(30)
        ]
        # Warmup
        _ = emb_cpu.encode(sample_qs[:2], is_query=True, max_length=256)
        qlats = []
        for q in sample_qs:
            t0 = time.perf_counter()
            _ = emb_cpu.encode([q], is_query=True, max_length=256)
            qlats.append((time.perf_counter() - t0) * 1000.0)
        cpu_q_p50 = round(float(np.median(qlats)), 1)
        out_dir.mkdir(parents=True, exist_ok=True)
        cpu_q_ms_path.write_text(json.dumps({"cpu_8t_qenc_p50_ms": cpu_q_p50}, indent=2), encoding="utf-8")
        print(f"  Qwen3-Embedding-0.6B CPU 8t query p50 = {cpu_q_p50} ms", flush=True)
        del emb_cpu
        gc.collect()

    emb_gpu = FastQwenEmbedder(EMB_MODEL, device="cuda")
    csize = int(locked["chunk_tokens"])
    ov = int(locked["overlap"])

    for s in sources:
        sdir = out_dir / s
        if (
            skip_done
            and (sdir / "RAG_Hybrid_RRF.json").is_file()
            and (sdir / "RAG_Hybrid_Stage1.json").is_file()
            and (sdir / "rag_pools.jsonl").is_file()
        ):
            _print_ext_summary(json.loads((sdir / "RAG_Hybrid_RRF.json").read_text("utf-8")))
            _print_ext_summary(json.loads((sdir / "RAG_Hybrid_Stage1.json").read_text("utf-8")))
            continue

        print(f"\n--- Building Contextual Chunk RAG index on {s} (chunk={csize}/{ov}) ---", flush=True)
        corpus, items, est = _load_external_corpus(s, qwen_tok)
        layouts = CL.load_doc_layouts(corpus, est)
        chunks, texts, cdocs = build_contextual_chunks(corpus, layouts, chunk_tokens=csize, overlap=ov)

        t0 = time.perf_counter()
        c_embs = emb_gpu.encode(texts, is_query=False, max_length=csize + 160, max_batch_tokens=20480, max_batch_size=64)
        enc_s = round(time.perf_counter() - t0, 1)
        q_embs = emb_gpu.encode([it["question"] for it in items], is_query=True, max_length=512)
        t_bm = time.perf_counter()
        bm25 = build_bm25s_index(texts)
        bm_s = round(time.perf_counter() - t_bm, 1)
        dense_mb = round(c_embs.nbytes / (1024**2), 2)
        print(
            f"{s}: {len(chunks):,} chunks | Qwen3-Emb-0.6B GPU encode={enc_s}s ({dense_mb} MB fp32) | bm25s={bm_s}s",
            flush=True,
        )

        questions = [it["question"] for it in items]
        lps = [it["lp"] for it in items]

        # 1. Standard Hybrid RRF (Dense + Contextual BM25, no DocBM25 prior)
        rrf_ids, _, rrf_lats = hybrid_stage1_search(
            q_embs, c_embs, cdocs, bm25, questions, lps, mode="rrf", n_out=160
        )
        recs_rrf = []
        for it, cids in zip(items, rrf_ids):
            wins = CL._attach_table_headers([chunks[c] for c in cids], corpus, layouts)
            recs_rrf.append({"qid": it["qid"], "doc_id": it["doc_id"], **_eval_windows_external(wins, corpus, it)})
        meta_rrf = {
            "embedder": EMB_MODEL,
            "chunk_tokens": csize,
            "overlap": ov,
            "n_chunks": len(chunks),
            "encode_s": enc_s,
            "bm25_s": bm_s,
            "dense_fp32_mb": dense_mb,
            "search_cpu_p50_ms": round(float(np.median(rrf_lats)), 1),
            "p50_ms": round(cpu_q_p50 + float(np.median(rrf_lats)), 1),
            "mode": "rrf",
        }
        s_rrf = _summarize_external(s, "RAG_Hybrid_RRF", recs_rrf, meta_rrf)
        _save_ext(out_dir, s, "RAG_Hybrid_RRF", s_rrf, recs_rrf)
        _print_ext_summary(s_rrf)

        # 2. Locked SOTA Hybrid Stage 1 (Convex + DocBM25 prior if locked on dev1)
        s1_ids, s1_scs, s1_lats = hybrid_stage1_search(
            q_embs,
            c_embs,
            cdocs,
            bm25,
            questions,
            lps,
            mode=locked.get("mode", "convex"),
            w_bm25=float(locked.get("w_bm25", 0.35)),
            w_doc=float(locked.get("w_doc", 0.25)),
            n_out=160,
        )
        recs_s1 = []
        sdir.mkdir(parents=True, exist_ok=True)
        with (sdir / "rag_pools.jsonl").open("w", encoding="utf-8") as fp:
            for it, cids, scs in zip(items, s1_ids, s1_scs):
                fp.write(
                    json.dumps(
                        {
                            "qid": it["qid"],
                            "cids": cids,
                            "scs": [round(float(x), 5) for x in scs],
                        }
                    )
                    + "\n"
                )
                wins = CL._attach_table_headers([chunks[c] for c in cids], corpus, layouts)
                recs_s1.append({"qid": it["qid"], "doc_id": it["doc_id"], **_eval_windows_external(wins, corpus, it)})
        meta_s1 = {
            **meta_rrf,
            "locked_stage1": locked,
            "search_cpu_p50_ms": round(float(np.median(s1_lats)), 1),
            "p50_ms": round(cpu_q_p50 + float(np.median(s1_lats)), 1),
            "mode": locked.get("mode", "convex"),
        }
        s_s1 = _summarize_external(s, "RAG_Hybrid_Stage1", recs_s1, meta_s1)
        _save_ext(out_dir, s, "RAG_Hybrid_Stage1", s_s1, recs_s1)
        _print_ext_summary(s_s1)

        del corpus, items, layouts, chunks, texts, cdocs, c_embs, q_embs, bm25
        gc.collect()
        torch.cuda.empty_cache()

    del emb_gpu
    gc.collect()
    torch.cuda.empty_cache()


def run_external_reranker(
    out_dir: Path,
    locked: dict[str, Any],
    sources: tuple[str, ...],
    *,
    model_name: str,
    sys_name: str,
    top_k: int,
    batch_size: int,
    skip_done: bool = True,
) -> None:
    import cr
    from cr.search import colbert_long as CL
    from eval_colbert_externals import _eval_windows_external, _load_external_corpus, _print_ext_summary, _summarize_external
    from transformers import AutoTokenizer

    print(f"\n================ SOTA HYBRID CHUNK RAG — RERANKER {sys_name} ({model_name}, top_k={top_k}) ================", flush=True)
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    rr = CL.QwenPrefixCachedRerankerGPU(
        model_name=model_name,
        device="cuda",
        batch_size=batch_size,
        max_batch_tokens=6144,
        max_doc_tokens=512,
        use_cascade=True,
        allow_fp16_accum=True,
        local_files_only=True,
    )
    csize = int(locked["chunk_tokens"])
    ov = int(locked["overlap"])
    s1w = float(locked.get("rr_s1_weight", 0.0))

    for s in sources:
        sdir = out_dir / s
        if skip_done and (sdir / f"{sys_name}.json").is_file():
            _print_ext_summary(json.loads((sdir / f"{sys_name}.json").read_text("utf-8")))
            continue

        corpus, items, est = _load_external_corpus(s, qwen_tok)
        layouts = CL.load_doc_layouts(corpus, est)
        chunks, texts, _ = build_contextual_chunks(corpus, layouts, chunk_tokens=csize, overlap=ov)

        pools: dict[str, tuple[list[int], list[float]]] = {}
        with (sdir / "rag_pools.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pools[r["qid"]] = (r["cids"], r["scs"])

        part_p = sdir / f"{sys_name}.partial.jsonl"
        done_map: dict[str, dict[str, Any]] = {}
        if part_p.is_file():
            with part_p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done_map[r["qid"]] = r
        print(f"\n--- {sys_name} on {s}: {len(items)} questions (resuming from {len(done_map)}) ---", flush=True)

        t_wall = time.perf_counter()
        with part_p.open("a", encoding="utf-8") as fp:
            for i, it in enumerate(items):
                qid = it["qid"]
                if qid in done_map:
                    continue
                cids, scs = pools[qid]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                wins = rerank_chunk_pool(
                    rr, it["question"], cids, scs, chunks, texts, top_k=top_k, s1_weight=s1w
                )
                wins = CL._attach_table_headers(wins, corpus, layouts)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0
                rec = {
                    "qid": qid,
                    "doc_id": it["doc_id"],
                    "rerank_ms": round(ms, 2),
                    **_eval_windows_external(wins, corpus, it),
                }
                done_map[qid] = rec
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (i + 1) % 250 == 0 or (i + 1) == len(items):
                    fp.flush()
                    print(f"  [{s} {sys_name}] {i + 1}/{len(items)} ({time.perf_counter() - t_wall:.0f}s)", flush=True)

        recs = [done_map[it["qid"]] for it in items]
        lats = [r.get("rerank_ms", 0.0) for r in recs]
        w = min(10, max(0, len(lats) - 1))
        meta = {
            "embedder": EMB_MODEL,
            "reranker": model_name,
            "top_k": top_k,
            "s1_weight": s1w,
            "chunk_tokens": csize,
            "overlap": ov,
            "p50_ms": round(float(np.percentile(lats[w:], 50)), 2),
            "p95_ms": round(float(np.percentile(lats[w:], 95)), 2),
        }
        summ = _summarize_external(s, sys_name, recs, meta)
        _save_ext(out_dir, s, sys_name, summ, recs)
        _print_ext_summary(summ)
        if part_p.is_file():
            part_p.unlink()

        del corpus, items, layouts, chunks, texts, pools
        gc.collect()

    del rr
    gc.collect()
    torch.cuda.empty_cache()


def write_summary(out_dir: Path, sources: tuple[str, ...]) -> None:
    from eval_colbert_externals import _print_ext_summary

    agg: dict[str, Any] = {"benchmarks": {}}
    lock_p = out_dir / "dev1_lock.json"
    if lock_p.is_file():
        agg["locked"] = json.loads(lock_p.read_text("utf-8")).get("locked")
    print("\n================ SOTA HYBRID CHUNK RAG SUMMARY ================", flush=True)
    for s in sources:
        sdir = out_dir / s
        b = {}
        for sys_name in ("RAG_Hybrid_RRF", "RAG_Hybrid_Stage1", "RAG_Hybrid_Rerank06B", "RAG_Hybrid_Rerank4B"):
            p = sdir / f"{sys_name}.json"
            if p.is_file():
                d = json.loads(p.read_text("utf-8"))
                b[sys_name] = d
                _print_ext_summary(d)
        agg["benchmarks"][s] = b
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "SUMMARY.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_dir / 'SUMMARY.json'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("dev1", "stage1", "rr06", "rr4b", "all", "summary"), default="all")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "2026-11-30-esterni-rag-sota")
    p.add_argument("--sources", nargs="*", default=list(SOURCES))
    p.add_argument("--no-skip", action="store_true")
    p.add_argument("--skip-4b", action="store_true", help="Skip 4B reranker tier")
    args = p.parse_args(argv)

    sources = tuple(args.sources)
    if args.phase == "summary":
        write_summary(args.out_dir, sources)
        return 0

    from final_system import _process_priority
    from probe6_common import gpu_guard

    prio = _process_priority()
    print(f"Process priority: {prio}", flush=True)
    gpu_guard("eval_rag_sota_externals")

    skip_done = not args.no_skip
    lock_p = args.out_dir / "dev1_lock.json"
    if args.phase == "dev1" or not lock_p.is_file():
        locked = run_dev1_lock(args.out_dir)
        if args.phase == "dev1":
            return 0
    else:
        locked = json.loads(lock_p.read_text("utf-8"))["locked"]
        print(f"[LOADED DEV1 LOCK] {locked}", flush=True)

    if args.phase in ("stage1", "all"):
        run_external_stage1(args.out_dir, locked, sources, skip_done=skip_done)
    if args.phase in ("rr06", "all"):
        run_external_reranker(
            args.out_dir,
            locked,
            sources,
            model_name=RR06_MODEL,
            sys_name="RAG_Hybrid_Rerank06B",
            top_k=int(locked.get("rr06_top_k", 64)),
            batch_size=64,
            skip_done=skip_done,
        )
    if (args.phase == "rr4b") or (args.phase == "all" and not args.skip_4b):
        run_external_reranker(
            args.out_dir,
            locked,
            sources,
            model_name=RR4B_MODEL,
            sys_name="RAG_Hybrid_Rerank4B",
            top_k=int(locked.get("rr4b_top_k", 32)),
            batch_size=32,
            skip_done=skip_done,
        )
    write_summary(args.out_dir, sources)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
