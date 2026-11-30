"""Optional CPU (ONNX INT8) & GPU cross-encoder reranker with calibrated S1+S2 fusion.

Designed as an opt-in Stage 2 component (disabled by default; user decides whether to activate it).
Preserves Phase A's 2K budget diversity via:
  1. Calibrated ``S1 + S2`` score fusion (prevents document-routing collapse on near-duplicate docs
     and unseen languages).
  2. Length-sorted dynamic padding in ONNX Runtime CPU (eliminates padding waste with zero score change).
  3. Overlap-aware 2K greedy selection (defers >70% overlapping windows until after the 2K budget).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from ar.search.doc_router import clean_cover_excerpt
from ar.search.submodular_decoder import _insert_interval, _new_unique_tokens, robust_zscore


@dataclass(frozen=True)
class RerankerFusionConfig:
    """Calibrated hyperparameters for opt-in Stage-2 reranking (locked on dev1_sviluppo)."""

    top_k: int = 48
    max_length: int = 320
    s1_weight: float = 0.45
    s1_rank_scale: float = 10.0
    include_doc_header: bool = True
    doc_header_chars: int = 240
    budget_tokens: int = 2048
    overlap_defer_frac: float = 0.70
    len_penalty: float = 0.05


class CrossEncoderScorer(Protocol):
    def score(self, question: str, passages: Sequence[str], *, max_length: int = 320) -> np.ndarray: ...


class OnnxCrossEncoderReranker:
    """100% CPU ONNX Runtime (INT8/fp32) cross-encoder reranker with length-sorted micro-batching."""

    def __init__(
        self,
        ckpt_dir: Path | str,
        *,
        onnx_filename: str = "model_int8.onnx",
        n_threads: int = 8,
        batch_size: int = 16,
        local_files_only: bool = True,
    ) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        ckpt = Path(ckpt_dir)
        onnx_p = ckpt / onnx_filename
        if not onnx_p.is_file():
            raise FileNotFoundError(f"ONNX reranker file not found: {onnx_p}")

        self.ckpt_dir = ckpt
        self.onnx_path = onnx_p
        self.batch_size = max(1, int(batch_size))
        self.tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=local_files_only)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(n_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = [inp.name for inp in self.sess.get_inputs()]
        self.output_name = self.sess.get_outputs()[0].name

    def score(
        self,
        question: str,
        passages: Sequence[str],
        *,
        max_length: int = 320,
    ) -> np.ndarray:
        """Return raw cross-encoder logits ``[len(passages)]`` float32 on CPU."""
        n = len(passages)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        # Length-sort passages to minimize padding waste across heterogeneous window scales (L=3/6/12)
        order = sorted(range(n), key=lambda i: len(passages[i]))
        out = np.empty(n, dtype=np.float32)

        for start in range(0, n, self.batch_size):
            b_idx = order[start : start + self.batch_size]
            b_pass = [passages[i] for i in b_idx]
            enc = self.tok(
                [question] * len(b_pass),
                b_pass,
                padding=True,
                truncation=True,
                max_length=int(max_length),
                return_tensors="np",
            )
            feed = {k: enc[k].astype(np.int64, copy=False) for k in self.input_names if k in enc}
            logits = self.sess.run([self.output_name], feed)[0]
            vals = np.asarray(logits, dtype=np.float32).reshape(-1)
            for pos, orig_i in enumerate(b_idx):
                out[orig_i] = vals[pos]
        return out


class TorchCrossEncoderReranker:
    """Optional GPU/CPU PyTorch cross-encoder scorer (runs top-32 in ~12-18 ms on RTX 3090)."""

    def __init__(
        self,
        ckpt_dir: Path | str,
        *,
        device: str = "cuda",
        batch_size: int = 64,
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.batch_size = max(1, int(batch_size))
        self.tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=local_files_only)
        dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        self.mod = (
            AutoModelForSequenceClassification.from_pretrained(
                str(ckpt_dir), dtype=dtype, local_files_only=local_files_only
            )
            .eval()
            .to(self.device)
        )

    def score(
        self,
        question: str,
        passages: Sequence[str],
        *,
        max_length: int = 320,
    ) -> np.ndarray:
        import torch

        n = len(passages)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        order = sorted(range(n), key=lambda i: len(passages[i]))
        out = np.empty(n, dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, n, self.batch_size):
                b_idx = order[start : start + self.batch_size]
                b_pass = [passages[i] for i in b_idx]
                enc = self.tok(
                    [question] * len(b_pass),
                    b_pass,
                    padding=True,
                    truncation=True,
                    max_length=int(max_length),
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                vals = self.mod(**enc).logits.squeeze(-1).float().cpu().numpy().reshape(-1)
                for pos, orig_i in enumerate(b_idx):
                    out[orig_i] = vals[pos]
        return out


def _overlap_aware_order_2k(
    windows: Sequence[tuple[int, int, int]],
    scores: np.ndarray,
    *,
    budget_tokens: int = 2048,
    overlap_defer_frac: float = 0.70,
    len_penalty: float = 0.05,
) -> list[tuple[int, int, int]]:
    """Order reranked candidates preserving 2K unique-token diversity (defers >70% duplicates)."""
    m = len(windows)
    if m <= 1:
        return list(windows)

    selected_mask = np.zeros(m, dtype=bool)
    doc_intervals: dict[int, list[tuple[int, int]]] = {}
    selected: list[tuple[int, int, int]] = []
    budget_used = 0
    lengths = [max(1, int(w[2]) - int(w[1])) for w in windows]

    while len(selected) < m and budget_used < budget_tokens:
        best_i = -1
        best_u = -1e18
        fallback_i = -1
        fallback_u = -1e18

        for i in range(m):
            if selected_mask[i]:
                continue
            d, a, b = int(windows[i][0]), int(windows[i][1]), int(windows[i][2])
            ivs = doc_intervals.get(d)
            new_tok = lengths[i] if not ivs else _new_unique_tokens(a, b, ivs)
            ov_frac = 1.0 - (new_tok / float(lengths[i]))
            len_cost = float(len_penalty) * float(np.log2(max(new_tok, 64) / 128.0))
            u = float(scores[i]) - len_cost

            if ov_frac >= overlap_defer_frac:
                if u > fallback_u:
                    fallback_u = u
                    fallback_i = i
            else:
                if u > best_u:
                    best_u = u
                    best_i = i

        pick = best_i if best_i >= 0 else fallback_i
        if pick < 0:
            break
        selected_mask[pick] = True
        d, a, b = int(windows[pick][0]), int(windows[pick][1]), int(windows[pick][2])
        ivs = doc_intervals.get(d, [])
        budget_used += _new_unique_tokens(a, b, ivs)
        doc_intervals[d] = _insert_interval(ivs, a, b)
        selected.append((d, a, b))

    if len(selected) < m:
        rem = [i for i in range(m) if not selected_mask[i]]
        rem.sort(key=lambda i: (-float(scores[i]), i))
        for i in rem:
            w = windows[i]
            selected.append((int(w[0]), int(w[1]), int(w[2])))
    return selected


def build_doc_headers_cache(corpus: Any, *, max_chars: int = 240) -> list[str]:
    """Precompute compact cover/header strings once per corpus for fast reranker formatting."""
    return [clean_cover_excerpt(corpus.testi[did], max_chars=max_chars) for did in corpus.doc_ids]


def rerank_candidates_fused(
    question: str,
    candidates: Sequence[tuple[int, int, int]],
    corpus: Any,
    reranker: CrossEncoderScorer | None,
    *,
    layouts: dict[str, Any] | None = None,
    doc_headers: Sequence[str] | None = None,
    s1_scores: Sequence[float] | None = None,
    cfg: RerankerFusionConfig = RerankerFusionConfig(),
    attach_table_headers: bool = True,
) -> list[tuple[int, int, int]]:
    """Opt-in Stage-2 reranking with calibrated ``S1 + S2`` score fusion & overlap-aware 2K packing.

    When ``reranker is None``, acts as a zero-overhead pass-through (plus optional table headers).
    """
    from ar.search import colbert_long as CL

    cand_list = [(int(w[0]), int(w[1]), int(w[2])) for w in candidates]
    if reranker is None or not cand_list:
        return CL._attach_table_headers(cand_list, corpus, layouts) if attach_table_headers else cand_list

    k = min(int(cfg.top_k), len(cand_list))
    top_w = cand_list[:k]
    rest_w = cand_list[k:]

    if doc_headers is None and cfg.include_doc_header:
        doc_headers = build_doc_headers_cache(corpus, max_chars=int(cfg.doc_header_chars))

    passages: list[str] = []
    for d, a, b in top_w:
        body = CL.passage_text_for_reranker(
            corpus, (d, a, b), layouts=layouts, include_doc_title=False
        )
        if cfg.include_doc_header and doc_headers is not None and doc_headers[d]:
            passages.append(f"[Document: {doc_headers[d]}]\n{body}")
        else:
            passages.append(body)

    s2_raw = np.asarray(
        reranker.score(question, passages, max_length=int(cfg.max_length)), dtype=np.float64
    )
    z_s2 = robust_zscore(s2_raw)

    if cfg.s1_weight != 0.0:
        if s1_scores is not None and len(s1_scores) >= k:
            z_s1 = robust_zscore(np.asarray(s1_scores[:k], dtype=np.float64))
        else:
            # Smooth scale-invariant Stage-1 rank prior (preserves Phase A S_Bayes + BM25F + Submodular order!)
            ranks = np.arange(k, dtype=np.float64)
            s1_prior = 1.0 / (1.0 + ranks / max(float(cfg.s1_rank_scale), 1.0))
            z_s1 = robust_zscore(s1_prior)
        fused = z_s2 + float(cfg.s1_weight) * z_s1
    else:
        fused = z_s2

    if cfg.overlap_defer_frac < 1.0:
        ordered_top = _overlap_aware_order_2k(
            top_w,
            fused,
            budget_tokens=int(cfg.budget_tokens),
            overlap_defer_frac=float(cfg.overlap_defer_frac),
            len_penalty=float(cfg.len_penalty),
        )
    else:
        ord_i = np.argsort(-fused, kind="stable")
        ordered_top = [top_w[i] for i in ord_i.tolist()]

    out = ordered_top + rest_w
    if attach_table_headers:
        out = CL._attach_table_headers(out, corpus, layouts)
    return out
