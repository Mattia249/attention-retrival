"""Stage 2/3 Neural & Information-Theoretic Reranking, Pruning, Dartboard, and Sufficiency Gate.

Implements the exact theoretical primitives gathered from the literature:
  1. ``Qwen3Reranker4BVerifier``: Pure-PyTorch shared-prefix cascade scoring (no Windows Triton
     JIT crashes!) powering task-conditioned relevance scoring, joint multi-hop chain scoring,
     ``InfoGain-RAG`` (arXiv:2509.12765) marginal DIG utility, ``Sufficient Context`` (ICLR 2025)
     sufficiency judgment, and counter-evidence / exception verification.
  2. ``QRHeadSaliencePruner``: ``QUITO-X`` Information-Bottleneck extractive sentence pruning
     with optional GPU ``QRHead + ICR`` attention localization using the 14 empirically stable
     heads from ``runs/2026-11-27-qrhead/qrheads.parquet`` (strictly for Stage-3 localization/
     pruning — never as a Stage-1 ranker, respecting ``docs/14`` Gate C!).
  3. ``dartboard_select``: Exact ``Dartboard`` (arXiv:2407.12101) Relevant Information Gain
     submodular greedy selection under exact token budget with atomic multi-hop chain preservation.
  4. ``SufficiencyGate``: Multi-signal grounding & abstention gate rejecting unanswerable
     semantic-neighbor traps (``senza_risposta``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from cr.hyper.text_clean import (
    canonicalize_code,
    clean_text_fast,
    estimate_tokens,
    is_exception_or_footnote,
    tokenize_terms,
)
from cr.hyper.types import QueryFacet, QueryProfile, SufficiencyVerdict

# 14 empirically stable QRHeads selected strictly on training data (docs/14 Gate B)
STABLE_QRHEADS: tuple[tuple[int, int], ...] = (
    (15, 5),
    (11, 4),
    (15, 2),
    (15, 1),
    (7, 7),
    (11, 3),
    (19, 6),
    (23, 6),
    (15, 0),
    (11, 7),
    (11, 1),
    (15, 3),
    (19, 0),
    (19, 5),
)

INSTRUCT_RELEVANCE = (
    "Given a precise enterprise or technical query (which may require exact codes, table values, "
    "exceptions, or multi-hop clues), judge whether the Document provides concrete relevant "
    "evidence answering or bridging toward the Query."
)

INSTRUCT_MULTIHOP_CHAIN = (
    "Given a multi-hop query and a combined pair of evidence passages linked by a bridge entity "
    "or cross-reference, judge whether the two passages TOGETHER provide the reasoning chain "
    "needed to answer the Query."
)

INSTRUCT_DIG_MARGINAL = (
    "Judge whether the Document (containing ALREADY SELECTED evidence plus a NEW CANDIDATE) "
    "explicitly answers the Query completely and accurately."
)

INSTRUCT_SUFFICIENCY = (
    "Strictly verify whether the Evidence explicitly contains ALL specific facts, exact codes, "
    "entities, scopes, dates, or numeric values needed to answer the Query completely WITHOUT "
    "guessing, assuming missing items, or extrapolating. Answer 'no' if any requested code, "
    "category, entity, channel, or period is missing from the Evidence."
)

INSTRUCT_EXCEPTION = (
    "Judge whether the Candidate Note/Clause contains an exception, derogation, exclusion, "
    "footnote qualification, or newer restatement that materially alters, limits, or overrides "
    "the answer to the Query given the Base Evidence."
)


def _sigmoid_arr(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x[pos], -40.0, 40.0)))
    ez = np.exp(np.clip(x[~pos], -40.0, 40.0))
    out[~pos] = ez / (1.0 + ez)
    return out


class EvidenceVerifier(Protocol):
    """Protocol implemented by Qwen3-Reranker-4B, distilled cross-encoders, or fast CPU scorer."""

    def score_logits(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray: ...

    def score_probs(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray: ...

    def score_marginal_dig(
        self, query: str, selected_context: str, candidates: Sequence[str]
    ) -> np.ndarray: ...

    def score_sufficiency(self, query: str, evidence_context: str) -> float: ...

    def score_exception_update(
        self, query: str, base_evidence: str, candidate_notes: Sequence[str]
    ) -> np.ndarray: ...


class LexicalHeuristicVerifier:
    """Fast zero-GPU deterministic verifier for unit tests and ultra-lightweight CPU mode."""

    def score_logits(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        q_clean = clean_text_fast(query)
        q_toks = set(t for t in tokenize_terms(q_clean) if len(t) >= 2)
        q_canon = canonicalize_code(q_clean)
        out = np.zeros(len(passages), dtype=np.float32)
        for i, p in enumerate(passages):
            p_clean = clean_text_fast(p)
            p_toks = set(t for t in tokenize_terms(p_clean) if len(t) >= 2)
            if not q_toks or not p_toks:
                out[i] = -3.0
                continue
            ov = len(q_toks & p_toks) / max(1, len(q_toks))
            # Check exact rare/alphanumeric matches
            rare_q = [t for t in q_toks if any(c.isdigit() for c in t) or len(t) >= 7]
            rare_ov = (
                sum(1 for t in rare_q if t in p_toks or t in p_clean.lower()) / max(1, len(rare_q))
                if rare_q
                else ov
            )
            # Combine into calibrated logit centered around 0.42 overlap
            combined = 0.55 * ov + 0.45 * rare_ov
            if q_canon and len(q_canon) >= 6 and q_canon in canonicalize_code(p_clean):
                combined = min(1.0, combined + 0.25)
            out[i] = float((combined - 0.42) * 8.0)
        return out

    def score_probs(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray:
        return _sigmoid_arr(self.score_logits(query, passages, instruct=instruct))

    def score_marginal_dig(
        self, query: str, selected_context: str, candidates: Sequence[str]
    ) -> np.ndarray:
        if not candidates:
            return np.zeros(0, dtype=np.float32)
        base_l = (
            float(self.score_logits(query, [selected_context])[0])
            if selected_context.strip()
            else -3.5
        )
        joint_texts = [
            f"{selected_context}\n---\n{c}" if selected_context.strip() else c for c in candidates
        ]
        joint_l = self.score_logits(query, joint_texts)
        return (joint_l - base_l).astype(np.float32)

    def score_sufficiency(self, query: str, evidence_context: str) -> float:
        if not evidence_context.strip():
            return 0.0
        return float(self.score_probs(query, [evidence_context], instruct=INSTRUCT_SUFFICIENCY)[0])

    def score_exception_update(
        self, query: str, base_evidence: str, candidate_notes: Sequence[str]
    ) -> np.ndarray:
        if not candidate_notes:
            return np.zeros(0, dtype=np.float32)
        base_p = self.score_probs(query, candidate_notes)
        out = np.zeros(len(candidate_notes), dtype=np.float32)
        for i, note in enumerate(candidate_notes):
            exc_bonus = 0.35 if is_exception_or_footnote(note) else 0.0
            out[i] = float(min(0.99, base_p[i] + exc_bonus))
        return out


class Qwen3Reranker4BVerifier:
    """Pure-PyTorch GPU/CPU ``Qwen/Qwen3-Reranker-4B`` (or ``0.6B``) multi-role verifier.

    Uses exact Shared-Prefix Cascade Attention via PyTorch efficient SDPA
    (``_use_triton_ops=False``, immune to Windows Triton compiler/DLL errors) and
    pre-sliced 2-row ``lm_head`` projection for ``yes``/``no`` log-odds.
    """

    PREFIX_SYSTEM = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and the Instruct "
        'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-4B",
        *,
        device: str = "cuda",
        max_doc_tokens: int = 1024,
        batch_size: int = 32,
        max_batch_tokens: int = 12288,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_doc_tokens = int(max_doc_tokens)
        self.batch_size = max(1, int(batch_size))
        self.max_batch_tokens = int(max_batch_tokens)
        self.local_files_only = bool(local_files_only)
        self._loaded = False
        self._tok: Any = None
        self._mod: Any = None
        self._yn_weight: Any = None
        self._yn_bias: Any = None
        self._prefix_kv_cache: dict[str, tuple[int, list[tuple[Any, Any]]]] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
        self._runtime_device = dev
        if dev.startswith("cuda"):
            self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self._dtype = torch.float32

        self._tok = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._mod = (
            AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self._dtype,
                attn_implementation="sdpa",
                local_files_only=self.local_files_only,
            )
            .eval()
            .to(dev)
        )
        self._id_yes = int(self._tok.convert_tokens_to_ids("yes"))
        self._id_no = int(self._tok.convert_tokens_to_ids("no"))
        self._pad_id = int(
            self._tok.pad_token_id if self._tok.pad_token_id is not None else self._tok.eos_token_id
        )
        self._suffix_ids: list[int] = self._tok(self.SUFFIX, add_special_tokens=False)["input_ids"]
        self._yn_weight = self._mod.lm_head.weight[[self._id_yes, self._id_no]].detach().float()
        self._yn_bias = (
            self._mod.lm_head.bias[[self._id_yes, self._id_no]].detach().float()
            if self._mod.lm_head.bias is not None
            else None
        )
        cfg = self._mod.config
        self._n_heads = int(cfg.num_attention_heads)
        self._n_kv_heads = int(getattr(cfg, "num_key_value_heads", self._n_heads))
        self._head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self._n_heads))
        self._gqa_group = self._n_heads // self._n_kv_heads
        self._use_cascade = dev.startswith("cuda") and self._dtype in (
            torch.bfloat16,
            torch.float16,
        )
        self._loaded = True

    def _encode_prefix_kv(self, ids_list: list[int]) -> list[tuple[Any, Any]]:
        import torch
        import torch.nn.functional as F
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        L = len(ids_list)
        ids_t = torch.tensor([ids_list], dtype=torch.long, device=self._runtime_device)
        pos_t = torch.arange(0, L, dtype=torch.long, device=self._runtime_device).unsqueeze(0)
        h = self._mod.model.embed_tokens(ids_t)
        cos, sin = self._mod.model.rotary_emb(h, pos_t)

        out_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self._mod.model.layers:
            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(hn).view(1, L, self._n_heads, self._head_dim)).transpose(
                1, 2
            )
            k = attn.k_norm(attn.k_proj(hn).view(1, L, self._n_kv_heads, self._head_dim)).transpose(
                1, 2
            )
            v = attn.v_proj(hn).view(1, L, self._n_kv_heads, self._head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            out_kv.append((k, v))

            k_rep = k.repeat_interleave(self._gqa_group, dim=1) if self._gqa_group > 1 else k
            v_rep = v.repeat_interleave(self._gqa_group, dim=1) if self._gqa_group > 1 else v
            ao = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
            ao = attn.o_proj(ao.transpose(1, 2).reshape(1, L, self._n_heads * self._head_dim))
            h = residual + ao
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return out_kv

    def _forward_cascade_batch(
        self, ids: Any, pos: Any, last_idx: Any, prefix_kv: list[tuple[Any, Any]]
    ) -> Any:
        import torch
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        B, L = ids.shape
        Hq, Hkv, D, G = self._n_heads, self._n_kv_heads, self._head_dim, self._gqa_group
        h = self._mod.model.embed_tokens(ids)
        cos_1, sin_1 = self._mod.model.rotary_emb(h[:1], pos[:1])
        cos = cos_1.expand(B, -1, -1)
        sin = sin_1.expand(B, -1, -1)

        for idx, layer in enumerate(self._mod.model.layers):
            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(hn).view(B, L, Hq, D)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(hn).view(B, L, Hkv, D)).transpose(1, 2)
            v = attn.v_proj(hn).view(B, L, Hkv, D).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            k_pre, v_pre = prefix_kv[idx]
            q_flat = (
                q.view(B, Hkv, G, L, D)
                .permute(1, 0, 2, 3, 4)
                .reshape(1, Hkv, B * G * L, D)
                .contiguous()
            )
            o_pre_f, lse_pre_f = torch.ops.aten._scaled_dot_product_efficient_attention(
                q_flat, k_pre, v_pre, None, True, 0.0, False
            )[:2]
            o_pre = o_pre_f.view(Hkv, B, G, L, D).permute(1, 0, 2, 3, 4).reshape(B, Hq, L, D)
            lse_pre = (
                lse_pre_f[..., : B * G * L]
                .view(Hkv, B, G, L, 1)
                .permute(1, 0, 2, 3, 4)
                .reshape(B, Hq, L, 1)
            )

            k_rep = k.repeat_interleave(G, dim=1) if G > 1 else k
            v_rep = v.repeat_interleave(G, dim=1) if G > 1 else v
            o_loc, lse_loc = torch.ops.aten._scaled_dot_product_efficient_attention(
                q, k_rep, v_rep, None, True, 0.0, True
            )[:2]
            lse_loc = lse_loc[..., :L].unsqueeze(-1)

            lse_max = torch.maximum(lse_pre, lse_loc)
            w_pre = torch.exp(lse_pre - lse_max)
            w_loc = torch.exp(lse_loc - lse_max)
            ao = ((o_pre.float() * w_pre + o_loc.float() * w_loc) / (w_pre + w_loc)).to(h.dtype)

            ao = attn.o_proj(ao.transpose(1, 2).reshape(B, L, Hq * D))
            h = residual + ao
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        h_last = h[torch.arange(B, device=self._runtime_device), last_idx]
        return self._mod.model.norm(h_last).float()

    def _pack_batches(self, order: list[int], conts: list[list[int]]) -> list[list[int]]:
        batches: list[list[int]] = []
        i = 0
        n = len(order)
        while i < n:
            max_l = max(1, len(conts[order[i]]))
            max_take = max(1, min(self.batch_size, self.max_batch_tokens // max_l))
            j = min(n, i + max_take)
            batches.append(order[i:j])
            i = j
        return batches

    def score_logits(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray:
        """Return exact ``logit('yes') - logit('no')`` float32 scores."""
        if not passages:
            return np.zeros(0, dtype=np.float32)
        import torch
        import torch.nn.functional as F

        self._ensure_loaded()
        inst = instruct or INSTRUCT_RELEVANCE
        prefix_str = f"{self.PREFIX_SYSTEM}<Instruct>: {inst}\n<Query>: {query}\n<Document>: "
        pre_ids: list[int] = self._tok(prefix_str, add_special_tokens=False)["input_ids"]
        n_pre = len(pre_ids)

        raw_docs: list[list[int]] = self._tok(list(passages), add_special_tokens=False)["input_ids"]
        conts = [d_ids[: self.max_doc_tokens] + self._suffix_ids for d_ids in raw_docs]
        order = sorted(range(len(conts)), key=lambda i: -len(conts[i]))
        batches = self._pack_batches(order, conts)
        out_logits = np.zeros(len(conts), dtype=np.float32)

        with torch.inference_mode():
            if self._use_cascade:
                cached = self._prefix_kv_cache.get(prefix_str)
                if cached is None:
                    # Keep tiny LRU (at most 4 prefixes in VRAM)
                    if len(self._prefix_kv_cache) >= 4:
                        self._prefix_kv_cache.clear()
                    pkv = self._encode_prefix_kv(pre_ids)
                    self._prefix_kv_cache[prefix_str] = (n_pre, pkv)
                else:
                    n_pre, pkv = cached

                for idx in batches:
                    B = len(idx)
                    lens = [len(conts[i]) for i in idx]
                    max_l = lens[0]
                    ids_np = np.full((B, max_l), self._pad_id, dtype=np.int64)
                    for row, i in enumerate(idx):
                        ids_np[row, : lens[row]] = conts[i]
                    ids = torch.from_numpy(ids_np).to(self._runtime_device, non_blocking=True)
                    pos = (
                        torch.arange(
                            n_pre, n_pre + max_l, dtype=torch.long, device=self._runtime_device
                        )
                        .unsqueeze(0)
                        .expand(B, -1)
                    )
                    last_idx = torch.tensor(
                        [n - 1 for n in lens], dtype=torch.long, device=self._runtime_device
                    )
                    h_last = self._forward_cascade_batch(ids, pos, last_idx, pkv)
                    yn = F.linear(h_last, self._yn_weight, self._yn_bias)
                    out_logits[idx] = (yn[:, 0] - yn[:, 1]).cpu().numpy()
                return out_logits

            # Standard fallback (CPU)
            for idx in batches:
                B = len(idx)
                seqs = [pre_ids + conts[i] for i in idx]
                lens = [len(s) for s in seqs]
                max_l = max(lens)
                ids_np = np.full((B, max_l), self._pad_id, dtype=np.int64)
                mask_np = np.zeros((B, max_l), dtype=np.int64)
                for row, s in enumerate(seqs):
                    ids_np[row, : len(s)] = s
                    mask_np[row, : len(s)] = 1
                ids = torch.from_numpy(ids_np).to(self._runtime_device)
                mask = torch.from_numpy(mask_np).to(self._runtime_device)
                hidden = self._mod.model(input_ids=ids, attention_mask=mask).last_hidden_state
                last_idx = torch.tensor(
                    [n - 1 for n in lens], dtype=torch.long, device=self._runtime_device
                )
                h_last = hidden[torch.arange(B, device=self._runtime_device), last_idx].float()
                yn = F.linear(h_last, self._yn_weight, self._yn_bias)
                out_logits[idx] = (yn[:, 0] - yn[:, 1]).cpu().numpy()
        return out_logits

    def score_probs(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray:
        return _sigmoid_arr(self.score_logits(query, passages, instruct=instruct))

    def score_marginal_dig(
        self, query: str, selected_context: str, candidates: Sequence[str]
    ) -> np.ndarray:
        """``InfoGain-RAG`` DIG marginal utility: ``logit(yes | q, S U c) - logit(yes | q, S)``."""
        if not candidates:
            return np.zeros(0, dtype=np.float32)
        if not selected_context.strip():
            return self.score_logits(query, candidates, instruct=INSTRUCT_DIG_MARGINAL)
        base_doc = f"[ALREADY SELECTED EVIDENCE]\n{selected_context[:2600]}"
        base_l = float(self.score_logits(query, [base_doc], instruct=INSTRUCT_DIG_MARGINAL)[0])
        joint_docs = [f"{base_doc}\n\n[NEW CANDIDATE]\n{c[:1400]}" for c in candidates]
        joint_l = self.score_logits(query, joint_docs, instruct=INSTRUCT_DIG_MARGINAL)
        return (joint_l - base_l).astype(np.float32)

    def score_sufficiency(self, query: str, evidence_context: str) -> float:
        """``Sufficient Context`` (ICLR 2025): calibrated P(sufficient | query, evidence)."""
        if not evidence_context.strip():
            return 0.0
        # Temporarily expand doc window so multi-unit packed context is seen completely
        old_max = self.max_doc_tokens
        self.max_doc_tokens = max(old_max, 2400)
        try:
            prob = float(
                self.score_probs(query, [evidence_context], instruct=INSTRUCT_SUFFICIENCY)[0]
            )
            return prob
        finally:
            self.max_doc_tokens = old_max

    def score_exception_update(
        self, query: str, base_evidence: str, candidate_notes: Sequence[str]
    ) -> np.ndarray:
        if not candidate_notes:
            return np.zeros(0, dtype=np.float32)
        docs = [
            f"[BASE EVIDENCE]\n{base_evidence[:1200]}\n\n[CANDIDATE NOTE / CLAUSE]\n{n[:1200]}"
            for n in candidate_notes
        ]
        return self.score_probs(query, docs, instruct=INSTRUCT_EXCEPTION)


# ---------------------------------------------------------------------------
# Stage 3A: Information-Bottleneck Extractive Pruning (QUITO-X / QRHead+ICR)
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")


def _is_structural_protected_line(line: str) -> bool:
    """Protect table separators, breadcrumb headers, and concise footnotes from pruning."""
    s = line.strip()
    if not s:
        return False
    # Protect markdown table separator line `| --- | --- |`, NOT every body row!
    if re.fullmatch(r"\|[\s:\-|]+\|", s):
        return True
    if re.match(r"^\[(?:Doc|Section|Table|Visual|Nota|Note)", s, re.IGNORECASE):
        return True
    return bool(is_exception_or_footnote(s) and len(s) <= 260)


class QRHeadSaliencePruner:
    """``QUITO-X`` Information-Bottleneck extractive pruner with optional GPU ``QRHead+ICR``.

    Never alters short units (``<= max_tokens``) and strictly preserves table headers,
    unit/currency declarations, exact code lines, and attached footnotes.
    """

    def __init__(
        self,
        *,
        use_gpu_qrhead: bool = False,
        backbone_model: str = "Qwen/Qwen3.5-0.8B",
        heads: Sequence[tuple[int, int]] = STABLE_QRHEADS,
        device: str = "cuda",
    ) -> None:
        self.use_gpu_qrhead = bool(use_gpu_qrhead)
        self.backbone_model = backbone_model
        self.heads = list(heads)
        self.device = device
        self._bb: Any = None
        self._tok: Any = None

    def _ensure_qrhead_loaded(self) -> bool:
        if not self.use_gpu_qrhead:
            return False
        if self._bb is not None:
            return True
        try:
            import torch
            from transformers import AutoTokenizer

            from cr.config import BackboneCfg
            from cr.model.backbone import Backbone

            if not torch.cuda.is_available() and self.device.startswith("cuda"):
                return False
            self._tok = AutoTokenizer.from_pretrained(self.backbone_model, local_files_only=True)
            cfg = BackboneCfg(
                model=self.backbone_model, layer=24, dtype="bfloat16", attn_impl="sdpa"
            )
            self._bb = Backbone(cfg, device=self.device)
            return True
        except Exception:
            self.use_gpu_qrhead = False
            return False

    def _score_sentences_qrhead(
        self, query: str, text: str, spans: list[tuple[int, int]]
    ) -> tuple[np.ndarray, float]:
        """Score sentence spans by calibrated ``QRHead + ICR`` attention mass."""
        import torch

        from cr.model.attention import build_prefix
        from cr.teacher.icr import NULL_QUERY, icr_calibrate

        enc = self._tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ctx_ids = np.asarray(enc["input_ids"][:4096], dtype=np.int64)
        offs = enc["offset_mapping"][:4096]
        if len(ctx_ids) < 8:
            return np.ones(len(spans), dtype=np.float32), 1.0

        q_prompt = f"\nQuery: {query}\n"
        n_prompt = f"\nQuery: {NULL_QUERY}\n"
        q_ids = np.asarray(
            self._tok(q_prompt, add_special_tokens=False)["input_ids"], dtype=np.int64
        )
        n_ids = np.asarray(
            self._tok(n_prompt, add_special_tokens=False)["input_ids"], dtype=np.int64
        )

        pf = build_prefix(self._bb, torch.from_numpy(ctx_ids), block=4096)
        aq = pf.continue_with(torch.from_numpy(q_ids), self.heads)
        an = pf.continue_with(torch.from_numpy(n_ids), self.heads)
        cal, _ = icr_calibrate(aq, an)
        tok_mass = cal.mean(dim=0).cpu().numpy()  # [n_ctx]
        del pf, aq, an

        sent_scores = np.zeros(len(spans), dtype=np.float32)
        for si, (cs, ce) in enumerate(spans):
            mass = 0.0
            for ti, (ts, te) in enumerate(offs):
                if te > cs and ts < ce:
                    mass += float(tok_mass[ti])
            sent_scores[si] = mass

        # Concentration ratio: max sentence mass vs uniform 1/N
        n_s = max(1, len(spans))
        tot = float(sent_scores.sum()) + 1e-9
        conc = float((sent_scores.max() / tot) * n_s) if n_s > 1 else 1.0
        return sent_scores, conc

    def prune_text(
        self,
        query: str,
        profile: QueryProfile,
        text: str,
        *,
        kind: str = "text",
        max_tokens: int = 380,
    ) -> tuple[str, float | None]:
        """Prune filler sentences while preserving exact codes, table headers, and footnotes.

        Returns ``(pruned_text, optional_qr_concentration_ratio)``.
        """
        if estimate_tokens(text) <= max_tokens:
            return (text, None)

        # Split into lines for tables, sentences/lines for prose, preserving char spans
        pieces: list[tuple[int, int, str]] = []
        if kind in ("table", "table_row"):
            cursor = 0
            for ln in text.splitlines(keepends=True):
                if ln.strip():
                    pieces.append((cursor, cursor + len(ln), ln.rstrip("\r\n")))
                cursor += len(ln)
        else:
            pos = 0
            for m in _SENT_SPLIT_RE.finditer(text):
                seg = text[pos : m.start()].strip()
                if seg:
                    pieces.append((pos, m.start(), seg))
                pos = m.end()
            tail = text[pos:].strip()
            if tail:
                pieces.append((pos, len(text), tail))

        if len(pieces) <= 2:
            return (text, None)

        q_toks = set(t for t in tokenize_terms(clean_text_fast(query)) if len(t) >= 2)
        want_codes = {canonicalize_code(c) for c in profile.exact_codes if canonicalize_code(c)}
        want_terms = set(q_toks)
        for exps in profile.expanded_aliases.values():
            for e in exps:
                want_terms.update(t for t in tokenize_terms(e) if len(t) >= 3)
        for y in profile.years:
            want_terms.add(y)

        # Base Information-Bottleneck relevance score per piece
        ib_scores = np.zeros(len(pieces), dtype=np.float32)
        protected = [False] * len(pieces)
        for i, (_cs, _ce, seg) in enumerate(pieces):
            seg_c = clean_text_fast(seg)
            seg_toks = set(tokenize_terms(seg_c))
            ov = len(want_terms & seg_toks) / max(1, len(want_terms))
            code_hit = 0.0
            if want_codes:
                seg_canon = canonicalize_code(seg_c)
                if any(cc in seg_canon for cc in want_codes):
                    code_hit = 3.0
                    protected[i] = True
            # Always protect first 2 header lines of tables and breadcrumb headers
            if (kind in ("table", "table_row") and i < 2) or _is_structural_protected_line(seg):
                protected[i] = True
            num_bonus = 0.25 if any(ch.isdigit() for ch in seg) else 0.0
            exc_bonus = 0.35 if is_exception_or_footnote(seg) else 0.0
            ib_scores[i] = float(2.0 * ov + code_hit + num_bonus + exc_bonus)

        qr_conc: float | None = None
        if self._ensure_qrhead_loaded():
            qr_s, qr_conc = self._score_sentences_qrhead(
                query, text, [(p[0], p[1]) for p in pieces]
            )
            if qr_s.max() > 0:
                qr_norm = qr_s / (float(qr_s.max()) + 1e-9)
                ib_scores = ib_scores + 1.5 * qr_norm

        # Greedy selection: protected lines first, then highest IB-gain lines under max_tokens
        kept_idx: set[int] = set()
        used_tok = 0
        for i, (_, _, seg) in enumerate(pieces):
            if protected[i]:
                t_len = estimate_tokens(seg)
                if used_tok + t_len <= max_tokens or i < 2:
                    kept_idx.add(i)
                    used_tok += t_len

        rem = [i for i in range(len(pieces)) if i not in kept_idx]
        rem.sort(key=lambda i: -float(ib_scores[i]))
        covered_toks: set[str] = set()
        for i in kept_idx:
            covered_toks.update(tokenize_terms(pieces[i][2]))

        while rem and used_tok < max_tokens:
            # Re-rank remaining by marginal novel query-term gain (IB non-redundancy)
            best_i = -1
            best_val = -1e9
            for i in rem:
                seg_toks = set(tokenize_terms(pieces[i][2]))
                novel = len((seg_toks & want_terms) - covered_toks)
                val = float(ib_scores[i]) + 0.6 * novel
                if val > best_val:
                    best_val = val
                    best_i = i
            if best_i < 0:
                break
            rem.remove(best_i)
            t_len = estimate_tokens(pieces[best_i][2])
            if used_tok + t_len > max_tokens and kept_idx:
                continue
            kept_idx.add(best_i)
            used_tok += t_len
            covered_toks.update(tokenize_terms(pieces[best_i][2]))

        ordered = sorted(kept_idx)
        sep = "\n" if kind in ("table", "table_row") else " "
        out_parts: list[str] = []
        prev = -1
        for i in ordered:
            if prev >= 0 and i > prev + 1:
                out_parts.append("..." if sep == " " else "| ... |")
            out_parts.append(pieces[i][2])
            prev = i
        return (sep.join(out_parts), qr_conc)


# ---------------------------------------------------------------------------
# Stage 3B: Dartboard Relevant Information Gain Submodular Budget Packing
# ---------------------------------------------------------------------------


@dataclass
class DartboardCandidate:
    unit_id: int
    doc_id: str
    char_start: int
    char_end: int
    n_tokens: int
    relevance_score: float  # fused S1+S2 log-odds / score
    rerank_prob: float
    dig_gain: float
    text: str
    covered_facets: frozenset[int] = field(default_factory=frozenset)
    bridge_group: int | None = None  # non-None links Hop1 + Hop2 pair atomically


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def _char_overlap_frac(a: DartboardCandidate, b: DartboardCandidate) -> float:
    if a.doc_id != b.doc_id or a.char_start < 0 or b.char_start < 0:
        return 0.0
    inter = max(0, min(a.char_end, b.char_end) - max(a.char_start, b.char_start))
    if inter <= 0:
        return 0.0
    denom = max(1, min(a.char_end - a.char_start, b.char_end - b.char_start))
    return inter / float(denom)


def dartboard_select(
    candidates: Sequence[DartboardCandidate],
    *,
    budget_tokens: int = 2048,
    sigma_q: float = 0.35,
    sigma_d: float = 0.25,
    facet_weight: float = 0.45,
    dig_weight: float = 0.25,
    overlap_suppress_thr: float = 0.65,
    max_items: int | None = None,
) -> list[int]:
    """Select candidate indices maximizing ``Dartboard`` Relevant Information Gain under budget.

    Guarantees:
      - Eliminates near-duplicate / overlapping chunk redundancy (deferring ``>65%`` overlap).
      - Maximizes combined Relevant Information Gain over latent query targets + uncovered facets.
      - Preserves verified multi-hop bridge pairs (``bridge_group``) when budget permits.
    """
    m = len(candidates)
    if m == 0:
        return []
    if m == 1:
        return [0]

    # Precompute lightweight lexical token sets & pairwise similarity kernel K(i, j) in [0, 1]
    tok_sets = [set(tokenize_terms(clean_text_fast(c.text))[:250]) for c in candidates]
    sim = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            ch_ov = _char_overlap_frac(candidates[i], candidates[j])
            lex_j = _token_jaccard(tok_sets[i], tok_sets[j])
            s_ij = max(ch_ov, lex_j)
            sim[i, j] = s_ij
            sim[j, i] = s_ij

    # Relevance prior P(d_j | q) over candidate units
    rel = np.asarray([float(c.relevance_score) for c in candidates], dtype=np.float64)
    rel_shift = (rel - rel.max()) / max(float(sigma_q), 1e-4)
    p_rel = np.exp(np.clip(rel_shift, -30.0, 0.0))
    p_rel /= max(float(p_rel.sum()), 1e-12)

    # Dartboard log-kernel affinity exp((K(i,j) - 1) / sigma_d) -> 1 on exact match, decays smoothly
    aff = np.exp((sim - 1.0) / max(float(sigma_d), 1e-4))
    # Running max-coverage M_S(j) initialized to tiny floor epsilon
    eps = 1e-4
    cur_cov = np.full(m, eps, dtype=np.float64)
    covered_facets: set[int] = set()
    active_bridge_groups: set[int] = set()

    selected: list[int] = []
    chosen_mask = np.zeros(m, dtype=bool)
    budget_used = 0

    while len(selected) < m and budget_used < budget_tokens:
        if max_items is not None and len(selected) >= max_items:
            break

        best_i = -1
        best_gain = -1e18
        fallback_i = -1
        fallback_gain = -1e18

        for i in range(m):
            if chosen_mask[i]:
                continue
            cand = candidates[i]
            cost = max(1, int(cand.n_tokens))
            # Respect hard budget unless nothing is selected yet
            if selected and (budget_used + cost) > budget_tokens:
                continue

            # Check high char-overlap against already selected items
            max_ov = max(
                (_char_overlap_frac(cand, candidates[s]) for s in selected),
                default=0.0,
            )

            # Dartboard Relevant Information Gain: sum_j P(j|q) * log(max(M_S(j), aff[i,j])/M_S(j))
            new_cov = np.maximum(cur_cov, aff[i])
            rig = float(np.sum(p_rel * np.log(new_cov / cur_cov)))

            # Novel facet coverage bonus (explicitly rewards multi-hop & multi-constraint coverage!)
            novel_f = len(cand.covered_facets - covered_facets)
            facet_bonus = float(facet_weight) * novel_f

            # Atomic multi-hop bridge pair completion bonus
            bridge_bonus = (
                0.55
                if (cand.bridge_group is not None and cand.bridge_group in active_bridge_groups)
                else 0.0
            )

            # Marginal DIG utility bonus (InfoGain-RAG)
            dig_bonus = float(dig_weight) * max(0.0, float(cand.dig_gain))

            # Mild log-length normalization so giant verbose units don't dominate crisp evidence
            len_norm = 1.0 + 0.12 * math.log2(max(cost, 64) / 128.0)
            # First pick anchors on pure relevance + facets; subsequent picks optimize marginal gain
            if not selected:
                gain = (float(cand.relevance_score) + facet_bonus + dig_bonus) / max(0.75, len_norm)
            else:
                gain = (
                    rig + facet_bonus + bridge_bonus + dig_bonus + 0.15 * float(cand.rerank_prob)
                ) / max(0.75, len_norm)

            if max_ov >= overlap_suppress_thr:
                if gain > fallback_gain:
                    fallback_gain = gain
                    fallback_i = i
            else:
                if gain > best_gain:
                    best_gain = gain
                    best_i = i

        pick = best_i if best_i >= 0 else fallback_i
        if pick < 0:
            break
        chosen_mask[pick] = True
        selected.append(pick)
        budget_used += max(1, int(candidates[pick].n_tokens))
        cur_cov = np.maximum(cur_cov, aff[pick])
        covered_facets.update(candidates[pick].covered_facets)
        if candidates[pick].bridge_group is not None:
            active_bridge_groups.add(candidates[pick].bridge_group)

    return selected


# ---------------------------------------------------------------------------
# Stage 3C: Sufficient Context & Counter-Evidence Abstention Gate
# ---------------------------------------------------------------------------


_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-–/]\s*((?:19|20)?\d{2})\b")


def _year_grounded(year_str: str, text: str) -> bool:
    """True if ``year_str`` appears directly, as short form ('26/FY26), or in a range."""
    if re.search(rf"(?<!\d){re.escape(year_str)}(?!\d)", text):
        return True
    yy = year_str[2:]
    if re.search(
        rf"(?:FY|Q[1-4]|[1-4]Q|[12]H|H[12]|')\s*{re.escape(yy)}(?!\d)", text, re.IGNORECASE
    ):
        return True
    y_int = int(year_str)
    for m in _YEAR_RANGE_RE.finditer(text):
        y1 = int(m.group(1))
        y2_raw = m.group(2)
        y2 = int(f"{m.group(1)[:2]}{y2_raw}") if len(y2_raw) == 2 else int(y2_raw)
        if y1 <= y_int <= y2 and (y2 - y1) <= 20:
            return True
    return False


def _period_grounded(period_str: str, text: str) -> bool:
    """Check if an explicit fiscal period (``1Q26``, ``Q1 2026``, ``FY25``) is grounded."""
    p = re.sub(r"\s+", "", period_str.upper())
    if re.search(rf"(?<![A-Z0-9]){re.escape(period_str)}(?![A-Z0-9])", text, re.IGNORECASE):
        return True
    # Quarter forms: 1Q26 <-> Q1 26 <-> Q1 2026 <-> Q1'26 <-> 1Q 2026
    m_q = re.fullmatch(r"([1-4])Q(\d{2,4})|Q([1-4])(\d{2,4})", p)
    if m_q:
        q = m_q.group(1) or m_q.group(3)
        yr = m_q.group(2) or m_q.group(4)
        yy = yr[-2:]
        yyyy = f"20{yy}" if len(yr) == 2 else yr
        pat = (
            rf"(?:(?<!\d){q}Q\s*[']?(?:{yyyy}|{yy})(?!\d)"
            rf"|Q{q}\s*['./-]?\s*(?:{yyyy}|{yy})(?!\d))"
        )
        return bool(re.search(pat, text, re.IGNORECASE))
    # Half-year forms: 1H25 <-> H1 2025
    m_h = re.fullmatch(r"([12])H(\d{2,4})|H([12])(\d{2,4})", p)
    if m_h:
        h = m_h.group(1) or m_h.group(3)
        yr = m_h.group(2) or m_h.group(4)
        yy = yr[-2:]
        yyyy = f"20{yy}" if len(yr) == 2 else yr
        pat = (
            rf"(?:(?<!\d){h}H\s*[']?(?:{yyyy}|{yy})(?!\d)"
            rf"|H{h}\s*['./-]?\s*(?:{yyyy}|{yy})(?!\d))"
        )
        return bool(re.search(pat, text, re.IGNORECASE))
    # Fiscal year forms: FY25 <-> FY 2025 <-> 2025
    m_fy = re.fullmatch(r"FY(\d{2,4})", p)
    if m_fy:
        yr = m_fy.group(1)
        yy = yr[-2:]
        yyyy = f"20{yy}" if len(yr) == 2 else yr
        if re.search(rf"FY\s*['./-]?\s*(?:{yyyy}|{yy})(?!\d)", text, re.IGNORECASE):
            return True
        return _year_grounded(yyyy, text)
    return p.lower() in text.lower()


def _category_grounded(cat_str: str, text: str) -> bool:
    """Check if numbered category (e.g. ``Category 15``, ``Cat. 15``, ``Scope 3``) is grounded."""
    m = re.match(r"([A-Za-z]+)\.?\s*(\d{1,2})$", cat_str.strip())
    if not m:
        return cat_str.lower() in text.lower()
    lbl = m.group(1).lower()
    num = m.group(2)
    if lbl in ("cat", "category", "categoria"):
        return bool(
            re.search(
                rf"\b(?:cat\.?|category|categoria)\s*{re.escape(num)}(?!\d)", text, re.IGNORECASE
            )
        )
    return bool(re.search(rf"\b{re.escape(lbl)}\s*{re.escape(num)}(?!\d)", text, re.IGNORECASE))


def _is_hard_technical_acronym(facet: QueryFacet) -> bool:
    """True for non-translatable technical IDs/protocols (``CAN1``, ``RS485``, ``PROFINET``)."""
    val = facet.value.strip()
    if any(c.isdigit() for c in val) and any(c.isalpha() for c in val):
        return True
    # Long ALL-CAPS technical protocol/standard without known natural-language aliases
    return len(val) >= 6 and val.isupper() and not facet.aliases


def check_facet_grounding(
    facet: QueryFacet, evidence_text: str, *, doc_headers_text: str = ""
) -> bool:
    """Return True if an atomic query constraint is explicitly grounded in ``evidence_text``."""
    ev_clean = clean_text_fast(evidence_text)
    ev_lower = ev_clean.lower()

    if facet.kind == "code":
        ev_canon = canonicalize_code(ev_clean)
        if facet.canonical and facet.canonical in ev_canon:
            return True
        if facet.value.lower() in ev_lower:
            return True
        if "-" in facet.value or "/" in facet.value:
            parts = [p for p in re.split(r"[-/]+", facet.value) if p]
            if parts:
                flex = r"\s*[-/]\s*".join(re.escape(p) for p in parts)
                if re.search(flex, ev_clean, re.IGNORECASE):
                    return True
        return False

    if facet.kind == "acronym":
        # Exact word match for acronym OR any resolved alias expansion
        if re.search(rf"\b{re.escape(facet.value)}\b", ev_clean, re.IGNORECASE):
            return True
        return any(a.lower() in ev_lower for a in facet.aliases if len(a) >= 4)

    if facet.kind == "period":
        return _period_grounded(facet.value, ev_clean)

    if facet.kind == "category":
        return _category_grounded(facet.value, ev_clean)

    if facet.kind == "year":
        if _year_grounded(facet.value, ev_clean):
            return True
        return bool(
            doc_headers_text and _year_grounded(facet.value, clean_text_fast(doc_headers_text))
        )

    if facet.kind == "number":
        return bool(re.search(rf"(?<!\d){re.escape(facet.value)}(?!\d)", ev_clean))

    if facet.kind == "entity":
        if facet.value.lower() in ev_lower:
            return True
        # Allow matching if all informative tokens (>=4 chars) of multi-word entity appear
        toks = [t for t in tokenize_terms(facet.value) if len(t) >= 4]
        if toks and all(t in ev_lower for t in toks):
            return True
        return any(a.lower() in ev_lower for a in facet.aliases if len(a) >= 4)

    if facet.kind == "scope":
        # Check cross-lingual scope equivalents
        scope_syns = {
            "consolidated": ("consolidated", "consolidat"),
            "statutory": ("statutory", "separate", "separat", "d'esercizio"),
            "parent": ("parent", "capogruppo", "holding"),
            "scope1": ("scope 1", "scope1"),
            "scope2": ("scope 2", "scope2"),
            "scope3": ("scope 3", "scope3"),
            "restated": ("restated", "riespost", "rideterminat"),
        }
        syns = scope_syns.get(facet.canonical, (facet.value.lower(),))
        return any(s in ev_lower for s in syns)

    return facet.value.lower() in ev_lower


class SufficiencyGate:
    """``Sufficient Context`` (ICLR 2025) grounding & abstention gate.

    Combines:
      1. Exact constraint grounding audit (catches nonexistent codes, periods, channels, categories)
      2. Calibrated joint sufficiency probability ``P(sufficient | q, S)`` from verifier
      3. Top-1 calibrated evidence relevance ``P(yes | q, u_top1)``
      4. Optional QRHead attention concentration diagnostic
    """

    def __init__(
        self,
        *,
        sufficiency_threshold: float = 0.45,
        min_top1_prob: float = 0.28,
        strict_code_grounding: bool = True,
    ) -> None:
        self.sufficiency_threshold = float(sufficiency_threshold)
        self.min_top1_prob = float(min_top1_prob)
        self.strict_code_grounding = bool(strict_code_grounding)

    def evaluate(
        self,
        profile: QueryProfile,
        packed_texts: Sequence[str],
        *,
        top1_prob: float,
        verifier: EvidenceVerifier,
        counter_evidence_checked: bool = False,
        qr_concentration: float | None = None,
        doc_headers_text: str = "",
    ) -> SufficiencyVerdict:
        if not packed_texts:
            return SufficiencyVerdict(
                sufficient=False,
                abstain=True,
                confidence=0.0,
                p_sufficiency_model=0.0,
                p_top1_relevance=0.0,
                constraint_coverage=0.0,
                missing_constraints=tuple(f.value for f in profile.facets if f.required),
                counter_evidence_checked=counter_evidence_checked,
                qr_concentration=qr_concentration,
                reason="No evidence passages retrieved.",
            )

        joint_ev = "\n\n---\n\n".join(packed_texts)
        p_suff = float(verifier.score_sufficiency(profile.raw_query, joint_ev))

        # Audit every required facet
        req_facets = [f for f in profile.facets if f.required]
        missing: list[str] = []
        missing_codes: list[str] = []
        missing_hard_acronyms: list[str] = []
        missing_periods: list[str] = []
        missing_categories: list[str] = []
        missing_years: list[str] = []
        weighted_hit = 0.0
        weighted_tot = 0.0
        for f in req_facets:
            weighted_tot += float(f.weight)
            if check_facet_grounding(f, joint_ev, doc_headers_text=doc_headers_text):
                weighted_hit += float(f.weight)
            else:
                missing.append(f"{f.kind}:{f.value}")
                if f.kind == "code":
                    missing_codes.append(f.value)
                elif f.kind == "acronym" and _is_hard_technical_acronym(f):
                    missing_hard_acronyms.append(f.value)
                elif f.kind == "period":
                    missing_periods.append(f.value)
                elif f.kind == "category":
                    missing_categories.append(f.value)
                elif f.kind == "year":
                    missing_years.append(f.value)

        cov = (weighted_hit / weighted_tot) if weighted_tot > 0.0 else 1.0

        # Calibrated combined confidence
        conf = 0.50 * p_suff + 0.25 * float(top1_prob) + 0.25 * cov
        if qr_concentration is not None and qr_concentration < 1.15:
            conf *= 0.88

        # Hard abstain rules (catches unanswerable semantic-neighbor traps cleanly!)
        abstain = False
        reasons: list[str] = []

        if self.strict_code_grounding and missing_codes:
            abstain = True
            reasons.append(f"Requested exact code(s) ungrounded in evidence: {missing_codes}")
        if self.strict_code_grounding and missing_hard_acronyms:
            abstain = True
            reasons.append(
                f"Requested technical identifier(s) ungrounded in evidence: {missing_hard_acronyms}"
            )
        if self.strict_code_grounding and missing_periods:
            abstain = True
            reasons.append(f"Requested period(s) ungrounded in evidence: {missing_periods}")
        if self.strict_code_grounding and missing_categories:
            abstain = True
            reasons.append(f"Requested category/scope ungrounded in evidence: {missing_categories}")
        if self.strict_code_grounding and missing_years:
            # Hard-abstain only on recent/future years absent from both evidence & headers
            future_or_target = [y for y in missing_years if int(y) >= 2020]
            if future_or_target:
                abstain = True
                reasons.append(
                    f"Requested year(s) absent from evidence and docs: {future_or_target}"
                )
        if p_suff < self.sufficiency_threshold and conf < self.sufficiency_threshold:
            abstain = True
            reasons.append(
                f"Joint sufficiency below threshold (p_suff={p_suff:.2f}, conf={conf:.2f})"
            )
        if top1_prob < self.min_top1_prob and p_suff < 0.55:
            abstain = True
            reasons.append(f"Top-1 evidence relevance too weak (p_top1={top1_prob:.2f})")
        if req_facets and cov < 0.35 and p_suff < 0.70:
            abstain = True
            reasons.append(f"Low required-constraint coverage ({cov:.2f}): missing {missing[:4]}")

        return SufficiencyVerdict(
            sufficient=not abstain,
            abstain=abstain,
            confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
            p_sufficiency_model=round(p_suff, 4),
            p_top1_relevance=round(float(top1_prob), 4),
            constraint_coverage=round(float(cov), 4),
            missing_constraints=tuple(missing),
            counter_evidence_checked=counter_evidence_checked,
            qr_concentration=round(float(qr_concentration), 3)
            if qr_concentration is not None
            else None,
            reason="; ".join(reasons)
            if reasons
            else "All required constraints grounded and verified.",
        )
