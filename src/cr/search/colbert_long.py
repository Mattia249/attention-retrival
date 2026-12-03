"""Chunk-free long-context ColBERT retrieval, FastPlaid CPU/GPU indexing, and Stage 2 rerankers.

Implements Option 1 (single chunk-free Stage 1 index shared across hardware-selectable profiles):
- B1 (CPU light): Long-context ColBERT token vectors + FastPlaid (2/4-bit) + Stage 1.5 multiscale
  consolidation and layout/table-header attachment.
- B2 (CPU balanced): B1 + lightweight INT8 ONNX multilingual cross-encoder on CPU.
- B3 (GPU max quality): B1 + Qwen3-Reranker-0.6B on GPU with exact prefix KV-caching and 2-row
  lm_head projection.

Also provides exact GPU tile-32 multiscale reference search and exact token-vs-mean-pooled-block
ablation over the same contextual token vectors.
"""

from __future__ import annotations

import bisect
import gc
import json
import math
import re
import string
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from cr.train import data as D
from cr.train import fast_eval as E

TILE = 32
PAGE_MARKER_RE = re.compile(r"\[\[(?:page|pagina)\s+\d+\]\]", re.IGNORECASE)


def _resolve_index_artifact(directory: Path, cr_name: str, ar_name: str) -> Path:
    cr_path = directory / cr_name
    if cr_path.is_file():
        return cr_path
    ar_path = directory / ar_name
    return ar_path if ar_path.is_file() else cr_path


# ---------------------------------------------------------------------------
# Layout metadata (headings + table headers from blocks.parquet)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TableMeta:
    """Character span of a table header and full table body inside a document."""

    header_start: int
    header_end: int
    body_start: int
    body_end: int
    header_text: str


@dataclass
class DocLayout:
    """Structural layout extracted from ``blocks.parquet`` for hierarchical prefixes and tables."""

    doc_id: str
    title: str = ""
    headings: list[tuple[int, int, str]] = field(default_factory=list)
    tables: list[TableMeta] = field(default_factory=list)
    _heading_starts: list[int] = field(default_factory=list, repr=False)
    _table_body_starts: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.headings.sort(key=lambda x: x[0])
        self.tables.sort(key=lambda t: t.body_start)
        self._heading_starts = [h[0] for h in self.headings]
        self._table_body_starts = [t.body_start for t in self.tables]

    def active_heading(self, char_pos: int) -> str:
        idx = bisect.bisect_right(self._heading_starts, char_pos) - 1
        if idx < 0:
            return ""
        return self.headings[idx][2]

    def active_table(self, char_start: int, char_end: int) -> TableMeta | None:
        """Return the table whose body overlaps ``[char_start, char_end)``, if any."""
        if not self.tables:
            return None
        idx = bisect.bisect_right(self._table_body_starts, char_end) - 1
        # Scan backward a few entries in case of nested/adjacent tables on the same page
        for j in range(max(0, idx - 3), min(len(self.tables), idx + 2)):
            t = self.tables[j]
            if t.body_start < char_end and char_start < t.body_end:
                return t
        return None

    def hierarchical_prefix(self, char_pos: int, max_chars: int = 360) -> str:
        """Concise breadcrumb injected only during encoding (never stored in the index)."""
        parts: list[str] = []
        if self.title:
            parts.append(f"Doc: {self.title[:120]}")
        heading = self.active_heading(char_pos)
        if heading and heading != self.title:
            parts.append(f"Section: {heading[:140]}")
        tbl = self.active_table(char_pos, char_pos + 1)
        if tbl is not None and tbl.header_text and char_pos >= tbl.header_end:
            parts.append(f"Table: {tbl.header_text[:140]}")
        if not parts:
            return ""
        prefix = " | ".join(parts)
        if len(prefix) > max_chars:
            prefix = prefix[:max_chars].rstrip()
        return f"[{prefix}]\n"

    def table_header_for_char_span(self, c0: int, c1: int) -> tuple[int, int] | None:
        """If ``[c0, c1)`` overlaps a table body without covering its header, return header chars."""
        tbl = self.active_table(c0, c1)
        if tbl is None:
            return None
        hdr_len = max(1, tbl.header_end - tbl.header_start)
        overlap = max(0, min(c1, tbl.header_end) - max(c0, tbl.header_start))
        if overlap >= 0.5 * hdr_len:
            return None
        return (tbl.header_start, tbl.header_end)


def _clean_snippet(text: str, max_len: int = 160) -> str:
    s = PAGE_MARKER_RE.sub(" ", text)
    s = " ".join(s.split())
    return s[:max_len].strip()


def _digit_ratio(text: str) -> float:
    alnum = [ch for ch in text if ch.isalnum()]
    if not alnum:
        return 0.0
    return sum(ch.isdigit() for ch in alnum) / len(alnum)


def _extract_title(text: str, headings: list[tuple[int, int, str]]) -> str:
    if headings:
        for _, _, htxt in headings[:5]:
            if len(htxt) >= 4:
                return htxt[:120]
    for line in text.splitlines()[:30]:
        cleaned = _clean_snippet(line, 120)
        if len(cleaned) >= 4:
            return cleaned
    return ""


def _build_tables_from_blocks(rows: list[dict[str, Any]], text: str) -> list[TableMeta]:
    """Group ``table_row`` blocks into tables and identify header rows."""
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    last_page: int | None = None
    last_end: int = -1

    for b in rows:
        btype = b.get("type")
        if btype == "table":
            if cur:
                groups.append(cur)
                cur = []
            last_page = int(b.get("page", -1))
            last_end = -1
            continue
        if btype == "table_row":
            cs, ce = int(b.get("char_start", -1)), int(b.get("char_end", -1))
            if cs < 0 or ce <= cs:
                continue
            pg = int(b.get("page", -1))
            if cur and (pg != last_page or (last_end >= 0 and cs - last_end > 400)):
                groups.append(cur)
                cur = []
            cur.append(b)
            last_page = pg
            last_end = ce
        elif cur and btype in ("heading", "text"):
            groups.append(cur)
            cur = []
            last_end = -1

    if cur:
        groups.append(cur)

    tables: list[TableMeta] = []
    for g in groups:
        if len(g) < 2:
            continue
        g_sorted = sorted(g, key=lambda r: int(r["char_start"]))
        body_start = int(g_sorted[0]["char_start"])
        body_end = int(g_sorted[-1]["char_end"])
        hdr_start = int(g_sorted[0]["char_start"])
        hdr_end = int(g_sorted[0]["char_end"])
        # Include second row in header if it looks like a multi-row header (low digit ratio & short)
        if len(g_sorted) >= 3:
            r1_s, r1_e = int(g_sorted[1]["char_start"]), int(g_sorted[1]["char_end"])
            r1_txt = text[r1_s:r1_e]
            if (r1_e - hdr_start) <= 260 and _digit_ratio(r1_txt) < 0.35:
                hdr_end = r1_e
        hdr_txt = _clean_snippet(text[hdr_start:hdr_end], 220)
        tables.append(
            TableMeta(
                header_start=hdr_start,
                header_end=hdr_end,
                body_start=body_start,
                body_end=body_end,
                header_text=hdr_txt,
            )
        )
    return tables


def load_doc_layout(doc_id: str, text: str, extracted_dir: Path | str | None = None) -> DocLayout:
    """Load structural layout from ``<extracted_dir>/<doc_id>/blocks.parquet`` if present."""
    headings: list[tuple[int, int, str]] = []
    tables: list[TableMeta] = []
    if extracted_dir is not None:
        p = Path(extracted_dir) / doc_id / "blocks.parquet"
        if p.is_file():
            import pyarrow.parquet as pq

            cols = set(pq.read_schema(p).names)
            if {"type", "char_start", "char_end"} <= cols:
                want = ["type", "char_start", "char_end"] + (["page"] if "page" in cols else [])
                rows = pq.read_table(p, columns=want).to_pylist()
                for r in rows:
                    if r.get("type") == "heading":
                        cs, ce = int(r["char_start"]), int(r["char_end"])
                        if 0 <= cs < ce <= len(text):
                            htxt = _clean_snippet(text[cs:ce], 140)
                            if htxt:
                                headings.append((cs, ce, htxt))
                tables = _build_tables_from_blocks(rows, text)
    title = _extract_title(text, headings)
    return DocLayout(doc_id=doc_id, title=title, headings=headings, tables=tables)


def load_doc_layouts(
    corpus: E.DevCorpus, extracted_dir: Path | str | None = None
) -> dict[str, DocLayout]:
    return {d: load_doc_layout(d, corpus.texts[d], extracted_dir) for d in corpus.doc_ids}


# ---------------------------------------------------------------------------
# Sliding windows (pure, unit-tested)
# ---------------------------------------------------------------------------


def compute_windows(
    n_tokens: int,
    window_tokens: int,
    margin_tokens: int = 256,
    reserved_tokens: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Non-overlapping core intervals with bidirectional context margins covering ``[0, n_tokens)``.

    Returns ``[(core_a, core_b, ctx_s, ctx_e)]`` where:
    - ``core_a .. core_b`` partition ``[0, n_tokens)`` with zero gaps and zero overlaps.
    - ``ctx_s = max(0, core_a - margin_tokens)`` and ``ctx_e = min(n_tokens, core_b + margin_tokens)``.
    - ``(ctx_e - ctx_s) + reserved_tokens <= window_tokens``.
    """
    if n_tokens < 0:
        raise ValueError("n_tokens must be >= 0")
    if n_tokens == 0:
        return []
    avail = window_tokens - reserved_tokens
    if avail <= 0:
        raise ValueError(f"window_tokens={window_tokens} too small for reserved={reserved_tokens}")
    eff_margin = min(margin_tokens, max(0, (avail - 1) // 2))
    step = max(1, avail - 2 * eff_margin)
    out: list[tuple[int, int, int, int]] = []
    a = 0
    while a < n_tokens:
        b = min(a + step, n_tokens)
        s = max(0, a - eff_margin)
        e = min(n_tokens, b + eff_margin)
        out.append((a, b, s, e))
        a = b
    return out


# ---------------------------------------------------------------------------
# Unified Long-Context ColBERT Encoder (PyLate / ModernBERT + Jina ColBERT v2)
# ---------------------------------------------------------------------------


def _patch_transformers_tied_weights() -> None:
    """Compatibility shim for remote-code models (e.g. Jina) on transformers 5.x."""
    from transformers import PreTrainedModel

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = property(
            lambda self: getattr(self, "_tied_weights_keys", []) or []
        )


def _resolve_special_ids(tok) -> tuple[int, int]:
    """Return ``(start_id, end_id)`` across BERT/ModernBERT (CLS/SEP) and Gemma/mmBERT (BOS/EOS)."""
    start_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    end_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    if start_id is None or end_id is None:
        raise ValueError(f"Could not resolve start/end special token IDs for tokenizer {tok}")
    return int(start_id), int(end_id)


def _find_marker_id(tok, prefix: str) -> list[int]:
    """Resolve ColBERT marker prefix (e.g. ``'[Q] '`` or ``'[D] '``) to exact token ID(s)."""
    stripped = prefix.strip()
    tid = tok.convert_tokens_to_ids(prefix)
    if isinstance(tid, int) and tid != tok.unk_token_id and tid is not None:
        return [int(tid)]
    tid2 = tok.convert_tokens_to_ids(stripped)
    if isinstance(tid2, int) and tid2 != tok.unk_token_id and tid2 is not None:
        return [int(tid2)]
    ids = tok(prefix, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"Could not tokenize prefix {prefix!r}")
    return [int(x) for x in ids]


class ColBERTLongEncoder:
    """Long-context multi-vector ColBERT encoder supporting PyLate and Jina ColBERT v2 models."""

    def __init__(
        self,
        model_name: str,
        *,
        revision: str | None = None,
        device: str = "cuda",
        local_files_only: bool = False,
        dtype: torch.dtype | None = None,
        use_flex: bool = True,
    ) -> None:
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.is_jina = "jina-colbert" in model_name.lower()
        self._has_fp16_acc = (
            (not self.is_jina)
            and str(device).startswith("cuda")
            and torch.cuda.is_available()
            and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
        )
        if dtype is not None:
            self.dtype = dtype
        elif str(device).startswith("cuda"):
            if self._has_fp16_acc:
                self.dtype = torch.float16
            else:
                use_bf16 = (not self.is_jina) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                self.dtype = torch.bfloat16 if use_bf16 else torch.float16
        else:
            self.dtype = torch.float32
        self._use_flex = False

        local_p = Path(model_name)
        if local_p.is_dir():
            path = local_p
        else:
            path = Path(
                snapshot_download(
                    model_name,
                    revision=revision,
                    local_files_only=local_files_only,
                )
            )
        self.snapshot_path = path

        # Detect model family: PyLate (has modules.json + config_sentence_transformers.json) vs Jina
        modules_path = path / "modules.json"
        st_cfg_path = path / "config_sentence_transformers.json"

        if self.is_jina:
            self.tok = AutoTokenizer.from_pretrained(
                path, trust_remote_code=True, local_files_only=True
            )
            # Jina ColBERT v2 loads backbone + linear projection in safetensors
            self.model = (
                AutoModel.from_pretrained(
                    path,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                .eval()
                .to(device=device, dtype=self.dtype)
            )
            self.dense_layers = torch.nn.ModuleList()
            self.dim = int(getattr(self.model.config, "dim", 128))
            self.max_pos = int(getattr(self.model.config, "max_position_embeddings", 8192))
            # Jina ColBERT v2 artifact.metadata: query_maxlen=32 with [MASK] query expansion
            self.query_length = 32
            self.do_query_expansion = True
            self.start_id, self.end_id = _resolve_special_ids(self.tok)
            self.qmark_ids = _find_marker_id(self.tok, "[QueryMarker]")
            self.dmark_ids = _find_marker_id(self.tok, "[DocumentMarker]")
            self.skiplist_ids: set[int] = set(
                self.tok.convert_tokens_to_ids(w)
                for w in string.punctuation
                if self.tok.convert_tokens_to_ids(w) not in (None, self.tok.unk_token_id)
            )
            self._check_jina_linear(path)
        else:
            from transformers import AutoConfig
            from cr.search._triton_ops import has_triton_ops

            self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            cfg_peek = AutoConfig.from_pretrained(path, local_files_only=True)
            # ModernBERT uses local_attention=128 on 2/3 of layers; flex_attention skips quadratic
            # O(L^2) mask work on both Windows (Triton) and Linux (~1.8x faster at w4096).
            want_flex = (
                bool(use_flex)
                and getattr(cfg_peek, "model_type", "") == "modernbert"
                and str(device).startswith("cuda")
                and has_triton_ops()
                and self.dtype in (torch.float16, torch.bfloat16)
            )
            attn_impl = "flex_attention" if want_flex else "sdpa"
            try:
                self.model = (
                    AutoModel.from_pretrained(
                        path,
                        local_files_only=True,
                        attn_implementation=attn_impl,
                        dtype=self.dtype,
                    )
                    .eval()
                    .to(device)
                )
                self._use_flex = want_flex
                if self._use_flex:
                    # Keep Dynamo cache well above our fixed power-of-2 bucket count (global + local)
                    try:
                        import torch._dynamo as _dyn

                        if _dyn.config.cache_size_limit < 64:
                            _dyn.config.cache_size_limit = 64
                    except Exception:
                        pass
            except Exception:
                self.model = (
                    AutoModel.from_pretrained(
                        path,
                        local_files_only=True,
                        attn_implementation="sdpa",
                        dtype=self.dtype,
                    )
                    .eval()
                    .to(device)
                )
                self._use_flex = False
            self.dense_layers = self._load_pylate_dense(path, modules_path, device, self.dtype)
            st_cfg = json.loads(st_cfg_path.read_text("utf-8")) if st_cfg_path.is_file() else {}
            self.query_length = int(st_cfg.get("query_length", 64))
            self.document_length = int(st_cfg.get("document_length", 8192))
            self.do_query_expansion = bool(st_cfg.get("do_query_expansion", False))
            self.max_pos = int(getattr(self.model.config, "max_position_embeddings", 8192))
            self.start_id, self.end_id = _resolve_special_ids(self.tok)
            self.qmark_ids = _find_marker_id(self.tok, st_cfg.get("query_prefix", "[Q] "))
            self.dmark_ids = _find_marker_id(self.tok, st_cfg.get("document_prefix", "[D] "))
            skip_words = st_cfg.get("skiplist_words", list(string.punctuation))
            self.skiplist_ids = {
                int(tid)
                for w in skip_words
                if (tid := self.tok.convert_tokens_to_ids(w)) not in (None, self.tok.unk_token_id)
            }
            self.dim = self._infer_dim()

        self.pad_id = int(
            self.tok.pad_token_id if self.tok.pad_token_id is not None else self.end_id
        )

    def _check_jina_linear(self, path: Path) -> None:
        """Load standalone linear projection if Jina's AutoModel does not apply it in forward."""
        from safetensors.torch import load_file

        self._jina_linear: torch.Tensor | None = None
        if hasattr(self.model, "linear"):
            self.dim = int(self.model.linear.out_features)
            return
        # Check safetensors for linear.weight
        for sf in sorted(path.glob("*.safetensors")):
            sd = load_file(str(sf))
            for k in ("linear.weight", "colbert.linear.weight"):
                if k in sd:
                    self._jina_linear = sd[k].to(device=self.device, dtype=self.dtype)
                    self.dim = int(self._jina_linear.shape[0])
                    return

    @staticmethod
    def _load_pylate_dense(
        path: Path, modules_path: Path, device: str, dtype: torch.dtype
    ) -> torch.nn.ModuleList:
        from pylate import models as pylate_models

        layers = torch.nn.ModuleList()
        if not modules_path.is_file():
            return layers
        mods = json.loads(modules_path.read_text("utf-8"))
        for m in mods:
            mtype = m.get("type", "")
            mpath = m.get("path", "")
            if mpath and "Dense" in mtype:
                dense = pylate_models.Dense.load(str(path / mpath))
                layers.append(dense.eval().to(device=device, dtype=dtype))
        return layers

    def _infer_dim(self) -> int:
        if len(self.dense_layers) > 0:
            last = self.dense_layers[-1]
            return int(last.linear.out_features)
        return int(getattr(self.model.config, "hidden_size", 128))

    def _project(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.is_jina:
            if hasattr(self.model, "linear") and hidden.shape[-1] != self.dim:
                hidden = self.model.linear(hidden)
            elif self._jina_linear is not None and hidden.shape[-1] != self.dim:
                hidden = F.linear(hidden, self._jina_linear)
            return F.normalize(hidden.float(), dim=-1).to(self.dtype)
        feat = {"token_embeddings": hidden}
        for layer in self.dense_layers:
            feat = layer(feat)
        out = feat["token_embeddings"]
        return F.normalize(out.float(), dim=-1).to(self.dtype)

    @torch.no_grad()
    def _forward_batch(self, seqs: list[list[int]]) -> torch.Tensor:
        bsz = len(seqs)
        max_len = max(len(s) for s in seqs)
        # Round to a tiny fixed set of 128-multiple buckets so flex_attention never hits Dynamo recompile limits
        if self._use_flex:
            if max_len <= 128:
                pad_len = 128
            elif max_len <= 256:
                pad_len = 256
            elif max_len <= 512:
                pad_len = 512
            elif max_len <= 1024:
                pad_len = 1024
            elif max_len <= 2048:
                pad_len = 2048
            elif max_len <= 4096:
                pad_len = 4096
            else:
                pad_len = ((max_len + 127) // 128) * 128
        else:
            pad_len = max_len
        ids_np = np.full((bsz, pad_len), self.pad_id, dtype=np.int64)
        mask_np = np.zeros((bsz, pad_len), dtype=np.int64)
        for i, s in enumerate(seqs):
            n = len(s)
            ids_np[i, :n] = s
            mask_np[i, :n] = 1
        non_blocking = str(self.device).startswith("cuda")
        ids = torch.from_numpy(ids_np).to(self.device, non_blocking=non_blocking)
        mask = torch.from_numpy(mask_np).to(self.device, non_blocking=non_blocking)
        prev_fp16 = (
            torch.backends.cuda.matmul.allow_fp16_accumulation
            if self._has_fp16_acc
            else None
        )
        if self._has_fp16_acc and self.dtype == torch.float16:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        try:
            out = self.model(input_ids=ids, attention_mask=mask)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if pad_len > max_len:
                h = h[:, :max_len]
            return self._project(h)
        finally:
            if prev_fp16 is not None:
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16

    def _format_query_ids(self, text: str) -> list[int]:
        max_q = min(self.query_length, 128) if self.do_query_expansion else min(self.query_length, 256)
        budget = max(1, max_q - 2 - len(self.qmark_ids))
        raw = self.tok(text, add_special_tokens=False)["input_ids"][:budget]
        seq = [self.start_id, *self.qmark_ids, *raw, self.end_id]
        if self.do_query_expansion and self.tok.mask_token_id is not None and len(seq) < max_q:
            seq = seq + [int(self.tok.mask_token_id)] * (max_q - len(seq))
        return seq

    @torch.no_grad()
    def encode_query(self, text: str) -> torch.Tensor:
        """Encode a single query into L2-normalized ``[L_q, D]`` tensor on ``self.device``."""
        seq = self._format_query_ids(text)
        return self._forward_batch([seq])[0]

    @torch.no_grad()
    def encode_queries(self, texts: list[str], batch_size: int = 32) -> list[torch.Tensor]:
        seqs = [self._format_query_ids(t) for t in texts]
        out: list[torch.Tensor] = []
        for i in range(0, len(seqs), batch_size):
            batch_seqs = seqs[i : i + batch_size]
            h = self._forward_batch(batch_seqs)
            for j, s in enumerate(batch_seqs):
                out.append(h[j, : len(s)].contiguous())
        return out

    @torch.no_grad()
    def encode_document(
        self,
        text: str,
        *,
        window_tokens: int = 4096,
        margin_tokens: int = 256,
        prefix_tokens: int = 0,
        layout: DocLayout | None = None,
        batch_size: int | None = None,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Encode an entire document chunk-free into strictly 1 vector per document token.

        Returns ``(vectors [N, D] on self.device, offsets [N, 2] int64, is_skiplist [N] bool)``.
        Hierarchical prefix tokens and overlap margin tokens are discarded after forward pass.
        """
        enc = self.tok(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        ids: list[int] = enc["input_ids"]
        off = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
        n = len(ids)
        if n == 0:
            return (
                torch.empty((0, self.dim), device=self.device, dtype=self.dtype),
                off,
                np.zeros(0, dtype=bool),
            )

        eff_window = min(window_tokens, self.max_pos)
        fixed_special = 2 + len(self.dmark_ids)
        eff_prefix = max(0, prefix_tokens) if layout is not None else 0
        reserved = fixed_special + eff_prefix
        windows = compute_windows(n, eff_window, margin_tokens=margin_tokens, reserved_tokens=reserved)

        if batch_size is None:
            if eff_window <= 512:
                batch_size = 32
            elif eff_window <= 2048:
                batch_size = 8
            elif eff_window <= 4096:
                batch_size = 4
            else:
                batch_size = 2

        vectors = torch.empty((n, self.dim), device=self.device, dtype=self.dtype)

        for j in range(0, len(windows), batch_size):
            chunk_win = windows[j : j + batch_size]
            seqs: list[list[int]] = []
            meta: list[tuple[int, int, int]] = []
            for a, b, s, e in chunk_win:
                p_ids: list[int] = []
                if eff_prefix > 0 and layout is not None:
                    char_pos = int(off[a, 0])
                    p_str = layout.hierarchical_prefix(char_pos)
                    if p_str:
                        p_ids = self.tok(p_str, add_special_tokens=False)["input_ids"][:eff_prefix]
                seq = [self.start_id, *self.dmark_ids, *p_ids, *ids[s:e], self.end_id]
                offset = 1 + len(self.dmark_ids) + len(p_ids) + (a - s)
                seqs.append(seq)
                meta.append((a, b, offset))
            h = self._forward_batch(seqs)
            for i, (a, b, offset) in enumerate(meta):
                vectors[a:b] = h[i, offset : offset + (b - a)]

        skiplist = np.fromiter((tid in self.skiplist_ids for tid in ids), dtype=bool, count=n)
        return vectors, off, skiplist


class OnnxColBERTQueryEncoder:
    """CPU INT8 ONNX query encoder (e.g. ``lightonai/mLateOn`` ``model_int8.onnx``)."""

    def __init__(
        self,
        model_name: str,
        *,
        onnx_filename: str = "model_int8.onnx",
        n_threads: int = 4,
        local_files_only: bool = False,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download, snapshot_download
        from transformers import AutoTokenizer

        local_p = Path(model_name)
        if local_p.is_dir():
            path = local_p
            onnx_path = path / onnx_filename
            if not onnx_path.is_file():
                raise FileNotFoundError(f"Missing ONNX model {onnx_path}")
        else:
            path = Path(snapshot_download(model_name, local_files_only=local_files_only))
            onnx_path = path / onnx_filename
            if not onnx_path.is_file():
                onnx_path = Path(
                    hf_hub_download(
                        model_name, filename=onnx_filename, local_files_only=local_files_only
                    )
                )
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        st_cfg_path = path / "config_sentence_transformers.json"
        st_cfg = json.loads(st_cfg_path.read_text("utf-8")) if st_cfg_path.is_file() else {}
        self.query_length = int(st_cfg.get("query_length", 64))
        self.do_query_expansion = bool(st_cfg.get("do_query_expansion", False))
        self.start_id, self.end_id = _resolve_special_ids(self.tok)
        self.qmark_ids = _find_marker_id(self.tok, st_cfg.get("query_prefix", "[Q] "))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(n_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode_query(self, text: str) -> torch.Tensor:
        max_q = min(self.query_length, 128) if self.do_query_expansion else min(self.query_length, 256)
        budget = max(1, max_q - 2 - len(self.qmark_ids))
        raw = self.tok(text, add_special_tokens=False)["input_ids"][:budget]
        seq = [self.start_id, *self.qmark_ids, *raw, self.end_id]
        if self.do_query_expansion and self.tok.mask_token_id is not None and len(seq) < max_q:
            seq = seq + [int(self.tok.mask_token_id)] * (max_q - len(seq))
        ids = np.asarray([seq], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        out = self.session.run(None, feed)[0][0]  # [L_q, D]
        t = torch.from_numpy(np.asarray(out, dtype=np.float32))
        return F.normalize(t, dim=-1)


# ---------------------------------------------------------------------------
# Encoded Corpus Token Store (computed once, reused by exact & PLAID indices)
# ---------------------------------------------------------------------------


@dataclass
class TokenDocStore:
    """In-memory store of chunk-free per-token document embeddings aligned to ``DevCorpus``."""

    corpus: E.DevCorpus
    dim: int
    doc_vecs: list[torch.Tensor]  # CPU fp16 [N_enc, D] per doc
    doc_offs: list[np.ndarray]  # int64 [N_enc, 2] char offsets per doc
    doc_qw: list[np.ndarray]  # int64 [N_enc] local Qwen token index per encoder token
    doc_ok: list[np.ndarray]  # bool [N_enc] valid token mask per doc
    encode_seconds: float = 0.0

    @property
    def n_tokens_total(self) -> int:
        return sum(int(v.shape[0]) for v in self.doc_vecs)

    @property
    def n_tokens_valid(self) -> int:
        return sum(int(m.sum()) for m in self.doc_ok)

    @property
    def raw_bytes_fp16(self) -> int:
        return sum(int(v.nbytes) for v in self.doc_vecs)

    @classmethod
    def encode_corpus(
        cls,
        corpus: E.DevCorpus,
        encoder: ColBERTLongEncoder,
        *,
        window_tokens: int = 4096,
        margin_tokens: int = 256,
        prefix_tokens: int = 0,
        layouts: dict[str, DocLayout] | None = None,
        use_skiplist: bool = False,
        batch_size: int | None = None,
        max_batch_tokens: int | None = None,
    ) -> TokenDocStore:
        """Encode entire corpus with cross-document length-sorted dynamic token-budget batching."""
        import time

        if torch.cuda.is_available() and str(encoder.device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        eff_window = min(window_tokens, encoder.max_pos)
        fixed_special = 2 + len(encoder.dmark_ids)
        eff_prefix = max(0, prefix_tokens) if layouts is not None else 0
        reserved = fixed_special + eff_prefix

        n_docs = len(corpus.doc_ids)
        doc_vecs: list[torch.Tensor] = []
        doc_offs: list[np.ndarray] = []
        doc_qw: list[np.ndarray] = []
        doc_ok: list[np.ndarray] = []

        # Collect all encoding windows across documents for zero-waste length-sorted batching
        jobs: list[tuple[int, int, int, int, list[int]]] = []  # (doc_idx, a, b, offset, seq)
        for d, doc_id in enumerate(corpus.doc_ids):
            text = corpus.texts[doc_id]
            s, e = int(corpus.bounds[d]), int(corpus.bounds[d + 1])
            enc = encoder.tok(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )
            ids: list[int] = enc["input_ids"]
            off = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
            n = len(ids)
            if n == 0 or e <= s:
                doc_vecs.append(torch.empty((0, encoder.dim), dtype=torch.float16))
                doc_offs.append(np.zeros((0, 2), dtype=np.int64))
                doc_qw.append(np.zeros(0, dtype=np.int64))
                doc_ok.append(np.zeros(0, dtype=bool))
                continue

            pos = (off[:, 0] + off[:, 1]) // 2
            qw = np.minimum(
                np.searchsorted(corpus.offsets[d][:, 1], pos, side="right"),
                e - s - 1,
            ).astype(np.int64)
            excl = getattr(corpus, "excluded", None)
            if excl is None:
                excl = getattr(corpus, "esclusi", None)
            if excl is not None and len(excl) >= e:
                ok = (~excl[s + qw]) & (off[:, 1] > off[:, 0])
            else:
                ok = off[:, 1] > off[:, 0]
            if use_skiplist:
                skiplist = np.fromiter((tid in encoder.skiplist_ids for tid in ids), dtype=bool, count=n)
                ok = ok & (~skiplist)

            doc_vecs.append(torch.empty((n, encoder.dim), dtype=torch.float16))
            doc_offs.append(off)
            doc_qw.append(qw)
            doc_ok.append(ok)

            layout = layouts.get(doc_id) if layouts is not None else None
            win_reserved = fixed_special + (max(0, prefix_tokens) if layout is not None else 0)
            windows = compute_windows(
                n, eff_window, margin_tokens=margin_tokens, reserved_tokens=win_reserved
            )
            for a, b, ws, we in windows:
                p_ids: list[int] = []
                if eff_prefix > 0 and layout is not None:
                    char_pos = int(off[a, 0])
                    p_str = layout.hierarchical_prefix(char_pos)
                    if p_str:
                        p_ids = encoder.tok(p_str, add_special_tokens=False)["input_ids"][:eff_prefix]
                seq = [encoder.start_id, *encoder.dmark_ids, *p_ids, *ids[ws:we], encoder.end_id]
                offset = 1 + len(encoder.dmark_ids) + len(p_ids) + (a - ws)
                jobs.append((d, a, b, offset, seq))

        # Sort jobs by sequence length descending so every mini-batch has minimal padding
        jobs.sort(key=lambda x: -len(x[4]))
        if max_batch_tokens is None:
            if not str(encoder.device).startswith("cuda"):
                max_batch_tokens = 4096
            elif eff_window <= 4096:
                max_batch_tokens = 16384
            else:
                max_batch_tokens = 16384
        max_bsz = batch_size if batch_size is not None else 64

        i = 0
        n_jobs = len(jobs)
        while i < n_jobs:
            max_len_b = len(jobs[i][4])
            # Pack as many similar-length windows as fit inside max_batch_tokens
            take = max(1, min(max_bsz, max_batch_tokens // max(1, max_len_b)))
            batch = jobs[i : i + take]
            i += len(batch)
            h_cpu = encoder._forward_batch([jb[4] for jb in batch]).to(
                device="cpu", dtype=torch.float16
            )
            for row, (d, a, b, offset, _) in enumerate(batch):
                doc_vecs[d][a:b] = h_cpu[row, offset : offset + (b - a)]

        if torch.cuda.is_available() and str(encoder.device).startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return cls(
            corpus=corpus,
            dim=encoder.dim,
            doc_vecs=doc_vecs,
            doc_offs=doc_offs,
            doc_qw=doc_qw,
            doc_ok=doc_ok,
            encode_seconds=elapsed,
        )


def _qwen_span_for_tokens(
    qw_start: int, qw_end_incl: int, doc_s: int, doc_e: int, min_width: int
) -> tuple[int, int]:
    """Map local Qwen token range ``[qw_start, qw_end_incl]`` to global ``[a, b)`` >= ``min_width``."""
    doc_len = doc_e - doc_s
    a_loc = max(0, int(qw_start))
    b_loc = min(doc_len, int(qw_end_incl) + 1)
    if b_loc <= a_loc:
        b_loc = min(doc_len, a_loc + 1)
    target = min(min_width, doc_len)
    if (b_loc - a_loc) < target:
        mid = (a_loc + b_loc) // 2
        a_loc = max(0, min(mid - target // 2, doc_len - target))
        b_loc = a_loc + target
    return doc_s + a_loc, doc_s + b_loc


def _qwen_spans_vec(
    qw_starts: np.ndarray, qw_ends_incl: np.ndarray, doc_idx: int, doc_s: int, doc_e: int, min_width: int
) -> np.ndarray:
    """Vectorized version of ``_qwen_span_for_tokens`` returning ``[N, 3]`` int64 ``(doc, a, b)``."""
    doc_len = int(doc_e - doc_s)
    a_loc = np.maximum(0, qw_starts.astype(np.int64, copy=False))
    b_loc = np.minimum(doc_len, qw_ends_incl.astype(np.int64, copy=False) + 1)
    b_loc = np.where(b_loc <= a_loc, np.minimum(doc_len, a_loc + 1), b_loc)
    target = min(int(min_width), doc_len)
    too_short = (b_loc - a_loc) < target
    if bool(too_short.any()):
        mid = (a_loc + b_loc) // 2
        a_exp = np.maximum(0, np.minimum(mid - target // 2, doc_len - target))
        a_loc = np.where(too_short, a_exp, a_loc)
        b_loc = np.where(too_short, a_exp + target, b_loc)
    out = np.empty((len(a_loc), 3), dtype=np.int64)
    out[:, 0] = doc_idx
    out[:, 1] = doc_s + a_loc
    out[:, 2] = doc_s + b_loc
    return out


def _attach_table_headers(
    windows: list[tuple[int, int, int]],
    corpus: E.DevCorpus,
    layouts: dict[str, DocLayout] | None,
    *,
    max_header_tokens: int = 64,
) -> list[tuple[int, int, int]]:
    """Insert table header token span immediately after any window landing in a table body."""
    if not layouts:
        return windows
    out: list[tuple[int, int, int]] = []
    seen_headers: set[tuple[int, int, int]] = set()
    for d, a, b in windows:
        out.append((d, a, b))
        doc_id = corpus.doc_ids[d]
        layout = layouts.get(doc_id)
        if layout is None or not layout.tables:
            continue
        s = int(corpus.bounds[d])
        off = corpus.offsets[d]
        c0, c1 = int(off[a - s, 0]), int(off[b - s - 1, 1])
        hdr_chars = layout.table_header_for_char_span(c0, c1)
        if hdr_chars is None:
            continue
        tok_span = D.span_to_tokens(off, hdr_chars[0], hdr_chars[1])
        if tok_span is None:
            continue
        ha = s + tok_span[0]
        hb = min(s + tok_span[1], ha + max_header_tokens)
        key = (d, ha, hb)
        if hb > ha and key not in seen_headers:
            seen_headers.add(key)
            out.append(key)
    return out


# ---------------------------------------------------------------------------
# Exact GPU Tile-32 Multiscale Index + Mean-Pooled Block Ablation
# ---------------------------------------------------------------------------


@dataclass
class _ScaleSpec:
    n_tiles: int
    start_tiles: torch.Tensor  # [M] int64 on device
    spans: np.ndarray  # [M, 3] (doc, a_glob, b_glob)
    docs: torch.Tensor  # [M] int64 on device
    nms_radius: int


class MultiscaleTokenIndex:
    """Exact GPU tile-32 MaxSim index supporting multiscale search and token-vs-block ablation."""

    def __init__(
        self,
        store: TokenDocStore,
        *,
        scales: tuple[int, ...] = (3, 6, 12),
        device: str = "cuda",
    ) -> None:
        self.corpus = store.corpus
        self.device = device
        self.scales_list = tuple(sorted(set(scales)))
        self.dim = store.dim

        vec_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []
        # Per-scale collectors
        scale_tiles: dict[int, list[int]] = {L: [] for L in self.scales_list}
        scale_spans: dict[int, list[tuple[int, int, int]]] = {L: [] for L in self.scales_list}
        # For mean-pooled 96-token block ablation (using L=3 tiles)
        block_vecs: list[torch.Tensor] = []
        block_spans: list[tuple[int, int, int]] = []

        tile_offset = 0
        for d in range(len(self.corpus.doc_ids)):
            v = store.doc_vecs[d]
            ok = store.doc_ok[d]
            qw = store.doc_qw[d]
            n = len(ok)
            if n == 0:
                continue
            s, e = int(self.corpus.bounds[d]), int(self.corpus.bounds[d + 1])
            pad = (-n) % TILE
            v_pad = F.pad(v, (0, 0, 0, pad))
            ok_pad = np.pad(ok, (0, pad), constant_values=False)
            vec_parts.append(v_pad)
            mask_parts.append(torch.from_numpy(ok_pad))
            n_tiles = (n + pad) // TILE

            for L in self.scales_list:
                min_qwen = TILE * L
                if n_tiles < L:
                    # Single window covering the whole short document
                    a, b = _qwen_span_for_tokens(int(qw[0]), int(qw[-1]), s, e, min_qwen)
                    # Only include if L is the smallest scale (so short docs still get indexed)
                    if L == self.scales_list[0]:
                        scale_tiles[L].append(tile_offset)
                        scale_spans[L].append((d, a, b))
                    continue
                for t in range(n_tiles - L + 1):
                    tok_a = t * TILE
                    tok_b = min(n, (t + L) * TILE)
                    a, b = _qwen_span_for_tokens(
                        int(qw[tok_a]), int(qw[tok_b - 1]), s, e, min_qwen
                    )
                    scale_tiles[L].append(tile_offset + t)
                    scale_spans[L].append((d, a, b))

            # Build mean-pooled block vectors on the exact same 3-tile windows (for ablation)
            L_blk = 3
            v_f32 = v.float()
            ok_t = torch.from_numpy(ok)
            n_win = max(1, n_tiles - L_blk + 1)
            for t in range(n_win):
                tok_a = t * TILE
                tok_b = min(n, (t + L_blk) * TILE)
                m = ok_t[tok_a:tok_b]
                if not bool(m.any()):
                    continue
                mean_v = F.normalize(v_f32[tok_a:tok_b][m].mean(dim=0, keepdim=True), dim=-1)
                a, b = _qwen_span_for_tokens(
                    int(qw[tok_a]), int(qw[tok_b - 1]), s, e, TILE * L_blk
                )
                block_vecs.append(mean_v)
                block_spans.append((d, a, b))

            tile_offset += n_tiles

        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.vec = torch.cat(vec_parts, dim=0).to(device=device, dtype=dtype).contiguous()
        self.ok = torch.cat(mask_parts, dim=0).to(device=device).contiguous()
        self.ok_u8 = self.ok.to(dtype=torch.uint8).contiguous()
        self.n_tiles_total = int(self.vec.shape[0] // TILE)

        self.specs: dict[int, _ScaleSpec] = {}
        for L in self.scales_list:
            sp = np.asarray(scale_spans[L], dtype=np.int64).reshape(-1, 3)
            self.specs[L] = _ScaleSpec(
                n_tiles=L,
                start_tiles=torch.tensor(scale_tiles[L], dtype=torch.long, device=device),
                spans=sp,
                docs=torch.as_tensor(sp[:, 0], dtype=torch.long, device=device),
                nms_radius=TILE * L // 2,
            )

        if block_vecs:
            self.block_vec = torch.cat(block_vecs, dim=0).to(device=device, dtype=dtype)
            self.block_spans = np.asarray(block_spans, dtype=np.int64).reshape(-1, 3)
            self.block_docs = torch.as_tensor(self.block_spans[:, 0], dtype=torch.long, device=device)
        else:
            self.block_vec = torch.empty((0, self.dim), device=device, dtype=dtype)
            self.block_spans = np.zeros((0, 3), dtype=np.int64)
            self.block_docs = torch.empty(0, dtype=torch.long, device=device)

    @torch.inference_mode()
    def _tile_max(self, q: torch.Tensor) -> torch.Tensor:
        """Compute ``[Q, N_tiles]`` max cosine similarity per 32-token tile."""
        from cr.search._triton_maxsim import tile_max_triton

        q_dev = q.to(device=self.device, dtype=self.vec.dtype)
        tri = tile_max_triton(q_dev, self.vec, self.ok_u8, tile=TILE)
        if tri is not None:
            return tri
        chunks: list[torch.Tensor] = []
        step = 131072
        for a in range(0, len(self.vec), step):
            sim = q_dev @ self.vec[a : a + step].T
            sim.masked_fill_(~self.ok[None, a : a + step], float("-inf"))
            chunks.append(sim.reshape(len(q_dev), -1, TILE).amax(dim=2))
        return torch.cat(chunks, dim=1)

    @torch.inference_mode()
    def _search_scale(
        self,
        tile_max: torch.Tensor,
        spec: _ScaleSpec,
        *,
        prior: torch.Tensor | None,
        lam: float,
        n_out: int,
    ) -> list[tuple[int, int, int, float]]:
        if len(spec.spans) == 0:
            return []
        st = spec.start_tiles
        max_tile = self.n_tiles_total - 1
        best = tile_max[:, st].clone()
        for t in range(1, spec.n_tiles):
            idx = torch.clamp(st + t, max=max_tile)
            torch.maximum(best, tile_max[:, idx], out=best)
        score = best.float().sum(dim=0)
        if prior is not None and lam != 0.0:
            valid = torch.isfinite(score)
            if bool(valid.any()):
                std = score[valid].std(unbiased=False)
                score = score + lam * std * prior[spec.docs]

        # GPU top-k pre-filter avoids transferring & sorting 100K+ spans on CPU
        n_total = int(score.shape[0])
        k_pre = min(n_total, max(4096, n_out * 24))
        if k_pre < n_total:
            vals, top_idx = torch.topk(score, k=k_pre, largest=True, sorted=True)
            top_idx_np = top_idx.cpu().numpy()
            res = _nms_spans(
                spec.spans[top_idx_np],
                vals.cpu().numpy(),
                radius=spec.nms_radius,
                n_out=n_out,
                already_sorted=True,
            )
            if len(res) >= n_out or not math.isfinite(float(vals[-1])):
                return res
        sc = score.cpu().numpy()
        return _nms_spans(spec.spans, sc, radius=spec.nms_radius, n_out=n_out)

    @torch.inference_mode()
    def search(
        self,
        q: torch.Tensor,
        *,
        lp: np.ndarray | None = None,
        lam: float = 0.0,
        scales: tuple[int, ...] = (3,),
        n_out: int = 160,
        n_extra_scale: int = 24,
        mode: str = "stratified",
        layouts: dict[str, DocLayout] | None = None,
        attach_table_headers: bool = False,
    ) -> list[tuple[int, int, int]]:
        """Run exact single-scale or multiscale token MaxSim search."""
        tile_max = self._tile_max(q)
        prior = (
            torch.as_tensor(lp, device=self.device, dtype=torch.float32)
            if (lp is not None and lam != 0.0)
            else None
        )
        base_L = scales[0]
        base_res = self._search_scale(
            tile_max, self.specs[base_L], prior=prior, lam=lam, n_out=n_out
        )
        if len(scales) == 1:
            wins = [(d, a, b) for d, a, b, _ in base_res]
        else:
            extras = [
                self._search_scale(
                    tile_max, self.specs[L], prior=prior, lam=lam, n_out=n_extra_scale
                )
                for L in scales[1:]
            ]
            wins = _combine_multiscale(base_res, extras, mode=mode, n_out=n_out)

        if attach_table_headers:
            wins = _attach_table_headers(wins, self.corpus, layouts)
        return wins

    @torch.inference_mode()
    def search_mean_pooled_blocks(
        self,
        q: torch.Tensor,
        *,
        lp: np.ndarray | None = None,
        lam: float = 0.0,
        n_out: int = 160,
    ) -> list[tuple[int, int, int]]:
        """Ablation: mean-pooled 96-token single-vector search on the exact same token vectors."""
        if len(self.block_spans) == 0:
            return []
        q_mean = F.normalize(q.float().mean(dim=0, keepdim=True), dim=-1).to(
            device=self.device, dtype=self.block_vec.dtype
        )
        score = (self.block_vec @ q_mean.T).squeeze(-1).float()
        if lp is not None and lam != 0.0:
            prior = torch.as_tensor(lp, device=self.device, dtype=torch.float32)
            score = score + lam * score.std(unbiased=False) * prior[self.block_docs]
        sc = score.cpu().numpy()
        res = _nms_spans(self.block_spans, sc, radius=48, n_out=n_out)
        return [(d, a, b) for d, a, b, _ in res]


def _nms_spans(
    spans: np.ndarray,
    scores: np.ndarray,
    *,
    radius: int,
    n_out: int,
    already_sorted: bool = False,
) -> list[tuple[int, int, int, float]]:
    """Greedy center-distance NMS matching ``semantico.py`` (cell-accelerated for speed)."""
    cell_size = max(1, radius)
    seen: dict[tuple[int, int], list[int]] = defaultdict(list)
    out: list[tuple[int, int, int, float]] = []
    order = range(len(scores)) if already_sorted else np.argsort(-scores, kind="stable")
    for i in order:
        val = float(scores[i])
        if not math.isfinite(val):
            break
        d, a, b = int(spans[i, 0]), int(spans[i, 1]), int(spans[i, 2])
        c = (a + b) // 2
        cell = c // cell_size
        if any(
            abs(c - p) < radius
            for k in (cell - 1, cell, cell + 1)
            for p in seen[(d, k)]
        ):
            continue
        seen[(d, cell)].append(c)
        out.append((d, a, b, val))
        if len(out) == n_out:
            break
    return out


def _nms_indices(
    spans: np.ndarray,
    scores: np.ndarray,
    *,
    radius: int,
    n_out: int,
) -> list[int]:
    """Same cell-accelerated greedy center-distance NMS as ``_nms_spans``, returning survivor indices."""
    cell_size = max(1, radius)
    seen: dict[tuple[int, int], list[int]] = defaultdict(list)
    out: list[int] = []
    order = np.argsort(-scores, kind="stable")
    for i in order:
        val = float(scores[i])
        if not math.isfinite(val):
            break
        d, a, b = int(spans[i, 0]), int(spans[i, 1]), int(spans[i, 2])
        c = (a + b) // 2
        cell = c // cell_size
        if any(
            abs(c - p) < radius
            for k in (cell - 1, cell, cell + 1)
            for p in seen[(d, k)]
        ):
            continue
        seen[(d, cell)].append(c)
        out.append(int(i))
        if len(out) == n_out:
            break
    return out


def _span_iou(a1: int, b1: int, a2: int, b2: int) -> float:
    inter = max(0, min(b1, b2) - max(a1, a2))
    if inter == 0:
        return 0.0
    union = max(b1, b2) - min(a1, a2)
    return inter / max(1, union)


def _combine_multiscale(
    base: list[tuple[int, int, int, float]],
    extras: list[list[tuple[int, int, int, float]]],
    *,
    mode: str = "stratified",
    n_out: int = 160,
    stride: int = 6,
) -> list[tuple[int, int, int]]:
    """Merge base-scale (96) and wider-scale (192/384) candidates into one ranked list."""
    if mode == "marginal":
        # Promote wider window only when its score beats the best overlapping base window by margin
        promoted: list[tuple[int, int, int, float]] = []
        for ex_list in extras:
            for d, a, b, sc in ex_list:
                best_contained = -math.inf
                for bd, ba, bb, bsc in base[:64]:
                    if bd == d and min(b, bb) > max(a, ba):
                        best_contained = max(best_contained, bsc)
                # Require genuine multi-part MaxSim gain over a single 96-token window
                gain = sc - best_contained if math.isfinite(best_contained) else sc
                if gain > 0.0:
                    promoted.append((d, a, b, sc))
        promoted.sort(key=lambda x: -x[3])
        out: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for i in range(max(len(base), len(promoted))):
            chunk_b = base[stride * i : stride * (i + 1)]
            for w in chunk_b:
                k = w[:3]
                if k not in seen:
                    seen.add(k)
                    out.append(k)
            if i < len(promoted):
                k = promoted[i][:3]
                if k not in seen:
                    seen.add(k)
                    out.append(k)
            if len(out) >= n_out:
                break
        return out[:n_out]

    # Default: "stratified" (6 base : 1 medium : 1 long, deduplicated)
    out = []
    seen = set()
    n_groups = max((len(ex) for ex in extras), default=0)
    for i, pair in enumerate(zip_longest(*extras)):
        for w in base[stride * i : stride * (i + 1)]:
            k = w[:3]
            if k not in seen:
                seen.add(k)
                out.append(k)
        for w in pair:
            if w is not None:
                k = w[:3]
                if k not in seen:
                    seen.add(k)
                    out.append(k)
        if len(out) >= n_out:
            break
    for w in base[stride * n_groups :]:
        k = w[:3]
        if k not in seen:
            seen.add(k)
            out.append(k)
        if len(out) >= n_out:
            break
    return out[:n_out]


# ---------------------------------------------------------------------------
# Chunk-Free FastPlaid Index (Build on GPU or CPU, Query on CPU or GPU)
# ---------------------------------------------------------------------------


def _build_residual_lut(bucket_weights: np.ndarray, nbits: int) -> np.ndarray:
    """Precompute ``[256, 8 // nbits]`` float32 LUT for MSB-first FastPlaid residual unpacking."""
    vals_per_byte = 8 // nbits
    mask = (1 << nbits) - 1
    shifts = [8 - nbits * (k + 1) for k in range(vals_per_byte)]
    lut = np.zeros((256, vals_per_byte), dtype=np.float32)
    w = bucket_weights.astype(np.float32)
    for byte_val in range(256):
        for k, sh in enumerate(shifts):
            lut[byte_val, k] = w[(byte_val >> sh) & mask]
    return lut


class _CompactPlaidRunner:
    """Thin FastPlaid search runner backed by compact uint16-code serving files (zero duplicates)."""

    def __init__(self, index_dir: Path, *, device: str = "cpu", low_memory: bool = False) -> None:
        from fast_plaid import fast_plaid_rust

        self.device = device
        meta = json.loads((index_dir / "metadata.json").read_text("utf-8"))
        dev_load = "cpu" if low_memory else device
        centroids = torch.from_numpy(np.load(index_dir / "centroids.npy")).to(
            device=device, dtype=torch.float16
        )
        avg_residual = torch.from_numpy(np.load(index_dir / "avg_residual.npy")).to(
            device=device, dtype=torch.float16
        )
        bucket_cutoffs = torch.from_numpy(np.load(index_dir / "bucket_cutoffs.npy")).to(
            device=device, dtype=torch.float16
        )
        bucket_weights = torch.from_numpy(np.load(index_dir / "bucket_weights.npy")).to(
            device=device, dtype=torch.float16
        )
        ivf = torch.from_numpy(np.load(index_dir / "ivf.npy")).to(device=device, dtype=torch.int64)
        ivf_lengths = torch.from_numpy(np.load(index_dir / "ivf_lengths.npy")).to(
            device=device, dtype=torch.int32
        )
        doc_lengths = torch.from_numpy(np.load(index_dir / "doclens.npy")).to(
            device=dev_load, dtype=torch.int64
        )
        # Compact cr_codes.npy / ar_codes.npy (uint16/uint32 on disk) expanded once for FastPlaid Rust index
        codes_path = _resolve_index_artifact(index_dir, "cr_codes.npy", "ar_codes.npy")
        codes_np = np.load(codes_path)
        doc_codes = torch.from_numpy(codes_np.astype(np.int64)).to(
            device=dev_load, dtype=torch.int64
        )
        res_np = np.load(index_dir / "merged_residuals.npy", mmap_mode="c")
        doc_residuals = torch.from_numpy(res_np).to(device=dev_load, dtype=torch.uint8)

        self._rust_index = fast_plaid_rust.construct_index(
            nbits=int(meta["nbits"]),
            centroids=centroids,
            avg_residual=avg_residual,
            bucket_cutoffs=bucket_cutoffs,
            bucket_weights=bucket_weights,
            ivf=ivf,
            ivf_lengths=ivf_lengths,
            doc_codes=doc_codes,
            doc_residuals=doc_residuals,
            doc_lengths=doc_lengths,
            device=device,
            low_memory=low_memory,
        )

    def search(
        self,
        queries_embeddings: torch.Tensor,
        *,
        top_k: int = 10,
        batch_size: int = 2000,
        n_full_scores: int = 4096,
        n_ivf_probe: int = 8,
        show_progress: bool = False,
        subset: list[list[int]] | list[int] | None = None,
    ) -> list[list[tuple[int, float]]]:
        from fast_plaid import fast_plaid_rust

        sub_arg: list[list[int]] | None
        if subset is None:
            sub_arg = None
        elif len(subset) > 0 and isinstance(subset[0], list):
            sub_arg = subset  # type: ignore[assignment]
        else:
            sub_arg = [subset] * int(queries_embeddings.shape[0])  # type: ignore[list-item]

        params = fast_plaid_rust.SearchParameters(
            batch_size=batch_size,
            n_full_scores=n_full_scores,
            top_k=top_k,
            n_ivf_probe=n_ivf_probe,
        )
        scores = fast_plaid_rust.pysearch(
            index=self._rust_index,
            device=self.device,
            queries_embeddings=queries_embeddings.to(device=self.device, dtype=torch.float16),
            search_parameters=params,
            show_progress=show_progress,
            subset=sub_arg,
        )
        return [
            [(pid, sc) for sc, pid in zip(s.scores, s.passage_ids)]
            for s in scores
        ]


def _write_compact_codes(index_path: Path) -> Path:
    """Save compact uint16 (or uint32 if >65535 centroids) copy of ``merged_codes.npy``."""
    out_path = index_path / "cr_codes.npy"
    centroids = np.load(index_path / "centroids.npy", mmap_mode="r")
    n_centroids = int(centroids.shape[0])
    del centroids
    codes_raw = np.load(index_path / "merged_codes.npy", mmap_mode="r")
    dtype = np.uint16 if n_centroids <= 65535 else np.uint32
    np.save(out_path, np.asarray(codes_raw, dtype=dtype))
    del codes_raw
    return out_path


class PlaidChunkFreeIndex:
    """Chunk-free Stage 1 FastPlaid index storing strictly 1 compressed vector per valid token.

    Valid contextual token vectors are partitioned into contiguous non-overlapping buckets
    (default 192 tokens, zero duplication). Supports building on GPU and serving on CPU.
    Phase 2 (``refine_sliding=True``) uses zero-decompression AVX2 Asymmetric Distance Computation
    (ADC) directly over FastPlaid's compressed codes & 2-bit residuals to run true chunk-free
    sliding-window multiscale MaxSim (96/192/384, stride=32) on CPU.
    """

    def __init__(
        self,
        index_dir: Path | str,
        corpus: E.DevCorpus,
        bucket_spans: np.ndarray,  # [N_buckets, 3] (doc, a_glob, b_glob)
        bucket_raw_spans: np.ndarray,  # [N_buckets, 3] exact un-expanded Qwen spans
        bucket_doc_pos: np.ndarray,  # [N_buckets] ordinal index within its document
        bucket_tok_bounds: np.ndarray,  # [N_buckets, 2] [tok_s, tok_e) in flat valid stream
        doc_tok_bounds: np.ndarray,  # [N_docs + 1] doc boundaries in flat valid stream
        tok_qw: np.ndarray,  # [N_valid_total] int32 local Qwen token index
        *,
        device: str = "cpu",
        low_memory: bool = False,
        build_seconds: float = 0.0,
        nbits: int = 2,
        bucket_tokens: int = 192,
    ) -> None:
        from fast_plaid.search import FastPlaid

        self.index_dir = Path(index_dir)
        self.corpus = corpus
        self.bucket_spans = bucket_spans
        self.bucket_raw_spans = bucket_raw_spans
        self.bucket_doc_pos = bucket_doc_pos
        self.bucket_tok_bounds = bucket_tok_bounds
        self.doc_tok_bounds = doc_tok_bounds
        self.tok_qw = tok_qw
        self.device = device
        self.low_memory = low_memory
        self.build_seconds = build_seconds
        self.nbits = nbits
        self.bucket_tokens = bucket_tokens
        if (
            (self.index_dir / "cr_compact_manifest.json").is_file()
            or (self.index_dir / "ar_compact_manifest.json").is_file()
        ):
            self.plaid: Any = _CompactPlaidRunner(
                self.index_dir, device=device, low_memory=low_memory
            )
        else:
            self.plaid = FastPlaid(
                index=str(self.index_dir), device=device, low_memory=low_memory
            )
        # Precompute per-document bucket lists for O(1) prior-subset lookup
        n_docs = len(corpus.doc_ids)
        doc_buckets: list[list[int]] = [[] for _ in range(n_docs)]
        for bid, d in enumerate(bucket_spans[:, 0].tolist()):
            if 0 <= d < n_docs:
                doc_buckets[d].append(bid)
        self._doc_bucket_ids: list[list[int]] = doc_buckets

        # Memory-map compressed arrays for zero-extra-storage Stage 1.5 ADC refinement
        self._centroids: np.ndarray | None = np.ascontiguousarray(
            np.load(self.index_dir / "centroids.npy"), dtype=np.float32
        )
        self._dim = int(self._centroids.shape[1])
        compact_codes = _resolve_index_artifact(self.index_dir, "cr_codes.npy", "ar_codes.npy")
        if compact_codes.is_file():
            self._codes: np.ndarray | None = np.load(compact_codes, mmap_mode="r")
        else:
            self._codes = np.load(self.index_dir / "merged_codes.npy", mmap_mode="r")
        self._residuals: np.ndarray | None = np.load(
            self.index_dir / "merged_residuals.npy", mmap_mode="r"
        )
        bw = np.load(self.index_dir / "bucket_weights.npy")
        self._lut: np.ndarray = _build_residual_lut(bw, nbits)
        # Load or lazily compute 1-byte/token quantized 1/||c+r|| for exact cosine ADC
        inv_npy = _resolve_index_artifact(self.index_dir, "cr_inv_norm.npy", "ar_inv_norm.npy")
        inv_meta = _resolve_index_artifact(self.index_dir, "cr_inv_norm.json", "ar_inv_norm.json")
        if inv_npy.is_file() and inv_meta.is_file():
            self._inv_norm_u8: np.ndarray | None = np.load(inv_npy, mmap_mode="r")
            im = json.loads(inv_meta.read_text("utf-8"))
            self._inv_bias = float(im["bias"])
            self._inv_scale = float(im["scale"])
        else:
            from cr.search import _adc_native as ADC

            n_valid = int(doc_tok_bounds[-1]) if len(doc_tok_bounds) else int(self._codes.shape[0])
            q_u8, lo, sc = ADC.compute_inv_norm_u8(
                self._centroids, self._codes, self._residuals, self._lut, n_tokens=n_valid
            )
            self._inv_norm_u8 = q_u8
            self._inv_bias = lo
            self._inv_scale = sc
            try:
                np.save(inv_npy, q_u8)
                inv_meta.write_text(
                    json.dumps({"bias": lo, "scale": sc}, indent=2), encoding="utf-8"
                )
            except OSError:
                pass

    @classmethod
    def build(
        cls,
        store: TokenDocStore,
        index_dir: Path | str,
        *,
        bucket_tokens: int = 192,
        nbits: int = 2,
        kmeans_niters: int = 4,
        build_device: str = "cuda",
        query_device: str = "cpu",
        low_memory: bool = False,
        use_triton_kmeans: bool | None = None,
    ) -> PlaidChunkFreeIndex:
        import shutil
        import time

        from fast_plaid.search import FastPlaid

        index_path = Path(index_dir)
        if index_path.exists():
            shutil.rmtree(index_path, ignore_errors=True)
        index_path.mkdir(parents=True, exist_ok=True)

        buckets: list[torch.Tensor] = []
        bucket_spans: list[tuple[int, int, int]] = []
        bucket_raw_spans: list[tuple[int, int, int]] = []
        bucket_doc_pos: list[int] = []
        bucket_tok_bounds: list[tuple[int, int]] = []
        doc_tok_bounds: list[int] = [0]
        tok_qw_parts: list[np.ndarray] = []

        tok_cursor = 0
        for d in range(len(store.corpus.doc_ids)):
            ok = store.doc_ok[d]
            if not bool(ok.any()):
                doc_tok_bounds.append(tok_cursor)
                continue
            s, e = int(store.corpus.bounds[d]), int(store.corpus.bounds[d + 1])
            valid_idx = np.flatnonzero(ok)
            v_valid = store.doc_vecs[d][valid_idx].float()
            qw_valid = store.doc_qw[d][valid_idx].astype(np.int32)
            tok_qw_parts.append(qw_valid)
            pos_in_doc = 0
            for i in range(0, len(valid_idx), bucket_tokens):
                j = min(i + bucket_tokens, len(valid_idx))
                buckets.append(v_valid[i:j].contiguous())
                a_raw = s + int(qw_valid[i])
                b_raw = min(e, s + int(qw_valid[j - 1]) + 1)
                a_exp, b_exp = _qwen_span_for_tokens(
                    int(qw_valid[i]), int(qw_valid[j - 1]), s, e, min_width=96
                )
                bucket_raw_spans.append((d, a_raw, b_raw))
                bucket_spans.append((d, a_exp, b_exp))
                bucket_doc_pos.append(pos_in_doc)
                bucket_tok_bounds.append((tok_cursor + i, tok_cursor + j))
                pos_in_doc += 1
            tok_cursor += len(valid_idx)
            doc_tok_bounds.append(tok_cursor)

        if torch.cuda.is_available() and str(build_device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        builder = FastPlaid(index=str(index_path), device=build_device)
        builder.create(
            documents_embeddings=buckets,
            nbits=nbits,
            kmeans_niters=kmeans_niters,
            use_triton_kmeans=use_triton_kmeans,
        )
        if torch.cuda.is_available() and str(build_device).startswith("cuda"):
            torch.cuda.synchronize()
        build_s = time.perf_counter() - t0
        del builder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        spans_arr = np.asarray(bucket_spans, dtype=np.int64).reshape(-1, 3)
        raw_arr = np.asarray(bucket_raw_spans, dtype=np.int64).reshape(-1, 3)
        pos_arr = np.asarray(bucket_doc_pos, dtype=np.int64)
        btok_arr = np.asarray(bucket_tok_bounds, dtype=np.int64).reshape(-1, 2)
        dtok_arr = np.asarray(doc_tok_bounds, dtype=np.int64)
        tok_qw_arr = (
            np.concatenate(tok_qw_parts) if tok_qw_parts else np.zeros(0, dtype=np.int32)
        )
        np.savez(
            index_path / "cr_bucket_meta.npz",
            bucket_spans=spans_arr,
            bucket_raw_spans=raw_arr,
            bucket_doc_pos=pos_arr,
            bucket_tok_bounds=btok_arr,
            doc_tok_bounds=dtok_arr,
            tok_qw=tok_qw_arr,
            nbits=np.asarray([nbits], dtype=np.int64),
            bucket_tokens=np.asarray([bucket_tokens], dtype=np.int64),
        )
        _write_compact_codes(index_path)
        return cls(
            index_dir=index_path,
            corpus=store.corpus,
            bucket_spans=spans_arr,
            bucket_raw_spans=raw_arr,
            bucket_doc_pos=pos_arr,
            bucket_tok_bounds=btok_arr,
            doc_tok_bounds=dtok_arr,
            tok_qw=tok_qw_arr,
            device=query_device,
            low_memory=low_memory,
            build_seconds=build_s,
            nbits=nbits,
            bucket_tokens=bucket_tokens,
        )

    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        corpus: E.DevCorpus,
        *,
        device: str = "cpu",
        low_memory: bool = False,
    ) -> PlaidChunkFreeIndex:
        """Reload an already-built ``PlaidChunkFreeIndex`` from disk (zero GPU needed)."""
        index_path = Path(index_dir)
        meta = np.load(
            _resolve_index_artifact(index_path, "cr_bucket_meta.npz", "ar_bucket_meta.npz")
        )
        return cls(
            index_dir=index_path,
            corpus=corpus,
            bucket_spans=meta["bucket_spans"],
            bucket_raw_spans=meta["bucket_raw_spans"],
            bucket_doc_pos=meta["bucket_doc_pos"],
            bucket_tok_bounds=meta["bucket_tok_bounds"],
            doc_tok_bounds=meta["doc_tok_bounds"],
            tok_qw=meta["tok_qw"],
            device=device,
            low_memory=low_memory,
            nbits=int(meta["nbits"][0]),
            bucket_tokens=int(meta["bucket_tokens"][0]),
        )

    def disk_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.index_dir.rglob("*") if p.is_file())

    def serving_disk_bytes(self) -> int:
        """Disk size excluding FastPlaid's redundant unmerged ``*.codes.npy`` / ``*.residuals.npy``."""
        total = 0
        has_compact_codes = (
            (self.index_dir / "cr_codes.npy").is_file()
            or (self.index_dir / "ar_codes.npy").is_file()
        )
        for p in self.index_dir.rglob("*"):
            if not p.is_file():
                continue
            if p.name[0].isdigit() and (".codes." in p.name or ".residuals." in p.name):
                continue
            if p.name == "embeddings.npy":
                continue
            if has_compact_codes and p.name == "merged_codes.npy":
                continue
            total += p.stat().st_size
        return total

    def export_compact_serving(self, dst_dir: Path | str) -> Path:
        """Export a self-contained zero-duplication serving index with uint16 codes."""
        import shutil

        dst = Path(dst_dir)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True, exist_ok=True)

        if not (
            (self.index_dir / "cr_codes.npy").is_file()
            or (self.index_dir / "ar_codes.npy").is_file()
        ):
            _write_compact_codes(self.index_dir)

        for cr_name, ar_name in (
            ("cr_bucket_meta.npz", "ar_bucket_meta.npz"),
            ("cr_codes.npy", "ar_codes.npy"),
            ("cr_inv_norm.npy", "ar_inv_norm.npy"),
            ("cr_inv_norm.json", "ar_inv_norm.json"),
        ):
            src_f = _resolve_index_artifact(self.index_dir, cr_name, ar_name)
            if src_f.is_file():
                shutil.copy2(src_f, dst / cr_name)

        for fname in (
            "merged_residuals.npy",
            "centroids.npy",
            "avg_residual.npy",
            "bucket_cutoffs.npy",
            "bucket_weights.npy",
            "ivf.npy",
            "ivf_lengths.npy",
            "metadata.json",
        ):
            src_f = self.index_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst / fname)

        # Consolidate doclens.*.json into a compact int32 doclens.npy
        meta = json.loads((self.index_dir / "metadata.json").read_text("utf-8"))
        all_lens: list[int] = []
        for i in range(int(meta.get("num_chunks", 1))):
            dl_p = self.index_dir / f"doclens.{i}.json"
            if dl_p.is_file():
                all_lens.extend(json.loads(dl_p.read_text("utf-8")))
        if not all_lens and (self.index_dir / "doclens.npy").is_file():
            shutil.copy2(self.index_dir / "doclens.npy", dst / "doclens.npy")
        else:
            np.save(dst / "doclens.npy", np.asarray(all_lens, dtype=np.int32))

        (dst / "cr_compact_manifest.json").write_text(
            json.dumps({"format": "cr_plaid_compact_v1", "nbits": self.nbits}, indent=2),
            encoding="utf-8",
        )
        return dst

    def close(self) -> None:
        """Release memory-mapped files cleanly (required on Windows before deleting index_dir)."""
        self.plaid = None
        self._codes = None
        self._residuals = None
        self._centroids = None
        self._inv_norm_u8 = None
        gc.collect()

    def decompress_slice(self, tok_s: int, tok_e: int) -> np.ndarray:
        """Reconstruct L2-normalized float32 vectors ``[tok_e - tok_s, D]`` from FastPlaid files."""
        assert self._centroids is not None and self._codes is not None and self._residuals is not None
        codes = np.asarray(self._codes[tok_s:tok_e], dtype=np.int64)
        res = np.asarray(self._residuals[tok_s:tok_e], dtype=np.uint8)
        vecs = self._centroids[codes] + self._lut[res].reshape(tok_e - tok_s, self._dim)
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    def _refine_sliding_multiscale(
        self,
        q_np: np.ndarray,
        b_ids: np.ndarray,
        *,
        lp: np.ndarray | None,
        lam: float,
        scales: tuple[int, ...],
        n_out: int,
        n_extra_scale: int,
        expand_margin: int,
    ) -> list[tuple[int, int, int]]:
        """Phase 2 chunk-free sliding-window multiscale MaxSim using zero-decompression AVX2 ADC."""
        from cr.search import _adc_native as ADC

        assert self._centroids is not None and self._codes is not None and self._residuals is not None
        # Group expanded flat-token intervals by document and merge overlaps
        per_doc: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for bid in b_ids:
            d = int(self.bucket_spans[bid, 0])
            ta, tb = int(self.bucket_tok_bounds[bid, 0]), int(self.bucket_tok_bounds[bid, 1])
            ds, de = int(self.doc_tok_bounds[d]), int(self.doc_tok_bounds[d + 1])
            per_doc[d].append((max(ds, ta - expand_margin), min(de, tb + expand_margin)))

        regions: list[tuple[int, int, int]] = []
        for d, ivs in per_doc.items():
            ivs.sort()
            cur_a, cur_b = ivs[0]
            for a, b in ivs[1:]:
                if a <= cur_b:
                    cur_b = max(cur_b, b)
                else:
                    regions.append((d, cur_a, cur_b))
                    cur_a, cur_b = a, b
            regions.append((d, cur_a, cur_b))

        # Direct ADC per-tile MaxSim [Q, total_tiles] with exact 1-byte inv_norm cosine scaling
        all_tile_max, reg_tile_bounds = ADC.adc_tile_max_regions(
            q_np,
            self._centroids,
            self._codes,
            self._residuals,
            self._lut,
            regions,
            tile_size=TILE,
            inv_norm_u8=self._inv_norm_u8,
            inv_bias=self._inv_bias,
            inv_scale=self._inv_scale,
        )

        scale_spans_parts: dict[int, list[np.ndarray]] = {L: [] for L in scales}
        scale_scores_parts: dict[int, list[np.ndarray]] = {L: [] for L in scales}

        for (d, ta, tb), (t0, t1) in zip(regions, reg_tile_bounds):
            n_reg = tb - ta
            n_tiles = t1 - t0
            tile_max = all_tile_max[:, t0:t1]
            qw_reg = self.tok_qw[ta:tb]
            doc_s, doc_e = int(self.corpus.bounds[d]), int(self.corpus.bounds[d + 1])

            for L in scales:
                min_qwen = TILE * L
                if n_tiles < L:
                    if L == scales[0]:
                        sc = float(tile_max.max(axis=1).sum())
                        aa, bb = _qwen_span_for_tokens(
                            int(qw_reg[0]), int(qw_reg[-1]), doc_s, doc_e, min_qwen
                        )
                        scale_spans_parts[L].append(np.asarray([[d, aa, bb]], dtype=np.int64))
                        scale_scores_parts[L].append(np.asarray([sc], dtype=np.float64))
                    continue
                n_w = n_tiles - L + 1
                best = tile_max[:, :n_w].copy()
                for off_t in range(1, L):
                    np.maximum(best, tile_max[:, off_t : off_t + n_w], out=best)
                w_scores = best.sum(axis=0, dtype=np.float64)
                t_idx = np.arange(n_w, dtype=np.int64)
                tok_a = t_idx * TILE
                tok_b_incl = np.minimum(n_reg - 1, (t_idx + L) * TILE - 1)
                sp_mat = _qwen_spans_vec(
                    qw_reg[tok_a], qw_reg[tok_b_incl], d, doc_s, doc_e, min_qwen
                )
                scale_spans_parts[L].append(sp_mat)
                scale_scores_parts[L].append(w_scores)

        results_per_scale: list[list[tuple[int, int, int, float]]] = []
        for idx_s, L in enumerate(scales):
            if not scale_spans_parts[L]:
                results_per_scale.append([])
                continue
            sp_arr = np.concatenate(scale_spans_parts[L], axis=0)
            sc_arr = np.concatenate(scale_scores_parts[L], axis=0)
            if lp is not None and lam != 0.0 and len(sc_arr) > 1:
                sc_arr = sc_arr + lam * float(sc_arr.std()) * lp[sp_arr[:, 0]]
            limit = n_out if idx_s == 0 else n_extra_scale
            results_per_scale.append(_nms_spans(sp_arr, sc_arr, radius=TILE * L // 2, n_out=limit))

        if len(scales) == 1:
            return [(d, a, b) for d, a, b, _ in results_per_scale[0]]
        return _combine_multiscale(
            results_per_scale[0], results_per_scale[1:], mode="stratified", n_out=n_out
        )

    def _refine_sliding_phase_a(
        self,
        q_np: np.ndarray,
        b_ids: np.ndarray,
        *,
        lp: np.ndarray | None,
        lam: float,
        scales: tuple[int, ...],
        n_out: int,
        expand_margin: int,
        doc_stats: dict[int, tuple[np.ndarray, np.ndarray]],
        mu_global: np.ndarray | None,
        lexical_hits: Sequence[tuple[int, int, int, float]] | None,
        cfg: Any,
    ) -> list[tuple[int, int, int]]:
        """Phase A Stage 1.5: ADC + S_cond + Contextual BM25 fusion + Clause Snapping + Submodular 2K."""
        from cr.search import _adc_native as ADC
        from cr.search.submodular_decoder import (
            align_lexical_scores,
            bayesian_factorized_scores,
            snap_span_to_boundaries,
            submodular_select_windows,
        )

        assert self._centroids is not None and self._codes is not None and self._residuals is not None
        Q = int(q_np.shape[0])

        per_doc: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for bid in b_ids:
            d = int(self.bucket_spans[bid, 0])
            ta, tb = int(self.bucket_tok_bounds[bid, 0]), int(self.bucket_tok_bounds[bid, 1])
            ds, de = int(self.doc_tok_bounds[d]), int(self.doc_tok_bounds[d + 1])
            per_doc[d].append((max(ds, ta - expand_margin), min(de, tb + expand_margin)))

        # Pillar 4B: Inject top contextual lexical passage spans directly into ADC regions
        if lexical_hits and cfg.lex_inject_k > 0:
            for d_h, a_qw, b_qw, _ in lexical_hits[: int(cfg.lex_inject_k)]:
                d = int(d_h)
                if not (0 <= d < len(self.doc_tok_bounds) - 1):
                    continue
                ds, de = int(self.doc_tok_bounds[d]), int(self.doc_tok_bounds[d + 1])
                if de <= ds:
                    continue
                doc_s = int(self.corpus.bounds[d])
                qw_doc = self.tok_qw[ds:de]
                loc_a = int(np.searchsorted(qw_doc, int(a_qw) - doc_s, side="left"))
                loc_b = int(np.searchsorted(qw_doc, int(b_qw) - doc_s, side="right"))
                ta = max(ds, ds + loc_a - 32)
                tb = min(de, ds + max(loc_a + 1, loc_b) + 32)
                if tb > ta:
                    per_doc[d].append((ta, tb))

        regions: list[tuple[int, int, int]] = []
        for d, ivs in per_doc.items():
            ivs.sort()
            cur_a, cur_b = ivs[0]
            for a, b in ivs[1:]:
                if a <= cur_b:
                    cur_b = max(cur_b, b)
                else:
                    regions.append((d, cur_a, cur_b))
                    cur_a, cur_b = a, b
            regions.append((d, cur_a, cur_b))

        if not regions:
            return []

        all_tile_max, reg_tile_bounds = ADC.adc_tile_max_regions(
            q_np,
            self._centroids,
            self._codes,
            self._residuals,
            self._lut,
            regions,
            tile_size=TILE,
            inv_norm_u8=self._inv_norm_u8,
            inv_bias=self._inv_bias,
            inv_scale=self._inv_scale,
        )

        if mu_global is None:
            mu_global = np.median(all_tile_max, axis=1).astype(np.float32)
        ones_q = np.ones(Q, dtype=np.float32)

        # Precompute per-region tile conditional energy for Pillar 4 boundary snapping
        reg_energy: list[np.ndarray] = []
        for (d, _, _), (t0, t1) in zip(regions, reg_tile_bounds):
            mu_d, om_d = doc_stats.get(d, (mu_global, ones_q))
            tm = all_tile_max[:, t0:t1]
            rho = (np.maximum(0.0, tm - mu_d[:, None]) * om_d[:, None]).sum(axis=0, dtype=np.float32)
            reg_energy.append(rho)

        # Collect per-scale sliding windows (vectorized raw + conditional scores)
        scale_spans_p: dict[int, list[np.ndarray]] = {L: [] for L in scales}
        scale_raw_p: dict[int, list[np.ndarray]] = {L: [] for L in scales}
        scale_cond_p: dict[int, list[np.ndarray]] = {L: [] for L in scales}
        scale_meta_p: dict[int, list[np.ndarray]] = {L: [] for L in scales}  # [reg_idx, t_start, t_end]

        for r_idx, ((d, ta, tb), (t0, t1)) in enumerate(zip(regions, reg_tile_bounds)):
            n_reg = tb - ta
            n_tiles = t1 - t0
            tile_max = all_tile_max[:, t0:t1]
            qw_reg = self.tok_qw[ta:tb]
            doc_s, doc_e = int(self.corpus.bounds[d]), int(self.corpus.bounds[d + 1])
            mu_d, om_d = doc_stats.get(d, (mu_global, ones_q))

            for L in scales:
                min_qwen = TILE * L
                if n_tiles < L:
                    if L == scales[0]:
                        v = tile_max.max(axis=1)
                        sc_r = float(v.sum())
                        sc_c = float((np.maximum(0.0, v - mu_d) * om_d).sum())
                        aa, bb = _qwen_span_for_tokens(
                            int(qw_reg[0]), int(qw_reg[-1]), doc_s, doc_e, min_qwen
                        )
                        scale_spans_p[L].append(np.asarray([[d, aa, bb]], dtype=np.int64))
                        scale_raw_p[L].append(np.asarray([sc_r], dtype=np.float64))
                        scale_cond_p[L].append(np.asarray([sc_c], dtype=np.float64))
                        scale_meta_p[L].append(np.asarray([[r_idx, 0, n_tiles]], dtype=np.int32))
                    continue
                n_w = n_tiles - L + 1
                best = tile_max[:, :n_w].copy()
                for off_t in range(1, L):
                    np.maximum(best, tile_max[:, off_t : off_t + n_w], out=best)
                w_raw = best.sum(axis=0, dtype=np.float64)
                w_cond = (
                    np.maximum(0.0, best - mu_d[:, None]) * om_d[:, None]
                ).sum(axis=0, dtype=np.float64)
                t_idx = np.arange(n_w, dtype=np.int64)
                tok_a = t_idx * TILE
                tok_b_incl = np.minimum(n_reg - 1, (t_idx + L) * TILE - 1)
                sp_mat = _qwen_spans_vec(
                    qw_reg[tok_a], qw_reg[tok_b_incl], d, doc_s, doc_e, min_qwen
                )
                meta_mat = np.empty((n_w, 3), dtype=np.int32)
                meta_mat[:, 0] = r_idx
                meta_mat[:, 1] = t_idx
                meta_mat[:, 2] = t_idx + L
                scale_spans_p[L].append(sp_mat)
                scale_raw_p[L].append(w_raw)
                scale_cond_p[L].append(w_cond)
                scale_meta_p[L].append(meta_mat)

        # Per-scale robust scoring + NMS + Pillar 4 snapping on <= ~200 NMS survivors
        surv_spans: list[tuple[int, int, int]] = []
        surv_scores: list[float] = []
        surv_vecs: list[np.ndarray] = []
        surv_mu: list[np.ndarray] = []
        surv_omega: list[np.ndarray] = []
        results_per_scale_legacy: list[list[tuple[int, int, int, float]]] = []

        for idx_s, L in enumerate(scales):
            if not scale_spans_p[L]:
                results_per_scale_legacy.append([])
                continue
            sp_arr = np.concatenate(scale_spans_p[L], axis=0)
            raw_arr = np.concatenate(scale_raw_p[L], axis=0)
            cond_arr = np.concatenate(scale_cond_p[L], axis=0)
            meta_arr = np.concatenate(scale_meta_p[L], axis=0)

            lex_arr = (
                align_lexical_scores(sp_arr, lexical_hits)
                if (cfg.w_lex != 0.0 and lexical_hits)
                else None
            )
            sc_arr = bayesian_factorized_scores(
                sp_arr[:, 0],
                raw_arr,
                cond_arr,
                lp=lp,
                lam=lam,
                alpha_cond=float(cfg.alpha_cond),
                lex_scores=lex_arr,
                w_lex=float(cfg.w_lex),
            )

            lim_s = min(n_out, 120) if idx_s == 0 else (48 if idx_s == 1 else 32)
            keep_idx = _nms_indices(sp_arr, sc_arr, radius=TILE * L // 2, n_out=lim_s)

            scale_res: list[tuple[int, int, int, float]] = []
            for ki in keep_idx:
                r_idx, lt_a, lt_b = int(meta_arr[ki, 0]), int(meta_arr[ki, 1]), int(meta_arr[ki, 2])
                d, ta, tb = regions[r_idx]
                t0, t1 = reg_tile_bounds[r_idx]
                n_reg = tb - ta
                n_tiles = t1 - t0
                tile_max = all_tile_max[:, t0:t1]
                aa, bb = int(sp_arr[ki, 1]), int(sp_arr[ki, 2])
                mu_d, om_d = doc_stats.get(d, (mu_global, ones_q))

                # Pillar 4: Signal-energy adjacent-tile extension + natural clause/sentence snapping
                if cfg.use_boundary_snap:
                    if L <= 6 and n_tiles > (lt_b - lt_a):
                        rho = reg_energy[r_idx]
                        rho_pk = float(rho[lt_a:lt_b].max()) if lt_b > lt_a else 0.0
                        if rho_pk > 1e-6:
                            thr = float(cfg.energy_ext_ratio) * rho_pk
                            ext_l = lt_a > 0 and float(rho[lt_a - 1]) >= thr
                            ext_r = lt_b < n_tiles and float(rho[lt_b]) >= thr
                            if ext_l and ext_r:
                                # Extend toward stronger signal side first (at most +1 tile on tight L=3, +2 on L=6)
                                if float(rho[lt_a - 1]) >= float(rho[lt_b]):
                                    lt_a -= 1
                                else:
                                    lt_b += 1
                            elif ext_l:
                                lt_a -= 1
                            elif ext_r:
                                lt_b += 1
                            qw_reg = self.tok_qw[ta:tb]
                            doc_s, doc_e = int(self.corpus.bounds[d]), int(self.corpus.bounds[d + 1])
                            tok_a = lt_a * TILE
                            tok_b_incl = min(n_reg - 1, lt_b * TILE - 1)
                            aa, bb = _qwen_span_for_tokens(
                                int(qw_reg[tok_a]),
                                int(qw_reg[tok_b_incl]),
                                doc_s,
                                doc_e,
                                min_width=TILE * (lt_b - lt_a),
                            )
                    did = self.corpus.doc_ids[d]
                    doc_s, doc_e = int(self.corpus.bounds[d]), int(self.corpus.bounds[d + 1])
                    aa, bb = snap_span_to_boundaries(
                        self.corpus.texts[did],
                        self.corpus.offsets[d],
                        doc_s,
                        doc_e,
                        aa,
                        bb,
                        max_snap_chars=int(cfg.max_snap_chars),
                        max_snap_tokens=int(cfg.max_snap_tokens),
                    )

                vec_q = tile_max[:, lt_a:lt_b].max(axis=1).astype(np.float32)
                sc_v = float(sc_arr[ki])
                scale_res.append((d, aa, bb, sc_v))
                surv_spans.append((d, aa, bb))
                surv_scores.append(sc_v)
                surv_vecs.append(vec_q)
                surv_mu.append(mu_d)
                surv_omega.append(om_d)

            results_per_scale_legacy.append(scale_res)

        if not surv_spans:
            return []

        if not cfg.use_submodular:
            if len(scales) == 1:
                return [(d, a, b) for d, a, b, _ in results_per_scale_legacy[0][:n_out]]
            return _combine_multiscale(
                results_per_scale_legacy[0],
                results_per_scale_legacy[1:],
                mode="stratified",
                n_out=n_out,
            )

        return submodular_select_windows(
            np.asarray(surv_spans, dtype=np.int64),
            np.asarray(surv_scores, dtype=np.float64),
            np.stack(surv_vecs, axis=0),
            np.stack(surv_mu, axis=0),
            np.stack(surv_omega, axis=0),
            n_out=n_out,
            budget_tokens=int(cfg.budget_tokens),
            gamma_sub=float(cfg.gamma_sub),
            len_penalty=float(cfg.len_penalty),
            overlap_defer_frac=float(cfg.overlap_defer_frac),
        )

    def search(
        self,
        q: torch.Tensor,
        *,
        lp: np.ndarray | None = None,
        lam: float = 0.0,
        top_k_buckets: int = 160,
        n_out: int = 160,
        multiscale: bool = True,
        refine_sliding: bool = True,
        refine_buckets: int = 80,
        expand_margin: int = 96,
        n_ivf_probe: int = 8,
        n_full_scores: int = 1024,
        prior_probe_docs: int = 8,
        prior_probe_k: int = 24,
        layouts: dict[str, DocLayout] | None = None,
        attach_table_headers: bool = False,
        phase_a_cfg: Any | None = None,
        lexical_hits: Sequence[tuple[int, int, int, float]] | None = None,
    ) -> list[tuple[int, int, int]]:
        """Query FastPlaid (global) + adaptive ~1ms AVX2 centroid prior-rescue + Stage 1.5 ADC."""
        from cr.search import _adc_native as ADC

        assert self.plaid is not None, "PlaidChunkFreeIndex is closed"
        q_in = q.detach().to(device="cpu", dtype=torch.float32)
        q_2d = q_in[0] if q_in.ndim == 3 else q_in
        q_np = q_2d.numpy()
        q_3d = q_2d.unsqueeze(0)
        n_buckets = len(self.bucket_spans)
        if n_buckets == 0:
            return []

        # Pillar 1: Entropy-adaptive FastPlaid global probe budget.
        # When Phase A is active and document prior entropy is low (e.g. entity-anchored queries),
        # our ~3ms full-doc AVX2 scan scores 100% of the candidate docs' buckets exhaustively, so
        # global FastPlaid only needs a fast safety-net probe instead of a 380ms full corpus sweep!
        eff_top_k = top_k_buckets
        eff_ivf_probe = n_ivf_probe
        eff_full_scores = n_full_scores
        h_norm_pre: float | None = None
        if phase_a_cfg is not None and refine_sliding and lp is not None and len(lp) > 1:
            from cr.search.doc_router import prior_entropy_norm

            h_norm_pre = prior_entropy_norm(lp)
            z_gap_pre = float(lp.max() - np.median(lp))
            if (
                h_norm_pre < float(phase_a_cfg.low_entropy_thr)
                or z_gap_pre >= float(phase_a_cfg.fast_plaid_zgap_thr)
            ):
                eff_ivf_probe = min(n_ivf_probe, int(phase_a_cfg.low_entropy_ivf_probe))
                eff_full_scores = min(n_full_scores, int(phase_a_cfg.low_entropy_full_scores))
                eff_top_k = min(top_k_buckets, max(int(phase_a_cfg.global_buckets_keep), 64))

        k_req = min(eff_top_k, n_buckets)
        hits = self.plaid.search(
            queries_embeddings=q_3d,
            top_k=k_req,
            n_ivf_probe=eff_ivf_probe,
            n_full_scores=eff_full_scores,
            show_progress=False,
        )[0]
        if not hits:
            return []

        b_ids = np.asarray([int(h[0]) for h in hits], dtype=np.int64)
        scores = np.asarray([float(h[1]) for h in hits], dtype=np.float64)
        global_std = float(scores.std()) if len(scores) > 1 else 1.0

        if phase_a_cfg is not None and refine_sliding:
            from cr.search.doc_router import prior_entropy_norm
            from cr.search.submodular_decoder import (
                bayesian_factorized_scores,
                compute_doc_token_stats,
                robust_zscore,
            )

            cfg = phase_a_cfg
            n_docs = len(self._doc_bucket_ids)

            # Pillar 1: Entropy-adaptive full-doc AVX2 scan (removes doc_counts >= 4 crowding bug!)
            scan_docs: list[int] = []
            seen_scan: set[int] = set()
            if lp is not None and len(lp) > 0:
                h_norm = h_norm_pre if h_norm_pre is not None else prior_entropy_norm(lp)
                k_scan = int(
                    np.clip(
                        round(cfg.k_scan_min + (cfg.k_scan_max - cfg.k_scan_min) * h_norm),
                        cfg.k_scan_min,
                        cfg.k_scan_max,
                    )
                )
                k_take = min(k_scan, len(lp))
                cand_docs = (
                    np.argpartition(-lp, k_take - 1)[:k_take]
                    if k_take < len(lp)
                    else np.arange(len(lp))
                )
                cand_docs = cand_docs[np.argsort(-lp[cand_docs], kind="stable")]
                lp_max = float(lp[cand_docs[0]])
                for idx_c, d_raw in enumerate(cand_docs.tolist()):
                    d = int(d_raw)
                    if idx_c < cfg.k_scan_min or float(lp[d]) >= lp_max - float(cfg.prior_lp_margin):
                        if 0 <= d < n_docs and d not in seen_scan:
                            scan_docs.append(d)
                            seen_scan.add(d)

            # Always include top semantic docs from global FastPlaid so open/paraphrase queries
            # also get unbiased whole-doc stats even when lexical prior is flat.
            if cfg.extra_semantic_docs > 0:
                added_sem = 0
                for bid in b_ids.tolist():
                    d = int(self.bucket_spans[bid, 0])
                    if d not in seen_scan and 0 <= d < n_docs:
                        scan_docs.append(d)
                        seen_scan.add(d)
                        added_sem += 1
                        if added_sem >= int(cfg.extra_semantic_docs):
                            break

            # Gather ALL buckets of selected scan_docs (within max_scan_buckets budget, >= 1 full doc)
            all_scan_bids: list[int] = []
            doc_slices: list[tuple[int, int, int]] = []  # (doc_i, start_idx, end_idx)
            max_sb = int(cfg.max_scan_buckets)
            for d in scan_docs:
                d_bids = self._doc_bucket_ids[d]
                if not d_bids:
                    continue
                if doc_slices and (len(all_scan_bids) + len(d_bids) > max_sb):
                    continue
                s0 = len(all_scan_bids)
                all_scan_bids.extend(d_bids)
                doc_slices.append((d, s0, len(all_scan_bids)))

            doc_stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            mu_global: np.ndarray | None = None
            cond_bids_sel = np.zeros(0, dtype=np.int64)
            raw_scan_bids_sel = np.zeros(0, dtype=np.int64)

            if all_scan_bids and self._centroids is not None and self._codes is not None:
                scan_mat = ADC.centroid_bucket_maxsim_matrix(
                    q_np, self._centroids, self._codes, self.bucket_tok_bounds, all_scan_bids
                )
                mu_global = np.median(scan_mat, axis=0).astype(np.float32)
                scan_bids_arr = np.asarray(all_scan_bids, dtype=np.int64)
                scan_docs_arr = self.bucket_spans[scan_bids_arr, 0]
                s_cond_all = np.empty(len(all_scan_bids), dtype=np.float64)
                s_raw_all = scan_mat.sum(axis=1, dtype=np.float64)

                for d, s0, s1 in doc_slices:
                    mat_d = scan_mat[s0:s1]
                    mu_d, omega_d, _ = compute_doc_token_stats(
                        mat_d,
                        gamma_hdr=float(cfg.gamma_hdr),
                        hdr_weight_floor=float(cfg.hdr_weight_floor),
                        hdr_power=float(cfg.hdr_power),
                        hdr_frac=float(cfg.hdr_frac),
                        hdr_min_buckets=int(cfg.hdr_min_buckets),
                        hdr_max_buckets=int(cfg.hdr_max_buckets),
                    )
                    # Cross-doc-safe floor: max(mu_global, mu_d)
                    mu_ref_d = np.maximum(mu_global, mu_d).astype(np.float32)
                    doc_stats[d] = (mu_ref_d, omega_d)
                    s_cond_all[s0:s1] = (
                        np.maximum(0.0, mat_d - mu_ref_d[None, :]) * omega_d[None, :]
                    ).sum(axis=1, dtype=np.float64)

                if cfg.cond_buckets_keep > 0:
                    rc = bayesian_factorized_scores(
                        scan_docs_arr,
                        s_raw_all,
                        s_cond_all,
                        lp=lp,
                        lam=lam,
                        alpha_cond=max(float(cfg.alpha_cond), 0.75) if cfg.gamma_hdr > 0 else float(cfg.alpha_cond),
                    )
                    kc = min(int(cfg.cond_buckets_keep), len(scan_bids_arr))
                    idx_c = np.argpartition(-rc, kc - 1)[:kc] if kc < len(rc) else np.arange(len(rc))
                    idx_c = idx_c[np.argsort(-rc[idx_c], kind="stable")]
                    cond_bids_sel = scan_bids_arr[idx_c]
                if cfg.raw_scan_buckets_keep > 0:
                    lp_term_scan = (
                        float(lam) * lp[scan_docs_arr] if (lp is not None and lam != 0.0) else 0.0
                    )
                    rr = robust_zscore(s_raw_all) + lp_term_scan
                    kr = min(int(cfg.raw_scan_buckets_keep), len(scan_bids_arr))
                    idx_r = np.argpartition(-rr, kr - 1)[:kr] if kr < len(rr) else np.arange(len(rr))
                    idx_r = idx_r[np.argsort(-rr[idx_r], kind="stable")]
                    raw_scan_bids_sel = scan_bids_arr[idx_r]

            # Global FastPlaid buckets ranked with robust z-score + prior (immune to outlier std inflation)
            if lp is not None and lam != 0.0 and len(scores) > 1:
                rank_glob = robust_zscore(scores) + float(lam) * lp[self.bucket_spans[b_ids, 0]]
                kg = min(int(cfg.global_buckets_keep), len(b_ids))
                top_glob = b_ids[np.argsort(-rank_glob, kind="stable")[:kg]]
            else:
                top_glob = b_ids[: min(int(cfg.global_buckets_keep), len(b_ids))]

            # Unified deduplicated bucket set for Stage 1.5 ADC (zero cover-page crowding!)
            merged_bids = np.unique(np.concatenate([top_glob, cond_bids_sel, raw_scan_bids_sel]))
            scales = (3, 6, 12) if multiscale else (3,)
            wins = self._refine_sliding_phase_a(
                q_np,
                merged_bids,
                lp=lp,
                lam=lam,
                scales=scales,
                n_out=n_out,
                expand_margin=expand_margin,
                doc_stats=doc_stats,
                mu_global=mu_global,
                lexical_hits=lexical_hits,
                cfg=cfg,
            )
            if attach_table_headers:
                wins = _attach_table_headers(wins, self.corpus, layouts)
            return wins

        def _rescue_prior_buckets(existing_bids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Scan under-represented top prior docs via ~1ms AVX2 centroid MaxSim (zero crowding)."""
            if (
                lp is None
                or lam == 0.0
                or prior_probe_docs <= 0
                or prior_probe_k <= 0
                or len(lp) <= 1
                or k_req >= n_buckets
                or self._centroids is None
                or self._codes is None
            ):
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
            k_docs = min(int(prior_probe_docs), len(lp))
            if k_docs < len(lp):
                cand_docs = np.argpartition(-lp, k_docs - 1)[:k_docs]
            else:
                cand_docs = np.arange(len(lp))
            cand_docs = cand_docs[np.argsort(-lp[cand_docs], kind="stable")]
            lp_max = float(lp[cand_docs[0]])
            top_docs = [int(d) for d in cand_docs if float(lp[d]) >= lp_max - 3.5]
            if not top_docs:
                top_docs = [int(cand_docs[0])]

            # Only scan prior docs that have < 4 buckets already selected from global Probe 1
            existing_set = set(existing_bids.tolist())
            doc_counts: dict[int, int] = defaultdict(int)
            for bid in existing_bids.tolist():
                doc_counts[int(self.bucket_spans[bid, 0])] += 1

            sub_bids: list[int] = []
            for d in top_docs:
                if doc_counts[d] >= 4:
                    continue
                if 0 <= d < len(self._doc_bucket_ids):
                    for bid in self._doc_bucket_ids[d]:
                        if bid not in existing_set:
                            sub_bids.append(bid)
            if not sub_bids:
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

            sub_scores = ADC.centroid_bucket_maxsim(
                q_np, self._centroids, self._codes, self.bucket_tok_bounds, sub_bids
            ).astype(np.float64)
            sub_arr = np.asarray(sub_bids, dtype=np.int64)
            sub_std = float(sub_scores.std()) if len(sub_scores) > 1 else global_std
            sub_rank = sub_scores + lam * max(sub_std, 0.25) * lp[self.bucket_spans[sub_arr, 0]]
            take = min(int(prior_probe_k), len(sub_arr))
            if take < len(sub_arr):
                top_i = np.argpartition(-sub_rank, take - 1)[:take]
                top_i = top_i[np.argsort(-sub_rank[top_i], kind="stable")]
            else:
                top_i = np.argsort(-sub_rank, kind="stable")
            return sub_arr[top_i], sub_scores[top_i]

        if refine_sliding:
            # Select top global semantic buckets using ONLY global_std (zero std inflation/crowding)
            if lp is not None and lam != 0.0 and len(scores) > 1:
                rank_sc = scores + lam * global_std * lp[self.bucket_spans[b_ids, 0]]
                top_b = b_ids[np.argsort(-rank_sc, kind="stable")[:refine_buckets]]
            else:
                top_b = b_ids[:refine_buckets]
            # Union with rescued buckets from under-represented top prior docs (never evicts Probe 1!)
            rescue_b, _ = _rescue_prior_buckets(top_b)
            if len(rescue_b) > 0:
                top_b = np.concatenate([top_b, rescue_b])
            scales = (3, 6, 12) if multiscale else (3,)
            wins = self._refine_sliding_multiscale(
                q_np,
                top_b,
                lp=lp,
                lam=lam,
                scales=scales,
                n_out=n_out,
                n_extra_scale=24,
                expand_margin=expand_margin,
            )
        else:
            rescue_b, rescue_sc = _rescue_prior_buckets(b_ids)
            if len(rescue_b) > 0:
                b_ids = np.concatenate([b_ids, rescue_b])
                scores = np.concatenate([scores, rescue_sc])
            spans = self.bucket_spans[b_ids]
            raw_spans = self.bucket_raw_spans[b_ids]
            doc_pos = self.bucket_doc_pos[b_ids]
            if lp is not None and lam != 0.0:
                scores = scores + lam * global_std * lp[spans[:, 0]]
            base_res = _nms_spans(spans, scores, radius=48, n_out=n_out)
            if not multiscale:
                wins = [(d, a, b) for d, a, b, _ in base_res]
            else:
                med_res, long_res = _consolidate_buckets_multiscale(
                    raw_spans, doc_pos, scores, self.corpus.bounds, max_extra=24
                )
                wins = _combine_multiscale(
                    base_res, [med_res, long_res], mode="stratified", n_out=n_out
                )

        if attach_table_headers:
            wins = _attach_table_headers(wins, self.corpus, layouts)
        return wins


def _consolidate_buckets_multiscale(
    raw_spans: np.ndarray,
    doc_pos: np.ndarray,
    scores: np.ndarray,
    bounds: np.ndarray,
    *,
    max_extra: int = 24,
) -> tuple[list[tuple[int, int, int, float]], list[tuple[int, int, int, float]]]:
    """Stage 1.5 CPU multiscale synthesis from top-K PLAID buckets (zero extra matmuls).

    Merges adjacent/near-adjacent buckets in the same document (within 2-3 bucket positions)
    into coherent ~192- and ~384-token windows, scored by top score + neighbor reinforcement.
    """
    by_doc: dict[int, list[tuple[int, int, int, float]]] = defaultdict(list)
    for i in range(len(scores)):
        d, a, b = int(raw_spans[i, 0]), int(raw_spans[i, 1]), int(raw_spans[i, 2])
        by_doc[d].append((int(doc_pos[i]), a, b, float(scores[i])))

    med_cands: list[tuple[int, int, int, float]] = []
    long_cands: list[tuple[int, int, int, float]] = []

    for d, items in by_doc.items():
        s, e = int(bounds[d]), int(bounds[d + 1])
        items.sort(key=lambda x: x[0])
        n = len(items)
        # Cluster nearby buckets for 192-token (gap <= 2 buckets) and 384-token (gap <= 5 buckets)
        for i in range(n):
            p0, a0, b0, sc0 = items[i]
            # Medium (~192 tok): combine with any neighbors within 2 bucket steps
            best_b = b0
            sum_sc = sc0
            cnt = 1
            for j in range(i + 1, n):
                if items[j][0] - p0 <= 2:
                    best_b = max(best_b, items[j][2])
                    sum_sc += items[j][3]
                    cnt += 1
                else:
                    break
            if cnt >= 2:
                aa, bb = _qwen_span_for_tokens(a0 - s, best_b - s - 1, s, e, min_width=192)
                # Reward multi-bucket cluster reinforcement
                med_cands.append((d, aa, bb, sc0 + 0.35 * (sum_sc - sc0)))

            # Long (~384 tok): combine within 5 bucket steps
            best_b_l = b0
            sum_sc_l = sc0
            cnt_l = 1
            for j in range(i + 1, n):
                if items[j][0] - p0 <= 5:
                    best_b_l = max(best_b_l, items[j][2])
                    sum_sc_l += items[j][3]
                    cnt_l += 1
                else:
                    break
            if cnt_l >= 2:
                aa, bb = _qwen_span_for_tokens(a0 - s, best_b_l - s - 1, s, e, min_width=384)
                long_cands.append((d, aa, bb, sc0 + 0.30 * (sum_sc_l - sc0)))

    def _dedup(cands: list[tuple[int, int, int, float]], radius: int) -> list[tuple[int, int, int, float]]:
        if not cands:
            return []
        sp = np.asarray([(d, a, b) for d, a, b, _ in cands], dtype=np.int64)
        sc = np.asarray([x[3] for x in cands], dtype=np.float64)
        return _nms_spans(sp, sc, radius=radius, n_out=max_extra)

    return _dedup(med_cands, radius=96), _dedup(long_cands, radius=192)


# ---------------------------------------------------------------------------
# Stage 2 Rerankers: Profile B2 (CPU ONNX INT8) & Profile B3 (GPU Prefix Cache)
# ---------------------------------------------------------------------------


def passage_text_for_reranker(
    corpus: E.DevCorpus,
    span: tuple[int, int, int],
    layouts: dict[str, DocLayout] | None = None,
    *,
    enrich_context: bool = True,
    include_doc_title: bool = False,
) -> str:
    """Extract passage text for Stage 2 cross-encoder, optionally enriched with title/heading/table header."""
    d, a, b = int(span[0]), int(span[1]), int(span[2])
    s = int(corpus.bounds[d])
    doc_id = corpus.doc_ids[d]
    off = corpus.offsets[d]
    text = corpus.texts[doc_id]
    c0, c1 = int(off[a - s, 0]), int(off[b - s - 1, 1])
    body = text[c0:c1]
    if not enrich_context or layouts is None:
        return body
    layout = layouts.get(doc_id)
    if layout is None:
        return body
    prefix_parts: list[str] = []
    if include_doc_title and layout.title:
        prefix_parts.append(f"Document: {layout.title}")
    heading = layout.active_heading(c0)
    if heading:
        prefix_parts.append(f"Section: {heading}")
    hdr_chars = layout.table_header_for_char_span(c0, c1)
    if hdr_chars is not None:
        hdr_txt = _clean_snippet(text[hdr_chars[0] : hdr_chars[1]], 180)
        if hdr_txt:
            prefix_parts.append(f"Table header: {hdr_txt}")
    if not prefix_parts:
        return body
    return "[" + " | ".join(prefix_parts) + "]\n" + body


class OnnxCrossEncoderCPU:
    """Profile B2: lightweight INT8 ONNX multilingual cross-encoder on CPU.

    Default: ``Horizon-Labs/multilingual-reranker-small`` (``onnx/model_quantized.onnx``, Apache 2.0).
    """

    def __init__(
        self,
        model_name: str = "Horizon-Labs/multilingual-reranker-small",
        *,
        onnx_filename: str = "onnx/model_quantized.onnx",
        n_threads: int = 4,
        max_length: int = 384,
        batch_size: int = 8,
        local_files_only: bool = False,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download, snapshot_download
        from transformers import AutoTokenizer

        path = Path(
            snapshot_download(
                model_name,
                allow_patterns=[
                    "*.json",
                    "tokenizer*",
                    "sentencepiece*",
                    "spm*",
                    onnx_filename,
                ],
                local_files_only=local_files_only,
            )
        )
        onnx_path = path / onnx_filename
        if not onnx_path.is_file():
            onnx_path = Path(
                hf_hub_download(
                    model_name, filename=onnx_filename, local_files_only=local_files_only
                )
            )
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(n_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        # Sort by character length for minimal padding within mini-batches
        order = sorted(range(len(passages)), key=lambda i: -len(passages[i]))
        out = np.zeros(len(passages), dtype=np.float32)
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            batch_p = [passages[i] for i in idx]
            enc = self.tok(
                [query] * len(batch_p),
                batch_p,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            feed = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
            if "token_type_ids" in self.input_names and "token_type_ids" in enc:
                feed["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
            logits = self.session.run(None, feed)[0]
            if logits.ndim == 2 and logits.shape[1] == 1:
                vals = logits[:, 0]
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                vals = logits[:, 1] - logits[:, 0]
            else:
                vals = logits.reshape(-1)
            out[idx] = vals.astype(np.float32)
        return out


class QwenPrefixCachedRerankerGPU:
    """Profile B3: ``Qwen/Qwen3-Reranker-0.6B`` on GPU with exact Shared-Prefix Cascade Attention.

    Precomputes the static system + instruction KV cache once at init, extends it with the query
    prefix ONCE per query (never cloning K/V across candidates), and scores dynamically packed
    token-budget batches of candidate continuations via split cuDNN FlashAttention (native GQA,
    exact online-softmax LSE merge, zero 4D attention mask, 2-row ``yes``/``no`` lm_head).
    Mathematically equivalent to full uncached scoring on both Windows and Linux.
    """

    PREFIX_SYSTEM = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and the Instruct "
        'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        *,
        device: str = "cuda",
        max_doc_tokens: int = 512,
        batch_size: int = 64,
        max_batch_tokens: int = 6144,
        use_cascade: bool = True,
        allow_fp16_accum: bool = True,
        local_files_only: bool = True,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from cr.search._triton_ops import has_triton_ops

        self.device = device
        self.max_doc_tokens = int(max_doc_tokens)
        self.batch_size = int(batch_size)
        self.max_batch_tokens = int(max_batch_tokens)
        self._has_fp16_acc = (
            bool(allow_fp16_accum)
            and str(device).startswith("cuda")
            and torch.cuda.is_available()
            and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
        )
        if str(device).startswith("cuda") and torch.cuda.is_available():
            # fp16 + allow_fp16_accumulation unlocks 2x Tensor Core throughput on Ampere/Ada GeForce
            self.dtype = (
                torch.float16
                if self._has_fp16_acc
                else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            )
        else:
            self.dtype = torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.mod = (
            AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=self.dtype,
                attn_implementation="sdpa",
                local_files_only=local_files_only,
            )
            .eval()
            .to(device)
        )
        self.id_yes = int(self.tok.convert_tokens_to_ids("yes"))
        self.id_no = int(self.tok.convert_tokens_to_ids("no"))
        self.pad_id = int(
            self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        )
        self.suffix_ids: list[int] = self.tok(self.SUFFIX, add_special_tokens=False)["input_ids"]
        # Pre-extract just the 2 rows of lm_head for yes/no (10,000x cheaper than full vocab projection)
        self._yn_weight = self.mod.lm_head.weight[[self.id_yes, self.id_no]].detach().float()
        self._yn_bias = (
            self.mod.lm_head.bias[[self.id_yes, self.id_no]].detach().float()
            if self.mod.lm_head.bias is not None
            else None
        )

        cfg = self.mod.config
        self._n_layers = int(cfg.num_hidden_layers)
        self._n_heads = int(cfg.num_attention_heads)
        self._n_kv_heads = int(getattr(cfg, "num_key_value_heads", self._n_heads))
        self._head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self._n_heads))
        self._gqa_group = self._n_heads // self._n_kv_heads
        self._rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        has_sliding = any(
            getattr(layer.self_attn, "sliding_window", None) is not None
            for layer in self.mod.model.layers
        )
        has_qkv_bias = any(
            layer.self_attn.q_proj.bias is not None
            or layer.self_attn.k_proj.bias is not None
            or layer.self_attn.v_proj.bias is not None
            for layer in self.mod.model.layers
        )
        self.use_cascade = (
            bool(use_cascade)
            and str(device).startswith("cuda")
            and torch.cuda.is_available()
            and not has_sliding
            and self.dtype in (torch.bfloat16, torch.float16)
        )
        self._use_triton_ops = self.use_cascade and has_triton_ops() and not has_qkv_bias

        # Pre-fuse QKV and Gate+Up weights per layer (reduces 5 GEMMs/layer -> 2 GEMMs/layer)
        self._fused_qkv_w: list[torch.Tensor] = []
        self._fused_gu_w: list[torch.Tensor] = []
        if self._use_triton_ops:
            for layer in self.mod.model.layers:
                a = layer.self_attn
                m = layer.mlp
                self._fused_qkv_w.append(
                    torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], dim=0).contiguous()
                )
                self._fused_gu_w.append(
                    torch.cat([m.gate_proj.weight, m.up_proj.weight], dim=0).contiguous()
                )

        # Precompute static system + instruction prefix KV once at init
        static_str = self.PREFIX_SYSTEM + f"<Instruct>: {self.INSTRUCT}\n<Query>:"
        self._static_ids: list[int] = self.tok(static_str, add_special_tokens=False)["input_ids"]
        self._static_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.use_cascade and self._static_ids:
            self._static_kv = self._encode_prefix_kv(self._static_ids)

    @torch.inference_mode()
    def _encode_prefix_kv(
        self,
        ids_list: list[int],
        base_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        base_len: int = 0,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Run Qwen3 layers on a single prefix sequence [1, L] and return per-layer (K, V)."""
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        L = len(ids_list)
        ids_t = torch.tensor([ids_list], dtype=torch.long, device=self.device)
        pos_t = torch.arange(base_len, base_len + L, dtype=torch.long, device=self.device).unsqueeze(0)
        h = self.mod.model.embed_tokens(ids_t)
        cos, sin = self.mod.model.rotary_emb(h, pos_t)

        out_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.mod.model.layers):
            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(hn).view(1, L, self._n_heads, self._head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(hn).view(1, L, self._n_kv_heads, self._head_dim)).transpose(1, 2)
            v = attn.v_proj(hn).view(1, L, self._n_kv_heads, self._head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            if base_kv is not None and base_len > 0:
                kb, vb = base_kv[idx]
                kb_s = kb[:, :, :base_len, :].contiguous()
                vb_s = vb[:, :, :base_len, :].contiguous()
                k_full = torch.cat([kb_s, k], dim=2).contiguous()
                v_full = torch.cat([vb_s, v], dim=2).contiguous()
                kb_rep = kb_s.repeat_interleave(self._gqa_group, dim=1)
                vb_rep = vb_s.repeat_interleave(self._gqa_group, dim=1)
                k_rep = k.repeat_interleave(self._gqa_group, dim=1)
                v_rep = v.repeat_interleave(self._gqa_group, dim=1)
                o_pre, lse_pre = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q, kb_rep, vb_rep, None, True, 0.0, False
                )[:2]
                o_loc, lse_loc = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q, k_rep, v_rep, None, True, 0.0, True
                )[:2]
                # CUTLASS efficient_attention pads lse seq dim to a multiple of 32
                lse_pre = lse_pre[..., :L].unsqueeze(-1)
                lse_loc = lse_loc[..., :L].unsqueeze(-1)
                lse_max = torch.maximum(lse_pre, lse_loc)
                w_pre = torch.exp(lse_pre - lse_max)
                w_loc = torch.exp(lse_loc - lse_max)
                ao = ((o_pre.float() * w_pre + o_loc.float() * w_loc) / (w_pre + w_loc)).to(h.dtype)
            else:
                k_full = k.contiguous()
                v_full = v.contiguous()
                ao = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q,
                    k_full.repeat_interleave(self._gqa_group, dim=1),
                    v_full.repeat_interleave(self._gqa_group, dim=1),
                    None,
                    False,
                    0.0,
                    True,
                )[0]

            out_kv.append((k_full, v_full))
            ao = attn.o_proj(ao.transpose(1, 2).reshape(1, L, self._n_heads * self._head_dim))
            h = residual + ao
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return out_kv

    @torch.inference_mode()
    def _forward_cascade_batch(
        self,
        ids: torch.Tensor,
        pos_ids: torch.Tensor,
        last_idx: torch.Tensor,
        prefix_kv: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Exact Shared-Prefix Split Cascade Attention using fused Triton ops + CUTLASS SDPA.

        Never clones prefix K/V across candidates; reads ``prefix_kv[l]`` ONCE per layer in
        Tensor Cores and combines with causal local attention via fused Triton online-softmax merge.
        Returns normalized final-token hidden states ``[B, hidden_size]`` in float32.
        """
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        from cr.search._triton_ops import (
            triton_cascade_merge,
            triton_qkv_norm_rope_pack,
            triton_rmsnorm,
            triton_swiglu,
        )

        B, L = int(ids.shape[0]), int(ids.shape[1])
        Hq, Hkv, G, D = self._n_heads, self._n_kv_heads, self._gqa_group, self._head_dim
        h = self.mod.model.embed_tokens(ids)
        # All rows in batch share identical continuation positions [n_pre .. n_pre + L - 1]
        cos_1, sin_1 = self.mod.model.rotary_emb(h[:1], pos_ids[:1])

        if self._use_triton_ops:
            cos_1d = cos_1[0]
            sin_1d = sin_1[0]
            eps = self._rms_eps
            for idx, layer in enumerate(self.mod.model.layers):
                attn = layer.self_attn
                hn = triton_rmsnorm(h, layer.input_layernorm.weight, eps)
                qkv = F.linear(hn, self._fused_qkv_w[idx])
                q, q_flat, k_rep, v_rep = triton_qkv_norm_rope_pack(
                    qkv,
                    attn.q_norm.weight,
                    attn.k_norm.weight,
                    cos_1d,
                    sin_1d,
                    Hq=Hq,
                    Hkv=Hkv,
                    D=D,
                    eps=eps,
                )
                k_pre, v_pre = prefix_kv[idx]
                o_pre_f, lse_pre_f = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q_flat, k_pre, v_pre, None, True, 0.0, False
                )[:2]
                o_loc, lse_loc = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q, k_rep, v_rep, None, True, 0.0, True
                )[:2]
                ao_flat = triton_cascade_merge(
                    o_pre_f, lse_pre_f, o_loc, lse_loc, B=B, Hkv=Hkv, G=G, L=L
                )
                h = h + attn.o_proj(ao_flat)

                hn2 = triton_rmsnorm(h, layer.post_attention_layernorm.weight, eps)
                gu = F.linear(hn2, self._fused_gu_w[idx])
                h = h + layer.mlp.down_proj(triton_swiglu(gu))
        else:
            cos = cos_1.expand(B, -1, -1)
            sin = sin_1.expand(B, -1, -1)
            for idx, layer in enumerate(self.mod.model.layers):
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

        # Only RMSNorm the B last-token hidden states we actually project to yes/no
        h_last = h[torch.arange(B, device=self.device), last_idx]
        return self.mod.model.norm(h_last).float()

    @staticmethod
    def _clone_cache_for_batch(prefix_cache, batch_size: int):
        """Create a fresh DynamicCache repeating prefix K/V ``batch_size`` times (CPU fallback)."""
        from transformers.cache_utils import DynamicCache

        new_cache = DynamicCache()
        if hasattr(prefix_cache, "layers"):
            for layer_idx, layer in enumerate(prefix_cache.layers):
                k = layer.keys.expand(batch_size, -1, -1, -1).contiguous()
                v = layer.values.expand(batch_size, -1, -1, -1).contiguous()
                new_cache.update(k, v, layer_idx)
        else:
            for layer_idx, (k, v) in enumerate(zip(prefix_cache.key_cache, prefix_cache.value_cache)):
                new_cache.update(
                    k.expand(batch_size, -1, -1, -1).contiguous(),
                    v.expand(batch_size, -1, -1, -1).contiguous(),
                    layer_idx,
                )
        return new_cache

    def _pack_batches(self, order: list[int], conts: list[list[int]]) -> list[list[int]]:
        """Length-coherent dynamic token-budget batching (keeps padding waste < ~5%)."""
        batches: list[list[int]] = []
        i = 0
        n = len(order)
        while i < n:
            max_l = max(1, len(conts[order[i]]))
            min_coherent = max(1, min(max_l - 24, int(max_l * 0.72)))
            max_take = max(1, min(self.batch_size, self.max_batch_tokens // max_l))
            j = i + 1
            lim = min(n, i + max_take)
            while j < lim and len(conts[order[j]]) >= min_coherent:
                j += 1
            batches.append(order[i:j])
            i = j
        return batches

    @torch.inference_mode()
    def score_logits(self, query: str, passages: list[str]) -> np.ndarray:
        """Return exact ``logit('yes') - logit('no')`` float32 scores (ideal for distillation)."""
        if not passages:
            return np.zeros(0, dtype=np.float32)

        prev_fp16_acc = (
            torch.backends.cuda.matmul.allow_fp16_accumulation
            if self._has_fp16_acc
            else None
        )
        if self._has_fp16_acc and self.dtype == torch.float16:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        try:
            return self._score_logits_inner(query, passages)
        finally:
            if prev_fp16_acc is not None:
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc

    def _score_logits_inner(self, query: str, passages: list[str]) -> np.ndarray:

        prefix_str = (
            self.PREFIX_SYSTEM
            + f"<Instruct>: {self.INSTRUCT}\n<Query>: {query}\n<Document>: "
        )
        pre_ids: list[int] = self.tok(prefix_str, add_special_tokens=False)["input_ids"]
        n_pre = len(pre_ids)

        # Single batched Rust tokenizer call for all passages
        raw_docs: list[list[int]] = self.tok(passages, add_special_tokens=False)["input_ids"]
        conts = [d_ids[: self.max_doc_tokens] + self.suffix_ids for d_ids in raw_docs]

        order = sorted(range(len(conts)), key=lambda i: -len(conts[i]))
        batches = self._pack_batches(order, conts)
        out_logits = np.zeros(len(conts), dtype=np.float32)

        if self.use_cascade:
            # Reuse longest exact matching token prefix from precomputed static system KV
            match_len = 0
            lim = min(len(self._static_ids), n_pre)
            while match_len < lim and self._static_ids[match_len] == pre_ids[match_len]:
                match_len += 1
            if match_len > 0 and match_len < n_pre:
                prefix_kv = self._encode_prefix_kv(
                    pre_ids[match_len:], base_kv=self._static_kv, base_len=match_len
                )
            elif match_len == n_pre and self._static_kv:
                prefix_kv = [(k[:, :, :n_pre, :], v[:, :, :n_pre, :]) for k, v in self._static_kv]
            else:
                prefix_kv = self._encode_prefix_kv(pre_ids)

            for idx in batches:
                B = len(idx)
                lens = [len(conts[i]) for i in idx]
                max_l = lens[0]  # sorted descending
                ids_np = np.full((B, max_l), self.pad_id, dtype=np.int64)
                for row, i in enumerate(idx):
                    n = lens[row]
                    ids_np[row, :n] = conts[i]
                ids = torch.from_numpy(ids_np).to(self.device, non_blocking=True)
                pos = (
                    torch.arange(n_pre, n_pre + max_l, dtype=torch.long, device=self.device)
                    .unsqueeze(0)
                    .expand(B, -1)
                )
                last_idx = torch.tensor([n - 1 for n in lens], dtype=torch.long, device=self.device)
                h_last = self._forward_cascade_batch(ids, pos, last_idx, prefix_kv)
                yn = F.linear(h_last, self._yn_weight, self._yn_bias)
                out_logits[idx] = (yn[:, 0] - yn[:, 1]).cpu().numpy()
            return out_logits

        # Standard HuggingFace DynamicCache fallback (CPU / non-CUDA)
        pre_t = torch.tensor([pre_ids], dtype=torch.long, device=self.device)
        prefix_cache = self.mod.model(input_ids=pre_t, use_cache=True).past_key_values
        for idx in batches:
            B = len(idx)
            lens = [len(conts[i]) for i in idx]
            max_l = lens[0]
            ids_np = np.full((B, max_l), self.pad_id, dtype=np.int64)
            mask_np = np.zeros((B, n_pre + max_l), dtype=np.int64)
            mask_np[:, :n_pre] = 1
            for row, i in enumerate(idx):
                n = lens[row]
                ids_np[row, :n] = conts[i]
                mask_np[row, n_pre : n_pre + n] = 1
            ids = torch.from_numpy(ids_np).to(self.device)
            mask = torch.from_numpy(mask_np).to(self.device)
            pos = (
                torch.arange(n_pre, n_pre + max_l, dtype=torch.long, device=self.device)
                .unsqueeze(0)
                .expand(B, -1)
            )
            batch_cache = self._clone_cache_for_batch(prefix_cache, B)
            hidden = self.mod.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                cache=batch_cache,
                use_cache=True,
            ).last_hidden_state
            last_idx = torch.tensor([n - 1 for n in lens], dtype=torch.long, device=self.device)
            h_last = hidden[torch.arange(B, device=self.device), last_idx].float()
            yn = F.linear(h_last, self._yn_weight, self._yn_bias)
            out_logits[idx] = (yn[:, 0] - yn[:, 1]).cpu().numpy()

        return out_logits

    @torch.inference_mode()
    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Return ``P(yes | yes or no) = sigmoid(logit_yes - logit_no)`` in ``[0, 1]``."""
        logits = self.score_logits(query, passages)
        if len(logits) == 0:
            return logits
        # Numerically stable sigmoid
        pos = logits >= 0
        out = np.empty_like(logits, dtype=np.float32)
        out[pos] = 1.0 / (1.0 + np.exp(-logits[pos]))
        ez = np.exp(logits[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out


def rerank_candidates(
    query: str,
    candidates: list[tuple[int, int, int]],
    corpus: E.DevCorpus,
    score_fn: Callable[[str, list[str]], np.ndarray],
    *,
    top_k: int = 32,
    layouts: dict[str, DocLayout] | None = None,
    enrich_context: bool = True,
    include_doc_title: bool = False,
    lp: np.ndarray | None = None,
    prior_weight: float = 0.0,
    attach_table_headers: bool = False,
) -> list[tuple[int, int, int]]:
    """Stage 2 rerank of top-``top_k`` Stage 1 candidates, preserving tail after ``top_k``."""
    if not candidates:
        return []
    head = candidates[:top_k]
    tail = candidates[top_k:]
    texts = [
        passage_text_for_reranker(
            corpus, w, layouts, enrich_context=enrich_context, include_doc_title=include_doc_title
        )
        for w in head
    ]
    scores = np.asarray(score_fn(query, texts), dtype=np.float64).reshape(-1)
    if len(scores) != len(head):
        raise ValueError(f"Expected {len(head)} rerank scores, got {len(scores)}")
    if lp is not None and prior_weight > 0.0:
        priors = np.asarray([float(lp[int(w[0])]) for w in head], dtype=np.float64)
        scores = scores + float(prior_weight) * priors
    order = np.argsort(-scores, kind="stable")
    reranked = [head[int(i)] for i in order] + tail
    if attach_table_headers:
        reranked = _attach_table_headers(reranked, corpus, layouts)
    return reranked
