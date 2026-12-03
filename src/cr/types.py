"""Shared data types across modules.

Contract: docs/01-architecture-and-repository.md §"Shared Types (`cr/types.py`)".
If a field changes, update that specification first and then this module.

Conventions:
- Token intervals are GLOBAL in the index (shard offset + local position) and
  HALF-OPEN: ``[token_start, token_end)``;
- The evaluation set uses CHARACTER intervals, independent of the tokenizer;
  conversion happens in :mod:`cr.eval.metrics`;
- ``pages`` and ``bboxes`` on results derive from layout blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import torch

BlockType = Literal["text", "heading", "table_row", "table", "figure", "caption", "list_item"]

BlockSource = Literal["stage1", "bm25", "fused", "stage15", "stage2"]
Split = Literal["train", "dev", "test"]
# Keep Italian literals alongside English ones for compatibility with on-disk datasets.
QuestionType = Literal[
    "pointwise", "multihop", "table", "figure", "puntuale", "tabella", "figura"
]

NO_BLOCK = 0xFFFFFFFF  # no block (docs/02 §flags.bin)


@dataclass(frozen=True)
class Block:
    """Layout block: paragraph, table row, caption, or figure."""

    block_id: int  # global in the index
    doc_id: str
    page: int  # 0-based
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points
    type: BlockType
    char_start: int  # in the document's extracted text
    char_end: int
    token_start: int = -1  # global, filled after tokenization
    token_end: int = -1

    def __post_init__(self) -> None:
        if self.char_end < self.char_start:
            raise ValueError(f"inverted character span: {self.char_start}..{self.char_end}")
        x0, y0, x1, y1 = self.bbox
        if x1 < x0 or y1 < y0:
            raise ValueError(f"degenerate bbox: {self.bbox}")


@dataclass(frozen=True)
class Window:
    """Candidate token window (~96 tokens around a Stage-1 peak)."""

    doc_id: str
    token_start: int  # global, inclusive
    token_end: int  # global, exclusive
    score: float
    source: BlockSource
    hop: int = 1

    def __post_init__(self) -> None:
        if self.token_end < self.token_start:
            raise ValueError(f"inverted token interval: {self.token_start}..{self.token_end}")

    @property
    def n_tokens(self) -> int:
        return self.token_end - self.token_start


@dataclass(frozen=True)
class Result:
    """Retrieved unit returned to the downstream generator; consumes token budget."""

    doc_id: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    pages: tuple[int, ...]
    bboxes: tuple[tuple[float, float, float, float], ...]
    text: str
    score: float
    rank: int


@dataclass
class QueryEncoding:
    """Query vectors produced from the question (or question + span across hops)."""

    q: torch.Tensor  # [n_vec, H_I, d_I] fp16
    w: torch.Tensor  # [n_vec, H_I] fp16
    n_question_tokens: int  # first n vectors belong to the question (cached in multi-hop)


# --- Types required by docs/01 signatures, not listed separately there ----------------


@dataclass(frozen=True)
class GoldSpan:
    """Reference span in the evaluation set: CHARACTER coordinates."""

    doc_id: str
    char_start: int | None = None
    char_end: int | None = None
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    hop: int = 1


@dataclass(frozen=True)
class EvalQuestion:
    """One row of ``data/eval/real.jsonl`` or ``data/eval/dev_synth.jsonl`` (docs/02)."""

    qid: str
    type: QuestionType
    question: str
    gold: tuple[GoldSpan, ...]
    split: Split
    lang: str = "it"
    source: str = "manual"
    annotator: str = ""
    created_at: str = ""
    notes: str = ""


@dataclass(frozen=True)
class QRExample:
    """Example for QRHead discovery (T0, M1-S4-T3)."""

    doc_id: str
    question: str
    context_ids: torch.Tensor  # [T] context tokens
    query_ids: torch.Tensor  # [n_q] query tokens
    answer_spans: tuple[tuple[int, int], ...]  # half-open positions in context


@dataclass(frozen=True)
class TrainExample:
    """Training example for the indexer (M3)."""

    example_id: str
    doc_id: str
    question: str
    input_ids: torch.Tensor  # [T] context + question
    query_start: int  # index of first question token
    answer_spans: tuple[tuple[int, int], ...]
    context_len_class: Literal["short", "medium", "long"] = "short"


@dataclass(frozen=True)
class TeacherLabel:
    """Teacher label: top-512 + residual mass (docs/02 §Teacher Labels)."""

    example_id: str
    doc_id: str
    question: str
    context_tokens: int
    doc_token_start: int
    heads: tuple[tuple[int, int], ...]  # (layer, head)
    topk_idx: tuple[int, ...]
    topk_p: tuple[float, ...]
    residual_mass: float
    calibrated_mass: float
    mixed: bool
    kept: bool
    answer_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class DocMeta:
    """Row in ``docs.parquet`` (docs/02)."""

    doc_id: str
    path: str
    title: str
    lang: str
    n_pages: int
    token_start: int
    token_end: int
    shard: int
    split: Split
    ingested_at: str
    deleted: bool = False


@dataclass(frozen=True)
class ShardInfo:
    """Contents of ``shard.json``: global offset, token count, file hashes."""

    name: str
    offset: int
    n_tokens: int
    file_sha256: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Manifest:
    """Index ``manifest.json`` (docs/02)."""

    index_version: str
    created_at: str
    backbone: dict
    indexer: dict
    quant: dict
    exclude: tuple[str, ...]
    sequence: dict
    vision: dict
    stats: dict
    shards: tuple[str, ...]


@dataclass(frozen=True)
class PrefixCache:
    """KV cache of full-attention layers + DeltaNet recurrent state for reuse (M1)."""

    doc_id: str
    n_tokens: int
    payload: torch.Tensor = field(repr=False, default=None)  # type: ignore[assignment]


@dataclass(frozen=True)
class BootstrapResult:
    """Result of paired bootstrap comparison (docs/04 §Comparing Two Systems)."""

    mean: float
    lo: float
    hi: float
    n: int = 10_000
    seed: int = 0

    @property
    def width(self) -> float:
        return self.hi - self.lo


Verdict = Literal["beats", "loses", "tie", "inconclusive"]
