"""Canonical data contracts for the ``cr.hyper`` multi-view retrieval engine.

Design invariants:
  - Every :class:`CanonicalUnit` carries exact ``char_start`` / ``char_end`` in the
    **original** extracted ``text.txt`` coordinate system (or ``-1, -1`` only for pure
    image-only figures without a text span, which always carry ``page_start`` and ``bbox``).
  - All 4 offline views (Document Tree, Symbolic/Table SQLite, Visual Index, Associative Graph)
    share the exact same ``unit_id`` integers so cross-view fusion and graph walks stay lossless.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

UnitKind = Literal[
    "text",
    "heading",
    "table",
    "table_row",
    "figure",
    "caption",
    "footnote",
    "list_item",
]


@dataclass(frozen=True)
class CanonicalUnit:
    """One logical retrievable unit synchronized across all 4 offline views."""

    unit_id: int
    doc_id: str
    kind: UnitKind
    char_start: int  # original text.txt byte/char offset (-1 if pure visual)
    char_end: int
    page_start: int  # 0-based PDF page index
    page_end: int
    clean_text: str  # de-hyphenated, normalized text for indexing/scoring
    raw_text: str  # verbatim excerpt from original text.txt (or visual summary)
    section_path: str = ""
    title: str = ""
    bbox: tuple[float, float, float, float] | None = None
    n_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryFacet:
    """An atomic verifiable requirement extracted from the user query."""

    kind: Literal[
        "code",
        "acronym",
        "entity",
        "year",
        "period",
        "category",
        "number",
        "scope",
        "metric",
        "keyword",
    ]
    value: str
    canonical: str
    aliases: tuple[str, ...] = ()
    weight: float = 1.0
    required: bool = True


@dataclass
class QueryProfile:
    """Structured analysis of a query driving multi-view routing and sufficiency checks."""

    raw_query: str
    clean_query: str
    lang: str = "en"
    exact_codes: list[str] = field(default_factory=list)
    canonical_codes: list[str] = field(default_factory=list)
    acronyms: list[str] = field(default_factory=list)
    expanded_aliases: dict[str, list[str]] = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    periods: list[str] = field(default_factory=list)
    numbered_categories: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    scope_terms: list[str] = field(default_factory=list)
    facets: list[QueryFacet] = field(default_factory=list)
    needs_table: bool = False
    needs_visual: bool = False
    needs_multihop: bool = False
    needs_exception_check: bool = False
    sub_queries: list[str] = field(default_factory=list)


@dataclass
class EvidenceItem:
    """One ranked, pruned, verified evidence item returned by ``HyperRetrievalEngine``."""

    rank: int
    unit_id: int
    doc_id: str
    kind: UnitKind
    char_start: int
    char_end: int
    page_start: int
    page_end: int
    bbox: tuple[float, float, float, float] | None
    section_path: str
    text: str
    n_tokens: int
    score: float
    rerank_prob: float
    stage1_score: float
    dig_gain: float = 0.0
    hop: int = 1
    channels: list[str] = field(default_factory=list)
    bridge_from: list[int] = field(default_factory=list)
    attached_footnotes: list[str] = field(default_factory=list)
    visual_description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_eval_dict(self) -> dict[str, Any]:
        """Serialize to evaluation-friendly span record for ``golden_v1`` metrics."""
        return {
            "rank": self.rank,
            "unit_id": self.unit_id,
            "doc_id": self.doc_id,
            "kind": self.kind,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "n_tokens": self.n_tokens,
            "score": round(float(self.score), 6),
            "rerank_prob": round(float(self.rerank_prob), 6),
            "hop": self.hop,
            "channels": list(self.channels),
        }


@dataclass(frozen=True)
class SufficiencyVerdict:
    """Explicit ``Sufficient Context`` (ICLR 2025) grounding and abstention decision."""

    sufficient: bool
    abstain: bool
    confidence: float  # calibrated probability in [0, 1]
    p_sufficiency_model: float
    p_top1_relevance: float
    constraint_coverage: float
    missing_constraints: tuple[str, ...] = ()
    counter_evidence_checked: bool = False
    qr_concentration: float | None = None
    reason: str = ""


@dataclass
class HyperQueryResult:
    """Complete structured response from :class:`cr.hyper.engine.HyperRetrievalEngine`."""

    query: str
    profile: QueryProfile
    evidence: list[EvidenceItem]
    sufficiency: SufficiencyVerdict
    total_tokens: int
    hops_executed: int
    latency_ms: dict[str, float] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_eval_spans(self) -> list[dict[str, Any]]:
        return [ev.to_eval_dict() for ev in self.evidence]
