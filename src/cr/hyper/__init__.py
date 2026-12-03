"""Hyper-precision multi-view closed-loop information-theoretic retrieval system.

Implements a complete next-generation retrieval stack alongside the legacy
``cr.engine.DocumentRetrievalEngine`` baseline (leaving the baseline untouched
for fair head-to-head benchmarking on ``data/eval/golden_v1``).
"""

from cr.hyper.compiler import (
    CompilerConfig,
    HyperCorpusCompiler,
    RawDocInput,
    load_corpus_manifest_docs,
)
from cr.hyper.decision_model import (
    CandidateSignalRow,
    HyperDecisionModel,
    OnnxCpuRerankerVerifier,
)
from cr.hyper.engine import EngineConfig, HyperRetrievalEngine
from cr.hyper.fast_bm25 import FastBM25TableIndex, FastBM25UnitIndex
from cr.hyper.reranker_verifier import (
    EvidenceVerifier,
    LexicalHeuristicVerifier,
    QRHeadSaliencePruner,
    Qwen3Reranker4BVerifier,
    SufficiencyGate,
    dartboard_select,
)
from cr.hyper.types import (
    CanonicalUnit,
    EvidenceItem,
    HyperQueryResult,
    QueryFacet,
    QueryProfile,
    SufficiencyVerdict,
    UnitKind,
)
from cr.hyper.visual_index import (
    HeronLayoutDetector,
    NullVisualBackend,
    Qwen35LocalVLM,
    VisualBackend,
)

__all__ = [
    "CandidateSignalRow",
    "CanonicalUnit",
    "CompilerConfig",
    "EngineConfig",
    "EvidenceItem",
    "EvidenceVerifier",
    "FastBM25TableIndex",
    "FastBM25UnitIndex",
    "HeronLayoutDetector",
    "HyperCorpusCompiler",
    "HyperDecisionModel",
    "HyperQueryResult",
    "HyperRetrievalEngine",
    "LexicalHeuristicVerifier",
    "NullVisualBackend",
    "OnnxCpuRerankerVerifier",
    "QRHeadSaliencePruner",
    "QueryFacet",
    "QueryProfile",
    "Qwen35LocalVLM",
    "Qwen3Reranker4BVerifier",
    "RawDocInput",
    "SufficiencyGate",
    "SufficiencyVerdict",
    "UnitKind",
    "VisualBackend",
    "dartboard_select",
    "load_corpus_manifest_docs",
]
