"""cr: chunk-free retrieval on a compact backbone and distilled ColBERT representations.

Structure and contracts: ``docs/01-architecture-and-repository.md``.
Default numbers and gate thresholds: ``docs/05-reference-numbers.md``.
"""

from __future__ import annotations

from cr import config
from cr.types import (
    Block,
    BlockType,
    BootstrapResult,
    DocMeta,
    EvalQuestion,
    GoldSpan,
    Manifest,
    PrefixCache,
    QueryEncoding,
    Result,
    ShardInfo,
    TeacherLabel,
    TrainExample,
    Window,
)

__all__ = [
    "config",
    "Block",
    "BlockType",
    "BootstrapResult",
    "DocMeta",
    "EvalQuestion",
    "GoldSpan",
    "Manifest",
    "PrefixCache",
    "QueryEncoding",
    "Result",
    "ShardInfo",
    "TeacherLabel",
    "TrainExample",
    "Window",
]

__version__ = "0.1.0"
