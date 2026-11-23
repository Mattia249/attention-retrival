"""ar: retrieval chunk-free sull'attenzione di un modello piccolo.

Struttura e contratti: ``docs/01-architettura-e-repository.md``.
Numeri di default e soglie dei gate: ``docs/05-numeri-di-riferimento.md``.
"""

from __future__ import annotations

from ar import config
from ar.types import (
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
