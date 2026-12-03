"""Centralized project directory paths.

docs/01 §Structure: ``data/`` (downloaded models, extracted corpus, index),
``runs/`` (experiment records), ``resources/`` (indexer weights and tokenizer).
Each directory can be relocated via an environment variable so a GPU machine
with another disk never needs code edits.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

__all__ = [
    "ROOT",
    "data_dir",
    "models_dir",
    "extracted_dir",
    "index_dir",
    "runs_dir",
    "resources_dir",
    "truncated_dir",
]


def _resolve(base: Path, name: str, env_var: str, legacy_name: str | None = None) -> Path:
    root = Path(os.environ.get(env_var, base))
    if not name:
        out = root
    else:
        cand = root / name
        if not cand.exists() and legacy_name and (root / legacy_name).exists():
            cand = root / legacy_name
        out = cand
    out.mkdir(parents=True, exist_ok=True)
    return out


def data_dir() -> Path:
    """``data/``: downloaded models, extracted corpus, index (env ``CR_DATA``)."""
    return _resolve(ROOT / "data", "", "CR_DATA")


def models_dir() -> Path:
    """``data/models`` (or legacy ``data/modelli``): local model copy for GPU jobs (V12)."""
    return _resolve(ROOT / "data", "models", "CR_DATA", legacy_name="modelli")


def extracted_dir() -> Path:
    """``data/extracted``: per-document blocks and words (M0-S1-T3)."""
    return _resolve(ROOT / "data", "extracted", "CR_DATA")


def index_dir() -> Path:
    """``data/index`` (or legacy ``data/indice``): nested index, BM25, postings, scores."""
    return _resolve(ROOT / "data", "index", "CR_DATA", legacy_name="indice")


def resources_dir() -> Path:
    """``resources/``: indexer weights and tokenizer (env ``CR_RESOURCES``)."""
    return _resolve(ROOT / "resources", "", "CR_RESOURCES")


def truncated_dir() -> Path:
    """``resources/truncated`` (or legacy ``resources/troncati``): truncated backbone copies (V12)."""
    return _resolve(ROOT / "resources", "truncated", "CR_RESOURCES", legacy_name="troncati")


def runs_dir() -> Path:
    """``runs/``: record for each experiment (env ``CR_RUNS``)."""
    return _resolve(ROOT / "runs", "", "CR_RUNS")
