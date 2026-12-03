"""Repository skeleton must match docs/01-architecture-and-repository.md.

Every module listed there must exist and be importable: it is the contract
subsequent phases build upon. If a module is renamed, update docs/01 in the
same commit (rule 3 of the Definition of Done).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Modules from src/cr (docs/01 §Repository Structure).
MODULES = [
    "cr",
    "cr.config",
    "cr.engine",
    "cr.gpu_guard",
    "cr.logical_units",
    "cr.paths",
    "cr.server",
    "cr.types",
    "cr.data",
    "cr.data.corpora",
    "cr.data.dedup",
    "cr.data.luna_filters",
    "cr.data.p5s_prompt",
    "cr.data.public",
    "cr.data.repair",
    "cr.data.repair_assemble",
    "cr.data.repair_phases",
    "cr.data.repair_run",
    "cr.data.splits",
    "cr.data.synth",
    "cr.data.synth_v2",
    "cr.eval",
    "cr.eval.baselines",
    "cr.eval.baselines.bm25",
    "cr.eval.baselines.chunk_rag",
    "cr.eval.baselines.colbert",
    "cr.eval.baselines.late_chunking",
    "cr.eval.baselines.qrretriever",
    "cr.eval.bootstrap",
    "cr.eval.difficulty",
    "cr.eval.metrics",
    "cr.eval.oracle",
    "cr.eval.runner",
    "cr.index",
    "cr.index.exclude",
    "cr.index.quant",
    "cr.index.store",
    "cr.indexer",
    "cr.indexer.head",
    "cr.indexer.provisional",
    "cr.ingest",
    "cr.ingest.extract",
    "cr.ingest.pages",
    "cr.ingest.run",
    "cr.ingest.sequence",
    "cr.ingest.windows",
    "cr.model",
    "cr.model.attention",
    "cr.model.backbone",
    "cr.model.deltanet_state",
    "cr.model.prefill",
    "cr.search",
    "cr.search.candidates",
    "cr.search.colbert_long",
    "cr.search.doc_router",
    "cr.search.fusion",
    "cr.search.kernels",
    "cr.search.lexical",
    "cr.search.multihop",
    "cr.search.peaks",
    "cr.search.query",
    "cr.search.reorder",
    "cr.search.reranker_cpu",
    "cr.search.retriever",
    "cr.search.semantic",
    "cr.search.spans",
    "cr.search.stage1",
    "cr.search.stage15",
    "cr.search.stage2",
    "cr.search.submodular_decoder",
    "cr.teacher",
    "cr.teacher.icr",
    "cr.teacher.labels",
    "cr.teacher.qrhead",
    "cr.train",
    "cr.train.colbert_distill",
    "cr.train.data",
    "cr.train.fast_eval",
    "cr.train.hidden",
    "cr.train.loop",
    "cr.train.losses",
    "cr.train.negatives",
    "cr.train.reranker_distill",
]

DIRS = ["configs", "src/cr", "scripts", "bench", "tests"]
CONFIG_YAML = ["backbone", "indexer", "index", "search", "train", "eval"]
GUIDE_DOCS = [
    "docs/README.md",
    "docs/01-architecture-and-repository.md",
    "docs/02-data-formats.md",
    "docs/03-roadmap-and-sprints.md",
    "docs/04-evaluation-protocol.md",
    "docs/05-reference-numbers.md",
    "docs/phases/M0-foundations.md",
    "docs/phases/M6-multihop-and-stage2.md",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_exists_and_is_importable(name):
    importlib.import_module(name)


def test_cr_exports_shared_types():
    import cr

    assert cr.__version__
    for name in ("Block", "Window", "Result", "QueryEncoding", "GoldSpan", "config"):
        assert hasattr(cr, name), name


@pytest.mark.parametrize("directory", DIRS)
def test_repository_directories(directory):
    assert (ROOT / directory).is_dir(), directory


@pytest.mark.parametrize("name", CONFIG_YAML)
def test_config_one_file_per_area(name):
    assert (ROOT / "configs" / f"{name}.yaml").is_file(), name


@pytest.mark.parametrize("path", GUIDE_DOCS)
def test_reference_documentation_exists(path):
    assert (ROOT / path).is_file(), (
        f"{path} is missing: the implementation guide is the module contract"
    )


def test_run_directories_are_not_tracked():
    """data/, index/, and runs/ are in .gitignore (docs/01 §Structure)."""
    gitignore = (ROOT / ".gitignore").read_text("utf-8").split()
    # Root-anchored: ``data/`` without leading slash would also hide ``src/cr/data/``
    # (and ``index/`` would hide ``src/cr/index/``), keeping those packages out of git.
    for entry in ("data/", "index/", "runs/"):
        assert "/" + entry in gitignore, entry
        assert entry not in gitignore, f"{entry} must be root-anchored: /{entry}"
