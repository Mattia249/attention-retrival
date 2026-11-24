"""Lo scheletro deve rispecchiare docs/01-architettura-e-repository.md.

Ogni modulo elencato li` deve esistere ed essere importabile: e` il contratto su cui
le fasi successive costruiscono. Se un modulo cambia nome, si aggiorna docs/01 nello
stesso commit (regola 3 della "Definizione di fatto").
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Elenco ripreso da docs/01 §Struttura del repository.
MODULI = [
    "ar",
    "ar.types",
    "ar.config",
    "ar.model.backbone",
    "ar.model.attention",
    "ar.ingest.extract",
    "ar.ingest.pages",
    "ar.ingest.sequence",
    "ar.ingest.windows",
    "ar.ingest.run",
    "ar.indexer.head",
    "ar.indexer.provisional",
    "ar.index.quant",
    "ar.index.store",
    "ar.index.exclude",
    "ar.search.query",
    "ar.search.stage1",
    "ar.search.kernels",
    "ar.search.candidates",
    "ar.search.lexical",
    "ar.search.fusion",
    "ar.search.stage15",
    "ar.search.stage2",
    "ar.search.spans",
    "ar.search.multihop",
    "ar.search.retriever",
    "ar.teacher.qrhead",
    "ar.teacher.icr",
    "ar.teacher.labels",
    "ar.train.data",
    "ar.train.losses",
    "ar.train.negatives",
    "ar.train.loop",
    "ar.data.synth",
    "ar.data.splits",
    "ar.data.corpora",
    "ar.data.public",
    "ar.eval.metrics",
    "ar.eval.bootstrap",
    "ar.eval.runner",
    "ar.eval.baselines.bm25",
    "ar.eval.baselines.chunk_rag",
    "ar.eval.baselines.late_chunking",
    "ar.eval.baselines.colbert",
    "ar.eval.baselines.qrretriever",
]

CARTELLE = ["configs", "src/ar", "scripts", "bench", "tests"]
CONFIG_YAML = ["backbone", "indexer", "index", "search", "train", "eval"]
DOC_GUIDA = [
    "docs/README.md",
    "docs/01-architettura-e-repository.md",
    "docs/02-formati-dati.md",
    "docs/03-roadmap-e-sprint.md",
    "docs/04-protocollo-di-valutazione.md",
    "docs/05-numeri-di-riferimento.md",
    "docs/fasi/M0-fondamenta.md",
    "docs/fasi/M6-multihop-e-stadio2.md",
]


@pytest.mark.parametrize("nome", MODULI)
def test_modulo_esiste_ed_e_importabile(nome):
    importlib.import_module(nome)


def test_ar_esporta_i_tipi_condivisi():
    import ar

    assert ar.__version__
    for nome in ("Block", "Window", "Result", "QueryEncoding", "GoldSpan", "config"):
        assert hasattr(ar, nome), nome


@pytest.mark.parametrize("cartella", CARTELLE)
def test_cartelle_del_repository(cartella):
    assert (ROOT / cartella).is_dir(), cartella


@pytest.mark.parametrize("nome", CONFIG_YAML)
def test_config_un_file_per_area(nome):
    assert (ROOT / "configs" / f"{nome}.yaml").is_file(), nome


@pytest.mark.parametrize("percorso", DOC_GUIDA)
def test_documentazione_di_riferimento_persiste(percorso):
    assert (ROOT / percorso).is_file(), (
        f"{percorso} manca: la guida di implementazione e` il contratto dei moduli"
    )


def test_le_directory_dei_run_non_sono_versionate():
    """data/, index/ e runs/ sono in .gitignore (docs/01 §Struttura)."""
    gitignore = (ROOT / ".gitignore").read_text("utf-8").split()
    # ancorate alla radice: ``data/`` senza barra iniziale nasconderebbe anche ``src/ar/data/``
    # (e ``index/`` anche ``src/ar/index/``), e quei pacchetti non finirebbero mai nel repository
    for voce in ("data/", "index/", "runs/"):
        assert "/" + voce in gitignore, voce
        assert voce not in gitignore, f"{voce} va ancorata: /{voce}"
