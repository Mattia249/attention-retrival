"""Percorsi delle cartelle del progetto, tutti in un punto.

docs/01 §Struttura: ``data/`` (modelli scaricati, corpus estratto, indice),
``runs/`` (record degli esperimenti), ``resources/`` (pesi e tokenizer
dell'indicizzatore). Ogni cartella si sposta con una variabile d'ambiente, cosi`
una macchina con la GPU su un altro disco non tocca il codice.
"""

from __future__ import annotations

import os
from pathlib import Path

RADICE = Path(__file__).resolve().parents[2]

__all__ = [
    "RADICE",
    "cartella_dati",
    "cartella_estrazioni",
    "cartella_indice",
    "cartella_modelli",
    "cartella_runs",
    "cartella_risorse",
    "cartella_troncati",
]


def _risolvi(base: Path, nome: str, variabile: str) -> Path:
    radice = Path(os.environ.get(variabile, base))
    out = radice / nome if nome else radice
    out.mkdir(parents=True, exist_ok=True)
    return out


def cartella_dati() -> Path:
    """``data/``: modelli scaricati, corpus estratto, indice (env ``AR_DATI``)."""
    return _risolvi(RADICE / "data", "", "AR_DATI")


def cartella_modelli() -> Path:
    """``data/modelli``: copia locale del modello, usata dai job sulla GPU (V12)."""
    return _risolvi(RADICE / "data", "modelli", "AR_DATI")


def cartella_estrazioni() -> Path:
    """``data/extracted``: blocchi e parole per documento (M0-S1-T3)."""
    return _risolvi(RADICE / "data", "extracted", "AR_DATI")


def cartella_indice() -> Path:
    """``data/indice``: indice annidato, BM25, postings, punteggi precalcolati."""
    return _risolvi(RADICE / "data", "indice", "AR_DATI")


def cartella_risorse() -> Path:
    """``resources/``: pesi e tokenizer dell'indicizzatore (env ``AR_RISORSE``)."""
    return _risolvi(RADICE / "resources", "", "AR_RISORSE")


def cartella_troncati() -> Path:
    """``resources/troncati``: copie del backbone con i layer tagliati (V12)."""
    return _risolvi(RADICE / "resources", "troncati", "AR_RISORSE")


def cartella_runs() -> Path:
    """``runs/``: record di ogni esperimento (env ``AR_RUNS``)."""
    return _risolvi(RADICE / "runs", "", "AR_RUNS")
