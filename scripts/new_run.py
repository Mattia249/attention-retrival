#!/usr/bin/env python
"""Crea il record di un esperimento: ``runs/<YYYY-MM-DD>-<nome>/``.

Formato: docs/02-formati-dati.md §Registro degli esperimenti. Convenzione di
docs/README.md: "un risultato senza record non conta per un gate".

Uso::

    python scripts/new_run.py baseline-bm25 --seed 0
    python scripts/new_run.py g1 --index-version 2026-12-02-a --indexer-sha256 ab12...

``per_question.jsonl`` e ``summary.json`` li scrive ``ar.eval.runner``; qui nascono
``config.yaml`` (config risolta) e ``meta.json`` (commit, indice, seed, GPU).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import ar  # noqa: E402

META_KEYS = (
    "name",
    "created_at",
    "commit",
    "dirty",
    "index_version",
    "indexer_sha256",
    "seed",
    "gpu",
    "python",
    "torch",
    "duration_s",
)


PREFISSO_MARCATORE = "<!-- verifiche-"


def sostituisci_sezione(testo: str, marcatore: str, righe: list[str]) -> str:
    """Sostituisce la sezione di ``marcatore`` in ``testo`` (o la accoda se manca).

    La sezione va dal marcatore al **marcatore successivo** (``<!-- verifiche-``) o a
    fine file: i titoli ``##``/``###`` interni non la chiudono. Se il marcatore compare
    piu` volte (report sporchi di versioni precedenti) resta una sola sezione, la nuova.
    """
    nuova = "\n".join(righe).rstrip() + "\n"
    if marcatore not in testo:
        return testo.rstrip() + "\n\n" + nuova
    pezzi: list[str] = []
    pos = 0
    messa = False
    while True:
        inizio = testo.find(marcatore, pos)
        if inizio < 0:
            pezzi.append(testo[pos:])
            break
        pezzi.append(testo[pos:inizio])
        prossimo = testo.find(PREFISSO_MARCATORE, inizio + len(marcatore))
        if not messa:
            pezzi.append(nuova + ("\n" if prossimo >= 0 else ""))
            messa = True
        pos = prossimo if prossimo >= 0 else len(testo)
    return "".join(pezzi)


def git_commit(root: Path | None = None) -> str:
    """Hash del commit corrente, o ``"no-git"`` fuori da un repository."""
    root = root or Path.cwd()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "no-git"


def git_dirty(root: Path | None = None) -> bool:
    root = root or Path.cwd()
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


def gpu_description() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or "nessuna GPU"
    except Exception:
        return "nvidia-smi non disponibile"


def torch_version() -> str:
    try:
        import torch

        cuda = torch.version.cuda or "cpu"
        return f"{torch.__version__}+{cuda}"
    except Exception:
        return "torch non installato"


def create_run(
    name: str,
    *,
    config_dir: str | Path = "configs",
    runs_dir: str | Path = "runs",
    seed: int = 0,
    index_version: str | None = None,
    indexer_sha256: str | None = None,
    extra: dict | None = None,
) -> Path:
    """Crea la cartella del run con ``config.yaml`` e ``meta.json``; ritorna il percorso."""
    cfg = ar.config.load(config_dir, verbose=False)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    run_dir = Path(runs_dir) / f"{stamp}-{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.dump(run_dir / "config.yaml")

    meta = {
        "name": name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "dirty": git_dirty(),
        "index_version": index_version,
        "indexer_sha256": indexer_sha256,
        "seed": seed,
        "gpu": gpu_description(),
        "python": platform.python_version(),
        "torch": torch_version(),
        "duration_s": None,
    }
    if extra:
        meta.update(extra)
    (run_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return run_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("nome", help="nome breve del run")
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--index-version", default=None)
    p.add_argument("--indexer-sha256", default=None)
    a = p.parse_args(argv)
    run_dir = create_run(
        a.nome,
        config_dir=a.config_dir,
        runs_dir=a.runs_dir,
        seed=a.seed,
        index_version=a.index_version,
        indexer_sha256=a.indexer_sha256,
    )
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
