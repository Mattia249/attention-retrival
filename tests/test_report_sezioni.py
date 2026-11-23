"""``new_run.sostituisci_sezione``: i report di ``runs/<data>-verifiche`` non si sporcano.

Regressione: il vecchio codice contava due volte la lunghezza del marcatore e chiudeva
la sezione sul primo ``## `` (anche quello di un ``### `` interno), lasciando titoli
troncati e sezioni duplicate a ogni riesecuzione.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import new_run  # noqa: E402

A = "<!-- verifiche-a -->"
B = "<!-- verifiche-b -->"


def _sezione(marcatore: str, corpo: str) -> list[str]:
    return [marcatore, "", f"## Sezione {corpo}", "", f"### Sotto {corpo}", f"- esito {corpo}", ""]


def test_accoda_se_manca():
    testo = new_run.sostituisci_sezione("# T\n", A, _sezione(A, "1"))
    assert testo.count(A) == 1 and "### Sotto 1" in testo


def test_idempotente_e_non_lascia_orfani():
    testo = new_run.sostituisci_sezione("# T\n", A, _sezione(A, "1"))
    testo = new_run.sostituisci_sezione(testo, B, _sezione(B, "x"))
    una = new_run.sostituisci_sezione(testo, A, _sezione(A, "2"))
    due = new_run.sostituisci_sezione(una, A, _sezione(A, "2"))
    assert una == due
    assert "esito 1" not in una and una.count("esito 2") == 1
    assert "esito x" in una and una.count(B) == 1  # la sezione vicina non si tocca


def test_pulisce_duplicati_e_orfani_dei_vecchi_report():
    sporco = "\n".join(
        [
            "# T",
            "",
            A,
            "## Sezione vecchia",
            "- a",
            "",
            "### Sotto",
            "- b",
            "",
            " vecchio)",
            "- orfano",
            "",
            A,
            "## Duplicato",
            "- c",
            "",
            B,
            "## Altra",
            "- keep",
            "",
        ]
    )
    pulito = new_run.sostituisci_sezione(sporco, A, _sezione(A, "nuovo"))
    assert pulito.count(A) == 1
    for residuo in ("vecchio", "orfano", "Duplicato", "- a", "- c"):
        assert residuo not in pulito
    assert "- keep" in pulito and pulito.count(B) == 1
