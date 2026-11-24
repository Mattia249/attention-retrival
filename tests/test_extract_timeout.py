"""Il tempo concesso a un documento cresce con le pagine: un tetto fisso uccideva i più lunghi."""

from __future__ import annotations

import importlib.util
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]


def _estrazione():
    spec = importlib.util.spec_from_file_location(
        "extract_corpus_t", RADICE / "scripts" / "extract_corpus.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_timeout_scala_con_le_pagine():
    t = _estrazione().timeout_documento
    assert t({"pagine": 20}) == 3600 and t({}) == 3600 and t({"pagine": None}) == 3600
    # misurato ~3,7 s/pagina per processo: 1885 pagine = ~1,9 h, devono stare nel tempo concesso
    assert t({"pagine": 1885}) > 1885 * 3.7 * 2


# ---- crash nativo di MuPDF in find_tables: si rifà il documento senza le tabelle di quella pagina


class _Esito:
    def __init__(self, returncode: int, stdout: str = ""):
        self.returncode, self.stdout = returncode, stdout


def _prova(monkeypatch, esiti, pagina_scritta=None, iniziali=()):
    """``in_sottoprocesso`` con ``subprocess.run`` finto: (risultato, ambienti dei tentativi)."""
    m = _estrazione()
    ambienti = []

    def finto(cmd, **kw):
        env = kw["env"]
        ambienti.append(env["AR_PAGINE_SENZA_TABELLE"])
        if pagina_scritta is not None and esiti[len(ambienti) - 1].returncode != 0:
            Path(env["AR_SENTINELLA"]).write_text(str(pagina_scritta[len(ambienti) - 1]))
        return esiti[len(ambienti) - 1]

    monkeypatch.setattr(m.subprocess, "run", finto)
    risultato = m.in_sottoprocesso(
        {"doc_id": "d1", "pagine": 10}, "man.jsonl", "out", True, iniziali
    )
    return risultato, ambienti


def test_crash_nativo_si_ritenta_senza_le_tabelle_della_pagina(monkeypatch):
    ok = '@@{"riga": {"doc_id": "d1", "esito": "ok"}, "testo": "x"}'
    (riga, _), ambienti = _prova(
        monkeypatch,
        [_Esito(3221225477), _Esito(3221225477), _Esito(0, ok)],
        pagina_scritta=[79, 120],
    )
    assert riga["esito"] == "ok"
    assert ambienti == ["", "79", "79,120"]  # ogni ritentativo salta anche le pagine precedenti


def test_crash_sulla_stessa_pagina_non_si_ripete_all_infinito(monkeypatch):
    (riga, _), ambienti = _prova(monkeypatch, [_Esito(3221225477)] * 6, pagina_scritta=[79] * 6)
    assert riga["esito"].startswith("CRASH") and "79" in riga["esito"]
    assert ambienti == ["", "79"]  # la seconda volta la pagina era già saltata: inutile insistere


def test_uscita_non_nativa_o_senza_sentinella_non_si_ritenta(monkeypatch):
    (riga, _), ambienti = _prova(monkeypatch, [_Esito(1)], pagina_scritta=[5])
    assert riga["esito"] == "CRASH (uscita 1)" and ambienti == [""]
    (riga, _), ambienti = _prova(monkeypatch, [_Esito(3221225477)], pagina_scritta=None)
    assert riga["esito"].startswith("CRASH") and ambienti == [""]


def test_layout_salta_le_tabelle_delle_pagine_note_e_scrive_la_sentinella(tmp_path):
    from ar.ingest.extract import PyMuPdfLayout

    class Pagina:
        def __init__(self, n):
            self.number = n

    sentinella = tmp_path / "s.txt"
    layout = PyMuPdfLayout(pagine_senza_tabelle=[3], sentinella=sentinella)
    chiamate = []
    layout._tabelle = lambda p: chiamate.append(p.number) or ["T"]  # noqa: SLF001
    assert layout._tabelle_protette(Pagina(2)) == ["T"]  # noqa: SLF001
    assert sentinella.read_text() == "2"
    assert layout._tabelle_protette(Pagina(3)) == []  # noqa: SLF001
    assert chiamate == [2] and sentinella.read_text() == "2"  # la 3 non è nemmeno tentata


def test_pagine_iniziali_dalla_sonda_evitano_i_ritentativi(monkeypatch):
    ok = '@@{"riga": {"doc_id": "d1", "esito": "ok"}, "testo": "x"}'
    (riga, _), ambienti = _prova(monkeypatch, [_Esito(0, ok)], iniziali=[224, 119])
    assert riga["esito"] == "ok" and ambienti == ["119,224"]  # un solo giro, pagine ordinate
    # e un crash su un'altra pagina si somma alle iniziali invece di sostituirle
    (riga, _), ambienti = _prova(
        monkeypatch, [_Esito(3221225477), _Esito(0, ok)], pagina_scritta=[300], iniziali=[119]
    )
    assert ambienti == ["119", "119,300"]


def test_counts_csv_regge_titoli_con_virgole_e_righe_di_crash(tmp_path):
    import csv

    righe = [
        {"doc_id": "a", "titolo": "CRASH, senza numeri", "esito": "CRASH (uscita 1)"},
        {
            "doc_id": "b",
            "titolo": "Piano, 2025",
            "pagine": 3,
            "esito": "ok",
            "pagine_senza_tabelle": [4, 5],
        },
    ]
    _estrazione().scrivi_counts_csv(righe, tmp_path / "c.csv")
    with open(tmp_path / "c.csv", encoding="utf-8", newline="") as f:
        letto = list(csv.DictReader(f))
    assert [r["esito"] for r in letto] == ["CRASH (uscita 1)", "ok"]
    assert letto[1]["titolo"] == "Piano, 2025" and letto[1]["pagine"] == "3"
    assert letto[1]["pagine_senza_tabelle"] == "[4, 5]" and letto[0]["pagine"] == ""
