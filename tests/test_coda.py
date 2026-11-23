"""Test della coda GPU e delle fixture (senza GPU e senza rete).

Scopo: i job della coda devono essere definiti, il gate di memoria deve essere
realistico, e i pezzi che girano su CPU (fixture, MaxSim, conteggi) devono restare
giusti quando si lancia ``python scripts/run_coda.py`` nella finestra libera.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bench"))

from throughput_encode import stima_gib  # noqa: E402

import prepara_coda  # noqa: E402
import run_coda  # noqa: E402
import verifiche_embeddings  # noqa: E402

ESTRAZIONI = ROOT / "data" / "extracted"
con_corpus = pytest.mark.skipif(not ESTRAZIONI.is_dir(), reason="corpus non estratto")


def test_la_coda_ha_tutti_i_job_documentati():
    definizioni = run_coda.job("")
    assert set(definizioni) == {
        "throughput",
        "kernel",
        "embeddings",
        "norme",
        "visivo",
        "bm25",
    }
    for nome, d in definizioni.items():
        assert d["cmd"][0] == sys.executable, nome
        assert Path(d["cmd"][1]).is_file(), f"{nome}: script mancante {d['cmd'][1]}"
        assert d["chiude"], nome
        assert d["gpu"] >= 0.0, nome


def test_throughput_e_embeddings_si_trovano():
    """I job puntano agli script che esistono davvero nel repository."""
    for d in run_coda.job("").values():
        assert "bench" in d["cmd"][1] or "scripts" in d["cmd"][1], d["cmd"]


def test_stima_di_memoria_eager_esplode_sdpa_e_lineare():
    """V5: eager e` quadratico; sdpa (senza enable_gqa) e` lineare ma a 262K non sta in 24 GiB."""
    eager = stima_gib(262144, 16, 1024, 8, 256, "eager")
    assert eager > 500, eager
    # sdpa: coefficiente empirico, sonda 2026-11-23 (L=16: 8K 2,0 / 32K 4,7 / 128K 15,6 GiB)
    assert stima_gib(8192, 16, 1024, 8, 256, "sdpa") == pytest.approx(2.0, abs=0.3)
    assert stima_gib(131072, 16, 1024, 8, 256, "sdpa") == pytest.approx(15.6, abs=1.0)
    s128, s262 = (stima_gib(n, 16, 1024, 8, 256, "sdpa") for n in (131072, 262144))
    assert s128 < 24 < s262
    assert stima_gib(8192, 8, 1024, 8, 256, "sdpa") < stima_gib(262144, 16, 1024, 8, 256, "sdpa")


def test_maxsim_e_piu_alto_per_il_testo_uguale():
    q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    stesso = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    lontano = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert verifiche_embeddings._maxsim(q, stesso) == pytest.approx(2.0)
    assert verifiche_embeddings._maxsim(q, lontano) == pytest.approx(0.0)
    assert verifiche_embeddings._maxsim(q, stesso) > verifiche_embeddings._maxsim(q, lontano)


def test_marcazione_del_report_delle_verifiche_e_unica():
    assert set(verifiche_embeddings.MARCATORE) == {"V10", "V11", "V12"}
    assert len(set(verifiche_embeddings.MARCATORE.values())) == 3


@con_corpus
def test_le_fixture_si_costruiscono_dal_corpus(tmp_path):
    """`prepara_coda` deve produrre 100 chunk, un documento da ~6K token, query note."""
    from unittest import mock

    import ar

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    with mock.patch.object(prepara_coda, "FIXTURE", tmp_path):
        conteggi = prepara_coda.fixture(ESTRAZIONI, cfg.backbone.model)
    assert conteggi["chunk100"] == 100
    assert 4000 <= conteggi["doc6k_token"] <= 9000, conteggi
    assert conteggi["query"] >= 5
    for nome in ("chunk100.jsonl", "doc6k.json", "query.jsonl"):
        assert (tmp_path / nome).is_file(), nome
    doc6k = json.loads((tmp_path / "doc6k.json").read_text("utf-8"))
    blocchi = doc6k["blocchi"]
    assert blocchi[0]["token_start"] == 0
    assert blocchi[-1]["token_end"] <= doc6k["token"] * 1.3
    for a, b in zip(blocchi, blocchi[1:], strict=False):
        assert a["token_end"] == b["token_start"], "gli intervalli di token sono contigui"


@con_corpus
def test_blocca_legge_i_blocchi_dei_parquet():
    blocchi = prepara_coda.blocca(ESTRAZIONI)
    assert blocchi
    for b in blocchi[:10]:
        assert len(b["text"]) >= prepara_coda.LUNGHEZZA_MIN_BLOCCO
        assert b["doc_id"] and isinstance(b["page"], int)


def test_licenze_non_scoppia_senza_record(tmp_path):
    """Senza record di prepara_coda la lettura delle licenze ritorna un dict vuoto."""
    from unittest import mock

    with mock.patch.object(verifiche_embeddings, "ROOT", tmp_path):
        assert verifiche_embeddings.licenze() == {}
