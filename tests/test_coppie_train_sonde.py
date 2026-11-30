"""Coppie di train per le sonde (scripts/coppie_train_sonde.py): finestre, sovrapposizioni, determinismo, rifiuti.

Funzioni pure su pool sintetici + una costruzione REALE su pochi documenti di train piccoli (BM25 sul solo
sottoinsieme, testa finta o a pesi casuali, nessun backbone). Se i dati non ci sono, i test su dati si saltano.
Solo CPU.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "scripts"))
_spec = importlib.util.spec_from_file_location("coppie_train_sonde", RADICE / "scripts" / "coppie_train_sonde.py")
C = importlib.util.module_from_spec(_spec)
sys.modules["coppie_train_sonde"] = C
_spec.loader.exec_module(C)

from ar.train import data as D  # noqa: E402
from ar.train import hidden as H  # noqa: E402

HIDDEN = C.HIDDEN_DIR
HA_DATI = (HIDDEN / "manifest.json").is_file() and C.VALIDE.is_file() and all(s.is_file() for s in C.SORGENTI)


# --------------------------------------------------------------------------- funzioni pure


def _pool_finto(n_doc: int = 40):
    pool = []
    for d in range(n_doc):
        for k in range(5):
            tipo = "puntuale" if (d + k) % 3 else "tabella"
            lingua = "it" if (d * 7 + k) % 2 else "en"
            pool.append({"qid": f"q{d}-{k}", "doc_id": f"d{d:03d}", "type": tipo, "lingua": lingua, "question": f"domanda {d} {k}"})
    return pool


def test_finestra_centrata_bordi_e_span_lungo():
    assert C.finestra_centrata(1000, 500, 504) == (454, 550)  # span corto: centrata
    a, b = C.finestra_centrata(1000, 400, 700)
    assert b - a == 96 and a <= 550 < b  # span di 300 token: finestra sulla parte centrale
    assert C.finestra_centrata(1000, 0, 3) == (0, 96)  # bordo sinistro: spinta dentro
    assert C.finestra_centrata(1000, 990, 999) == (904, 1000)  # bordo destro
    assert C.finestra_centrata(50, 10, 12) == (0, 50)  # documento piu' corto di 96


def test_campiona_una_per_documento_quote_e_ordine_indipendenti():
    pool = _pool_finto()
    s1, info = C.campiona(pool, 20261127, 30)
    s2, _ = C.campiona(list(reversed(pool)), 20261127, 30)
    assert [r["qid"] for r in s1] == [r["qid"] for r in s2]  # niente dipendenza dall'ordine di lettura
    assert len(s1) == 30 and len({r["doc_id"] for r in s1}) == 30
    assert sum(info["quote_obiettivo"].values()) == 30
    assert sum(info["ottenuto_per_strato"].values()) == 30
    s3, _ = C.campiona(pool, 20261128, 30)
    assert [r["qid"] for r in s1] != [r["qid"] for r in s3]  # il seme conta
    grande, _ = C.campiona(pool, 20261127, 1000)  # piu' domande dei documenti: una per documento
    assert len(grande) == 40


def test_rifiuto_documenti_non_di_training():
    split = {"t1": "train", "t2": "train", "dev1": "dev", "te1": "test"}
    assert C.verifica_documenti_train(["t2", "t1"], split, {"t1", "t2"}, set()) == ["t1", "t2"]
    for cattivo in ("dev1", "te1", "ignoto"):
        with pytest.raises(ValueError, match="non ammessi"):
            C.verifica_documenti_train(["t1", cattivo], split, {"t1", "t2", cattivo}, set())
    with pytest.raises(ValueError):  # train ma senza hidden
        C.verifica_documenti_train(["t1", "t2"], split, {"t1"}, set())
    ruoli = {"t1": "principale", "t2": "controllo_facile"}
    with pytest.raises(ValueError, match="controllo_facile"):  # distrattori CUAD: train ma mai per le sonde
        C.verifica_documenti_train(["t1", "t2"], split, {"t1", "t2"}, set(), ruoli)
    assert C.verifica_documenti_train(["t1"], split, {"t1", "t2"}, set(), ruoli) == ["t1"]
    with pytest.raises(ValueError):  # nella fetta
        C.verifica_documenti_train(["t1", "t2"], split, {"t1", "t2"}, {"t2"})


@pytest.mark.skipif(not (RADICE / "data/splits/documents.csv").is_file(), reason="manca documents.csv")
def test_rifiuto_di_un_documento_dev_reale():
    split = D.split_dei_documenti()
    dev = next(d for d, s in split.items() if s == "dev")
    with pytest.raises(ValueError, match="non ammessi"):
        C.verifica_documenti_train([dev], split, {dev}, set())
    fetta = C.documenti_fetta()
    assert fetta and not (fetta & {d for d, s in split.items() if s == "train"})  # la fetta e' tutta dev
    ruoli = C.ruoli_dei_documenti()
    facile = next(d for d, r in ruoli.items() if r == "controllo_facile")
    with pytest.raises(ValueError, match="controllo_facile"):
        C.verifica_documenti_train([facile], split, {facile}, set(), ruoli)


# --------------------------------------------------------------------------- costruzione reale su pochi documenti


@pytest.fixture(scope="module")
def mondo():
    if not HA_DATI:
        pytest.skip("dati di train non disponibili")
    import torch

    manifest = H.leggi_manifest(HIDDEN)["documenti"]
    split = D.split_dei_documenti()
    ammessi_tutti = [d for d in manifest if split.get(d) == "train" and d not in C.documenti_fetta()]
    piccoli = sorted(ammessi_tutti, key=lambda d: (manifest[d]["n_token"], d))[:14]
    ids = sorted(piccoli)
    corpus = C.carica_corpus(HIDDEN, ids)
    docs = C.documenti_da_corpus(corpus)
    pool, _ = C.leggi_pool(C.SORGENTI, C.VALIDE, set(ids), lambda d: docs[d].testo, lambda d: docs[d].off)
    if len({r["doc_id"] for r in pool}) < 3:
        pytest.skip("pochi documenti piccoli con domande valide")
    scelte, _ = C.campiona(pool, C.SEME, 8)
    bm = C.BM25Documento(corpus)
    indice = {d: i for i, d in enumerate(corpus.doc_ids)}

    def bm25_fn(q, doc):
        return [(x - doc.base, y - doc.base) for x, y, _ in bm.ranking(q["question"], q["lingua"], indice[q["doc_id"]])]

    # testa a pesi casuali (nessun checkpoint) + domanda casuale: prova tutta la catena di picchi su CPU
    from ar.indexer.head import IndexerHead

    torch.manual_seed(0)
    testa = C.TestaCPU.__new__(C.TestaCPU)
    testa.head = IndexerHead().eval()
    testa.hidden_dir = HIDDEN
    hq = torch.randn(24, 1024).to(torch.bfloat16)

    def head_fn(q, doc):
        return [(x, y) for x, y, _ in testa.picchi(doc, hq, 3, 400)]

    return {"ids": ids, "corpus": corpus, "docs": docs, "scelte": scelte, "bm25_fn": bm25_fn, "head_fn": head_fn}


def _costruisci(m, seme=C.SEME):
    return C.costruisci_righe(m["scelte"], m["docs"], m["ids"], seme, bm25_fn=m["bm25_fn"], head_fn=m["head_fn"])


def test_finestre_da_96_token_e_nessuna_sovrapposizione_con_l_oro(mondo):
    righe, st = _costruisci(mondo)
    corpus = mondo["corpus"]
    assert len(righe) == len(mondo["scelte"]) >= 3
    visti_tipi = set()
    for r in righe:
        doc = mondo["docs"][r["doc_id"]]
        cs, ce = r["span_oro"]
        i, j = D.span_in_token(doc.off, cs, ce)
        pos = r["positivo"]
        assert pos["doc"] == r["doc_id"] and pos["b"] - pos["a"] == 96
        centro = (pos["a"] + pos["b"]) / 2 - doc.base
        assert abs(centro - (i + j) / 2) <= 1 or pos["a"] == doc.base or pos["b"] == doc.base + doc.n
        for nome in C.NEGATIVI:
            w = r[nome]
            if w is None:
                continue
            visti_tipi.add(nome)
            d2 = mondo["docs"][w["doc"]]
            assert w["b"] - w["a"] == min(96, d2.n), (nome, w)
            la, lb = w["a"] - d2.base, w["b"] - d2.base
            assert 0 <= la < lb <= d2.n
            assert (w["c0"], w["c1"]) == (int(d2.off[la, 0]), int(d2.off[lb - 1, 1]))  # coordinate coerenti
            if w["doc"] == r["doc_id"]:
                assert not (la < j and i < lb), f"{nome} si sovrappone all'oro"
            else:
                assert nome == "neg_altro_doc"
        assert r["neg_altro_doc"] is None or r["neg_altro_doc"]["doc"] != r["doc_id"]
        assert 0.0 <= r["sovrapposizione_lessicale"] <= 1.0
    assert {"neg_bm25", "neg_head", "neg_casuale", "neg_altro_doc"} <= visti_tipi
    assert set(st["nulli"]) == set(C.NEGATIVI)
    del corpus


def test_al_massimo_una_domanda_per_documento_e_solo_train(mondo):
    righe, _ = _costruisci(mondo)
    docs = [r["doc_id"] for r in righe]
    assert len(docs) == len(set(docs))
    split = D.split_dei_documenti()
    assert all(split[d] == "train" for d in docs)
    assert all(r["tipo"] in ("puntuale", "tabella") for r in righe)


def test_determinismo_stesso_seme_stesso_sha256(mondo):
    b1 = C.serializza(_costruisci(mondo)[0])
    b2 = C.serializza(_costruisci(mondo)[0])
    assert hashlib.sha256(b1).hexdigest() == hashlib.sha256(b2).hexdigest()
    b3 = C.serializza(_costruisci(mondo, seme=C.SEME + 1)[0])  # altro seme: cambiano almeno le finestre casuali
    assert b1 != b3


def test_senza_testa_neg_head_null_e_contato(mondo):
    righe, st = C.costruisci_righe(mondo["scelte"], mondo["docs"], mondo["ids"], C.SEME, bm25_fn=mondo["bm25_fn"], head_fn=None)
    assert all(r["neg_head"] is None for r in righe)
    assert st["nulli"]["neg_head"] == len(righe)


# --------------------------------------------------------------------------- file congelato (se esiste)


def test_file_congelato_coerente_col_meta():
    if not C.USCITA.is_file():
        pytest.skip("coppie.jsonl non ancora congelato")
    meta = json.loads(C.USCITA.with_name("coppie.meta.json").read_text("utf-8"))
    assert C.sha256_file(C.USCITA) == meta["sha256_coppie_jsonl"]
    righe = [json.loads(x) for x in C.USCITA.read_text("utf-8").splitlines()]
    assert len(righe) == meta["n_righe"]
    assert len({r["doc_id"] for r in righe}) == len(righe)
    train = {d for d, s in D.split_dei_documenti().items() if s == "train"}
    fetta = C.documenti_fetta()
    lim = dict(zip(meta["doc_ids"], meta["limiti"][:-1], strict=True))
    for r in righe:
        assert r["doc_id"] in train and r["doc_id"] not in fetta
        assert r["tipo"] in ("puntuale", "tabella") and r["lingua"] in ("it", "en")
        off = H.leggi_offsets(HIDDEN, r["doc_id"])
        i, j = D.span_in_token(off, *r["span_oro"])
        for nome in ("positivo", *C.NEGATIVI):
            w = r[nome]
            if w is None:
                assert nome != "positivo"
                continue
            assert w["b"] - w["a"] == 96
            la, lb = w["a"] - lim[w["doc"]], w["b"] - lim[w["doc"]]
            off_w = off if w["doc"] == r["doc_id"] else H.leggi_offsets(HIDDEN, w["doc"])
            assert (w["c0"], w["c1"]) == (int(off_w[la, 0]), int(off_w[lb - 1, 1]))
            if nome != "positivo" and w["doc"] == r["doc_id"]:
                assert not (la < j and i < lb)
        assert np.isfinite(r["sovrapposizione_lessicale"])
