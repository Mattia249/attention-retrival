"""Split a gruppi, ruoli e quasi-duplicati (M0-S2-T3): tutto offline e senza PDF."""

from __future__ import annotations

import random

from ar.data import dedup, splits


def _doc(i: int, emittente: str, tipo: str = "bilancio_report_annuale", lingua: str = "it") -> dict:
    return {
        "doc_id": f"{i:016x}",
        "emittente": emittente,
        "tipo": tipo,
        "lingua": lingua,
        "lingua_rilevata": lingua,
        "pagine": 10,
        "path": f"x/{i}.pdf",
    }


def _corpus(n_emittenti: int = 40, per_emittente: int = 3) -> list[dict]:
    docs = []
    for e in range(n_emittenti):
        tipo = ("bilancio_report_annuale", "scheda_tecnica_manuale")[e % 2]
        lingua = ("it", "en")[(e // 2) % 2]
        for _ in range(per_emittente):
            docs.append(_doc(len(docs), f"Azienda {e} S.p.A.", tipo, lingua))
    return docs


def test_normalizza_emittente_unifica_forme_diverse():
    n = splits.normalizza_emittente
    assert n("Intesa Sanpaolo S.p.A.") == n("intesa-sanpaolo") == "intesasanpaolo"
    assert n("Banco Bilbao Vizcaya Argentaria") == "bbva"
    assert n(None) == "sconosciuta"


def test_un_gruppo_non_si_divide_e_il_risultato_e_stabile(tmp_path):
    docs = _corpus()
    csv1, csv2 = tmp_path / "a.csv", tmp_path / "b.csv"
    splits.write_splits(docs, csv1, seed=3)
    random.Random(0).shuffle(docs)  # l'ordine dei file non deve contare
    splits.write_splits(docs, csv2, seed=3)
    assert splits.verifica_disgiunti(csv1) == []
    a, b = splits.leggi_splits(csv1), splits.leggi_splits(csv2)
    assert {k: v["split"] for k, v in a.items()} == {k: v["split"] for k, v in b.items()}
    emittenti = {}
    for r in a.values():
        emittenti.setdefault(r["gruppo"], set()).add(r["split"])
    assert all(len(s) == 1 for s in emittenti.values())


def test_proporzioni_e_strati_sono_vicini_a_80_10_10(tmp_path):
    docs = _corpus(60, 3)
    riepilogo = splits.write_splits(docs, tmp_path / "d.csv", seed=1)["principale"]
    tot = sum(riepilogo.values())
    assert tot == len(docs)
    assert 0.7 <= riepilogo["train"] / tot <= 0.9
    assert riepilogo.get("dev", 0) >= 6 and riepilogo.get("test", 0) >= 6
    righe = splits.leggi_splits(tmp_path / "d.csv").values()
    for tipo in ("bilancio_report_annuale", "scheda_tecnica_manuale"):
        assert {r["split"] for r in righe if r["tipo"] == tipo} == {"train", "dev", "test"}


def test_controllo_facile_e_fuori_ambito_non_entrano_in_dev_test(tmp_path):
    docs = _corpus(20, 2)
    docs += [_doc(1000 + i, f"Contraente {i} Inc.", "contratto", "en") for i in range(30)]
    docs += [_doc(2000, "Banco Y", "bilancio_report_annuale", "es")]
    r = splits.write_splits(docs, tmp_path / "d.csv")
    assert r["controllo_facile"] == {"train": 30}
    assert r["fuori_ambito"] == {"escluso": 1}
    assert splits.verifica_disgiunti(tmp_path / "d.csv") == []


def test_quasi_duplicati_sono_nello_stesso_gruppo_e_le_copie_si_escludono(tmp_path):
    base = " ".join(f"clausola{i % 37} del contratto numero {i}" for i in range(400))
    modificato = base.replace("numero 5 ", "numero 5bis ")
    diverso = " ".join(f"pagina{i} bilancio consolidato utile netto {i * 7}" for i in range(400))
    f = [dedup.firma(t) for t in (base, modificato, diverso)]
    assert f[0] is not None
    sim = dedup.similarita(f)
    assert sim[0, 1] > 0.8 and sim[0, 2] < 0.2
    assert dedup.firma("troppo corto") is None

    docs = [_doc(i, f"Contraente {i} Inc.", "contratto", "en") for i in range(3)]
    coppie = dedup.coppie_simili(f, 0.6)
    gruppi = splits.costruisci_gruppi(docs, coppie)
    assert gruppi[docs[0]["doc_id"]] == gruppi[docs[1]["doc_id"]] != gruppi[docs[2]["doc_id"]]
    r = splits.write_splits(
        docs, tmp_path / "d.csv", gruppi=gruppi, duplicati=frozenset({docs[1]["doc_id"]})
    )
    assert r["duplicato"] == {"escluso": 1}


def test_i_gruppi_grandi_vanno_solo_in_train_e_dev_test_hanno_molte_emittenti(tmp_path):
    docs = _corpus(40, 2)
    docs += [_doc(5000 + i, "Gigante S.p.A.", "bilancio_report_annuale", "it") for i in range(9)]
    splits.write_splits(docs, tmp_path / "d.csv", seed=2)
    righe = splits.leggi_splits(tmp_path / "d.csv").values()
    assert {r["split"] for r in righe if r["emittente"].startswith("Gigante")} == {"train"}
    emittenti_dev = {r["gruppo"] for r in righe if r["split"] == "dev"}
    assert len(emittenti_dev) >= 3


def test_emittenti_fissate_vanno_dove_richiesto_e_il_resto_si_riequilibra(tmp_path):
    docs = _corpus(40, 2)
    docs += [_doc(7000 + i, "BBVA S.A.", "bilancio_report_annuale", "en") for i in range(4)]
    splits.write_splits(docs, tmp_path / "d.csv", seed=1, fissati={"bbva": "dev"})
    righe = splits.leggi_splits(tmp_path / "d.csv").values()
    assert {r["split"] for r in righe if r["emittente"].startswith("BBVA")} == {"dev"}
    assert splits.verifica_disgiunti(tmp_path / "d.csv") == []


def _scrivi(docs, percorso, **kw):
    splits.write_splits(docs, percorso, seed=3, **kw)
    return splits.leggi_splits(percorso)


def _aggiungi(vecchi_csv, tutti, nuovo_csv, coppie=(), duplicati=frozenset()):
    """Rifà lo split con il congelamento, come scripts/prepara_dataset.py."""
    vecchi = splits.leggi_splits(vecchi_csv)
    gruppi, fissi, esclusi = splits.gruppi_congelati(tutti, list(coppie), vecchi, duplicati)
    splits.write_splits(
        tutti,
        nuovo_csv,
        seed=3,
        gruppi=gruppi,
        duplicati=duplicati,
        gruppi_fissi=fissi,
        esclusi=esclusi,
    )
    return vecchi, splits.leggi_splits(nuovo_csv), esclusi


def test_aggiungere_documenti_non_sposta_quelli_gia_assegnati(tmp_path):
    base = _corpus(40, 2)
    _scrivi(base, tmp_path / "a.csv")
    nuovi = [_doc(9000 + i, f"Nuova {i} S.p.A.", "ricerca_settore", "it") for i in range(30)]
    # due documenti nuovi di un'emittente già in train e uno di un'emittente già in dev
    righe = splits.leggi_splits(tmp_path / "a.csv")
    em_train = next(r["emittente"] for r in righe.values() if r["split"] == "train")
    em_dev = next(r["emittente"] for r in righe.values() if r["split"] == "dev")
    extra = [_doc(9100, em_train), _doc(9101, em_dev)]
    vecchi, nuovo, esclusi = _aggiungi(tmp_path / "a.csv", base + nuovi + extra, tmp_path / "b.csv")
    assert splits.verifica_congelati(vecchi, nuovo) == []
    assert splits.verifica_disgiunti(tmp_path / "b.csv") == []
    assert nuovo[f"{9100:016x}"]["split"] == "train"  # segue il suo gruppo
    assert nuovo[f"{9101:016x}"]["split"] == "dev"  # il gruppo dev aveva 2 documenti: c'è posto
    assert {nuovo[d["doc_id"]]["split"] for d in nuovi} >= {
        "train",
        "dev",
    }  # i gruppi nuovi si distribuiscono
    assert esclusi == {}


def test_un_gruppo_di_valutazione_pieno_non_accoglie_altri_documenti(tmp_path):
    base = _corpus(40, 3)  # 3 per emittente = il tetto
    _scrivi(base, tmp_path / "a.csv")
    righe = splits.leggi_splits(tmp_path / "a.csv")
    em_dev = next(r["emittente"] for r in righe.values() if r["split"] == "dev")
    extra = [_doc(9200, em_dev), _doc(9201, em_dev)]
    vecchi, nuovo, esclusi = _aggiungi(tmp_path / "a.csv", base + extra, tmp_path / "b.csv")
    assert esclusi == {f"{9200:016x}": "oltre_tetto", f"{9201:016x}": "oltre_tetto"}
    assert (
        nuovo[f"{9200:016x}"]["split"] == "escluso"
        and nuovo[f"{9200:016x}"]["ruolo"] == "oltre_tetto"
    )
    assert splits.verifica_congelati(vecchi, nuovo) == []
    assert splits.verifica_disgiunti(tmp_path / "b.csv") == []


def test_un_documento_ponte_tra_gruppi_in_split_diversi_viene_escluso(tmp_path):
    base = _corpus(40, 2)
    _scrivi(base, tmp_path / "a.csv")
    righe = splits.leggi_splits(tmp_path / "a.csv")
    in_train = next(d for d in base if righe[d["doc_id"]]["split"] == "train")
    in_dev = next(d for d in base if righe[d["doc_id"]]["split"] == "dev")
    ponte = _doc(9300, "Ponte S.p.A.")
    tutti = [*base, ponte]
    idx = {d["doc_id"]: n for n, d in enumerate(tutti)}
    coppie = [
        (idx[in_train["doc_id"]], idx[ponte["doc_id"]], 0.7),
        (idx[in_dev["doc_id"]], idx[ponte["doc_id"]], 0.7),
    ]
    vecchi, nuovo, esclusi = _aggiungi(tmp_path / "a.csv", tutti, tmp_path / "b.csv", coppie)
    assert esclusi == {ponte["doc_id"]: "ponte"}
    assert splits.verifica_congelati(vecchi, nuovo) == []
    assert splits.verifica_disgiunti(tmp_path / "b.csv") == []


def test_una_copia_nuova_esce_e_il_documento_gia_assegnato_resta():
    vecchio, nuovo = _doc(1, "A S.p.A."), _doc(2, "B S.p.A.")
    docs = [vecchio, nuovo]  # ordinati per doc_id: il vecchio ha l'indice minore
    vecchi = {vecchio["doc_id"]: {"split": "dev", "ruolo": "principale"}}
    assert splits.copie_da_escludere(docs, [(0, 1, 0.95)], vecchi) == {nuovo["doc_id"]}
    # se il nuovo ha il doc_id più piccolo, esce comunque lui
    docs2 = [nuovo, vecchio]
    assert splits.copie_da_escludere(docs2, [(0, 1, 0.95)], vecchi) == {nuovo["doc_id"]}
    # senza storia, come prima: esce il secondo
    assert splits.copie_da_escludere(docs, [(0, 1, 0.95)]) == {nuovo["doc_id"]}
