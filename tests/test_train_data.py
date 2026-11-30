"""ar.train.data: mappa caratteri->token, ritaglio dei contesti, esclusioni, split, codifica."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from ar.train import data as D

ROOT = Path(__file__).resolve().parents[1]
REVISIONE = "2fc06364715b967f1860aea9cf38778875588b17"


class TokFinto:
    """Un token = spazi + parola, oppure a-capo (anche piu' di uno), come un BPE grezzo."""

    name_or_path = "finto"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, testo, add_special_tokens=False, return_offsets_mapping=False):
        pezzi = list(self._RE.finditer(testo))
        out = {"input_ids": [(hash(m.group()) % 997) for m in pezzi]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pezzi]
        return out


@pytest.fixture(scope="module")
def tok_reale():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            "Qwen/Qwen3.5-0.8B", revision=REVISIONE, local_files_only=True
        )
    except Exception:  # noqa: BLE001 (tokenizer non in cache: si salta)
        pytest.skip("tokenizer Qwen3.5-0.8B non in cache HF")


def _testo_doc(n_paragrafi: int, seed: int = 0) -> tuple[str, list[tuple[int, int, str]]]:
    """Testo con righe di pagina e righe vuote; ritorna anche i paragrafi (inizio, fine, testo)."""
    rng = np.random.default_rng(seed)
    parti, paragrafi, pos = [], [], 0
    for i in range(n_paragrafi):
        if i % 5 == 0:
            m = f"[[pagina {i // 5 + 1}]]\n"
            parti.append(m)
            pos += len(m)
        p = " ".join(f"p{i}w{int(x)}" for x in rng.integers(0, 50, 40))
        paragrafi.append((pos, pos + len(p), p))
        parti.append(p + "\n\n")
        pos += len(p) + 2
    return "".join(parti), paragrafi


def _domanda(qid, doc_id, par, k=0, fin=(0, 0), tipo="puntuale", **extra):
    a, b, p = par
    parole = p.split(" ")
    ris = " ".join(parole[3:9])
    inizio = a + p.index(ris)
    return {
        "qid": qid,
        "doc_id": doc_id,
        "type": tipo,
        "question": f"domanda {qid}?",
        "answer_char_spans": [[inizio, inizio + len(ris)]],
        "answer_text": ris,
        "header_text": None,
        "lingua": "it",
        "finestra": list(fin),
        **extra,
    }


@pytest.fixture()
def estrazioni(tmp_path):
    """Due documenti: ``lungo`` (molti paragrafi) e ``corto``."""
    est = tmp_path / "extracted"
    docs = {}
    for nome, n in (("lungo", 120), ("corto", 6)):
        testo, par = _testo_doc(n, seed=len(nome))
        (est / nome).mkdir(parents=True)
        (est / nome / "text.txt").write_bytes(testo.replace("\n", "\r\n").encode())
        docs[nome] = (testo, par)
    return est, docs


# ---------------------------------------------------------------------------


def test_leggi_testo_usa_newline_universali(estrazioni):
    est, docs = estrazioni
    assert D.leggi_testo("lungo", est) == docs["lungo"][0]
    assert "\r" not in D.leggi_testo("lungo", est)


def test_maschera_esclude_marcatori_e_righe_vuote():
    testo = "ciao mondo\n[[pagina 2]]\nsecondo rigo\n\nterzo rigo\n"
    off = np.array([(m.start(), m.end()) for m in TokFinto._RE.finditer(testo)], dtype=np.int32)
    m = D.maschera_token_esclusi(testo, off)
    toks = [testo[a:b] for a, b in off]
    esclusi = {t for t, x in zip(toks, m, strict=True) if x}
    assert "[[pagina" in esclusi and " 2]]" in esclusi
    assert "\n\n" in esclusi  # riga vuota fusa dal tokenizer
    assert "ciao" not in esclusi and " mondo" not in esclusi and " rigo" not in esclusi
    # l'a-capo di una riga normale non e' escluso
    assert not m[toks.index("\n")]


def test_span_in_token_estremi():
    off = np.array([(0, 3), (3, 7), (7, 12), (12, 15)], dtype=np.int32)
    assert D.span_in_token(off, 0, 15) == (0, 4)
    assert D.span_in_token(off, 4, 8) == (1, 3)  # token parzialmente coperti inclusi
    assert D.span_in_token(off, 3, 7) == (1, 2)
    assert D.span_in_token(off, 7, 7) is None
    assert D.span_in_token(off, 20, 30) is None


def test_coincide_ignora_gli_spazi_ma_non_le_parole():
    testo = "uno due  tre\nquattro cinque"
    off = np.array([(0, 3), (3, 7), (7, 12), (12, 20), (20, 27)], dtype=np.int32)
    assert D.coincide(testo, off, (1, 4), "due tre quattro")
    assert not D.coincide(testo, off, (1, 3), "due tre quattro")


def test_contesti_ritaglio_e_span(estrazioni):
    est, docs = estrazioni
    testo, par = docs["lungo"]
    tok = TokFinto()
    fin = (par[50][0], par[53][1])
    domande = [
        _domanda("q1", "lungo", par[50], fin=fin),
        _domanda("q2", "lungo", par[52], fin=fin),
        _domanda("q3", "lungo", par[100], fin=(par[99][0], par[101][1])),
    ]
    contesti, st = D.costruisci_contesti(
        domande, tok, token_contesto=300, seed=1, epoca=0, estrazioni=est
    )
    assert len(contesti) == 2 and st["n_domande"] == 3 and st["n_esclusi_totali"] == 0
    c = next(c for c in contesti if len(c.domande) == 2)  # q1 e q2 nella stessa finestra
    assert len(c.ids) == len(c.esclusi) == 300
    doc = D.CacheDocumenti(tok, estrazioni=est).get("lungo")
    # il ritaglio e' contiguo e coincide con i token del documento
    assert np.array_equal(c.ids, doc.ids[c.inizio_token : c.inizio_token + 300])
    assert np.array_equal(c.esclusi, doc.esclusi[c.inizio_token : c.inizio_token + 300])
    for d in c.domande:  # lo span in token (nel ritaglio) copre la risposta
        a, b = c.inizio_token + d.span[0], c.inizio_token + d.span[1]
        coperto = testo[doc.offsets[a, 0] : doc.offsets[b - 1, 1]]
        ris = next(x for x in domande if x["qid"] == d.qid)["answer_text"]
        assert ris in coperto
    # la finestra intera sta nel ritaglio
    fw = D.span_in_token(doc.offsets, *fin)
    assert c.inizio_token <= fw[0] and fw[1] <= c.inizio_token + 300


def test_contesti_deterministici_per_seed_ed_epoca(estrazioni):
    est, docs = estrazioni
    _, par = docs["lungo"]
    tok = TokFinto()
    dom = [_domanda("q1", "lungo", par[60], fin=(par[59][0], par[61][1]))]

    def inizio(**kw):
        c, _ = D.costruisci_contesti(dom, tok, token_contesto=400, estrazioni=est, **kw)
        return c[0].inizio_token

    assert inizio(seed=3, epoca=0) == inizio(seed=3, epoca=0)
    varia = {inizio(seed=3, epoca=e) for e in range(8)} | {
        inizio(seed=s, epoca=0) for s in range(8)
    }
    assert len(varia) > 3  # l'offset cambia con epoca e seed


def test_documento_piu_corto_del_contesto_e_intero(estrazioni):
    est, docs = estrazioni
    _, par = docs["corto"]
    tok = TokFinto()
    dom = [_domanda("q1", "corto", par[2], fin=(par[1][0], par[3][1]))]
    c, _ = D.costruisci_contesti(dom, tok, token_contesto=8192, estrazioni=est)
    n = len(D.CacheDocumenti(tok, estrazioni=est).get("corto").ids)
    assert len(c[0].ids) == n and c[0].inizio_token == 0


def test_esclude_e_conta_gli_esempi_che_non_coincidono(estrazioni):
    est, docs = estrazioni
    _, par = docs["lungo"]
    tok = TokFinto()
    fin = (par[10][0], par[12][1])
    buona = _domanda("buona", "lungo", par[10], fin=fin)
    # risposta diversa da testo[span]
    cattiva = _domanda("cattiva", "lungo", par[11], fin=fin)
    cattiva["answer_text"] = "parole che non stanno nel testo"
    # span fuori dal documento (nessun token)
    vuota = _domanda("vuota", "lungo", par[10], fin=fin)
    vuota["answer_char_spans"] = [[10**7, 10**7 + 5]]
    vuota["answer_text"] = ""
    # span fuori dal ritaglio: finestra che non lo contiene
    lontana = _domanda("lontana", "lungo", par[110], fin=fin)
    contesti, st = D.costruisci_contesti(
        [buona, cattiva, vuota, lontana], tok, token_contesto=200, estrazioni=est
    )
    assert [d.qid for c in contesti for d in c.domande] == ["buona"]
    assert st["n_domande_in"] == 4 and st["n_domande"] == 1 and st["n_esclusi_totali"] == 3
    assert st["esclusi_span_non_coincide"] == 1
    assert st["esclusi_span_vuoto"] == 1
    assert st["esclusi_fuori_ritaglio"] == 1


def test_span_header_della_tabella(estrazioni):
    est, docs = estrazioni
    _, par = docs["lungo"]
    tok = TokFinto()
    fin = (par[20][0], par[23][1])
    q = _domanda("t1", "lungo", par[22], fin=fin, tipo="tabella")
    h = par[20]
    q["answer_char_spans"].append([h[0], h[0] + 12])
    q["header_text"] = h[2][:12]
    c, _ = D.costruisci_contesti([q], tok, token_contesto=300, estrazioni=est)
    d = c[0].domande[0]
    assert d.span_header is not None and d.span_header[1] <= d.span[0]


def test_batches_deterministici_e_completi(estrazioni):
    est, docs = estrazioni
    _, par = docs["lungo"]
    dom = [
        _domanda(f"q{i}", "lungo", par[i], fin=(par[i - 1][0], par[i + 1][1]))
        for i in range(2, 100, 7)
    ]
    ds = D.DatasetTrain(dom, TokFinto(), token_contesto=200, seed=5, estrazioni=est)
    n = len(ds)
    ordine = [[c.domande[0].qid for c in b.contesti] for b in ds.batches(0, 4)]
    assert [len(b) for b in ordine[:-1]] == [4] * (len(ordine) - 1)
    piatto = [q for b in ordine for q in b]
    assert len(piatto) == n and len(set(piatto)) == n
    assert piatto == [q for b in ds.batches(0, 4) for q in [c.domande[0].qid for c in b.contesti]]
    altra = [c.domande[0].qid for b in ds.batches(1, 4) for c in b.contesti]
    assert altra != piatto and sorted(altra) == sorted(piatto)
    assert sum(1 for _ in ds.batches(0, 4, scarta_ultimo_incompleto=True)) == n // 4
    st = ds.statistiche(0)
    assert st["n_contesti"] == n and st["lunghezza_media_contesto"] == 200


def test_cache_su_disco(tmp_path, estrazioni):
    est, _ = estrazioni
    tok = TokFinto()
    c1 = D.CacheDocumenti(tok, estrazioni=est, cache_dir=tmp_path / "cache")
    a = c1.get("lungo")
    assert c1.n_tokenizzazioni == 1
    c2 = D.CacheDocumenti(tok, estrazioni=est, cache_dir=tmp_path / "cache")
    b = c2.get("lungo")
    assert c2.n_tokenizzazioni == 0 and c2.n_letture_disco == 1
    assert np.array_equal(a.ids, b.ids) and np.array_equal(a.offsets, b.offsets)
    assert np.array_equal(a.esclusi, b.esclusi)
    # testo cambiato: la cache non vale
    (est / "lungo" / "text.txt").write_text("altro testo del tutto\n", "utf-8")
    c3 = D.CacheDocumenti(tok, estrazioni=est, cache_dir=tmp_path / "cache")
    assert len(c3.get("lungo").ids) == 5 and c3.n_tokenizzazioni == 1


# ---------------------------------------------------------------------------
# domande e split
# ---------------------------------------------------------------------------


def scrivi_csv(p: Path, righe: list[tuple[str, str, str, str]]):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "split", "ruolo", "gruppo"])
        w.writerows(righe)


def scrivi_jsonl(p: Path, recs: list[dict]):
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), "utf-8")


def rec(qid, doc, tipo="puntuale", **extra):
    return {"qid": qid, "doc_id": doc, "type": tipo, "answer_char_spans": [[0, 5]], **extra}


def test_carica_domande_filtra_per_split(tmp_path):
    csvp = tmp_path / "documents.csv"
    scrivi_csv(
        csvp,
        [
            ("a", "train", "principale", "g1"),
            ("b", "dev", "principale", "g2"),
            ("c", "train", "principale", "g3"),
        ],
    )
    j1, j2 = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    scrivi_jsonl(j1, [rec("q1", "a"), rec("q2", "b"), rec("q3", "c", "figura")])
    scrivi_jsonl(
        j2, [rec("q1", "a"), rec("q4", "c"), rec("q5", "x"), rec("q6", "a", answer_char_spans=[])]
    )
    sc: dict = {}
    out = D.carica_domande([j1, j2], "train", documenti_csv=csvp, scarti=sc)
    assert [q["qid"] for q in out] == ["q1", "q4"]
    assert sc["fuori_split"] == 2 and sc["tipo"] == 1 and sc["duplicate"] == 1
    assert sc["senza_span"] == 1 and sc["tenute"] == 2
    assert [q["qid"] for q in D.carica_domande(j1, "dev", documenti_csv=csvp)] == ["q2"]


def test_verifica_disgiunzione_casi(tmp_path):
    csvp = tmp_path / "documents.csv"
    scrivi_csv(
        csvp,
        [
            ("a", "train", "principale", "g1"),
            ("b", "dev", "principale", "g2"),
            ("c", "test", "principale", "g3"),
            ("d", "train", "principale", "g2"),  # stesso gruppo di un dev: fuga
        ],
    )
    ok = {"train": [rec("1", "a")], "dev": [rec("2", "b")], "test": [rec("3", "c")]}
    ins = D.verifica_disgiunzione(ok, csvp)
    assert ins["train"] == {"a"} and ins["dev"] == {"b"}
    with pytest.raises(ValueError, match="split dev in 'train'"):
        D.verifica_disgiunzione({"train": [rec("1", "b")]}, csvp)
    with pytest.raises(ValueError, match="non e' in documents.csv"):
        D.verifica_disgiunzione({"train": [rec("1", "zzz")]}, csvp)
    with pytest.raises(ValueError, match="in comune"):
        D.verifica_disgiunzione({"train": [rec("1", "a")], "altro": [rec("2", "a")]}, csvp)
    with pytest.raises(ValueError, match="campo split"):
        D.verifica_disgiunzione({"train": [rec("1", "a", split="dev")]}, csvp)
    with pytest.raises(ValueError, match="gruppo g2"):
        D.verifica_disgiunzione({"train": [rec("1", "d")], "dev": [rec("2", "b")]}, csvp)
    # senza controllo dei gruppi la fuga di gruppo passa
    D.verifica_disgiunzione(
        {"train": [rec("1", "d")], "dev": [rec("2", "b")]}, csvp, controlla_gruppi=False
    )


@pytest.mark.skipif(
    not (ROOT / "data" / "splits" / "documents.csv").is_file()
    or not D.percorsi_train_default()[0].is_file(),
    reason="dati reali non presenti",
)
def test_disgiunzione_sui_dati_reali():
    csvp = ROOT / "data" / "splits" / "documents.csv"
    train = D.carica_domande(D.percorsi_train_default(), "train", documenti_csv=csvp)
    dev = D.leggi_jsonl(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    assert len(train) > 10_000 and len(dev) == 1115
    ins = D.verifica_disgiunzione({"train": train, "dev": dev}, csvp)
    assert not ins["train"] & ins["dev"]
    di = D.split_dei_documenti(csvp)
    test_docs = {d for d, s in di.items() if s == "test"}
    assert not ins["train"] & test_docs and not ins["dev"] & test_docs


# ---------------------------------------------------------------------------
# codifica della domanda
# ---------------------------------------------------------------------------


def test_codifica_domanda_finto():
    ids, inizio = D.codifica_domanda(TokFinto(), "che cosa e' previsto?")
    assert len(ids) == 5 and inizio == 1 and ids.dtype == np.int32  # "Query:" e' un token
    ids, inizio = D.codifica_domanda(TokFinto(), "una due tre quattro", max_token=3)
    assert len(ids) == 3 and inizio == 1
    tr = D.conta_troncate(TokFinto(), [{"question": "a b"}, {"question": "a " * 80}], max_token=64)
    assert tr["n"] == 2 and tr["troncate"] == 1


def test_codifica_domanda_reale(tok_reale):
    ids, inizio = D.codifica_domanda(tok_reale, "Come funziona il rimborso?")
    pezzi = [tok_reale.decode([i]) for i in ids]
    assert "".join(pezzi) == "Query: Come funziona il rimborso?"
    assert "".join(pezzi[:inizio]) == "Query:" and pezzi[inizio] == " Come"
    lunga = "parola " * 200
    ids, inizio = D.codifica_domanda(tok_reale, lunga, max_token=64)
    assert len(ids) == 64 and inizio == 2


def test_mappa_caratteri_token_reale(tok_reale):
    testo = "Il bilancio 2023 è stato approvato.\n\n[[pagina 2]]\nUtile netto: 1.234,5 milioni."
    ids, off = D.tokenizza_documento(tok_reale, testo)
    assert len(ids) == len(off) and off[0, 0] == 0
    a = testo.index("Utile netto")
    b = a + len("Utile netto: 1.234,5")
    i, j = D.span_in_token(off, a, b)
    coperto = testo[off[i, 0] : off[j - 1, 1]]
    assert "Utile netto: 1.234,5" in coperto
    assert off[i, 0] <= a < off[i, 1] and off[j - 1, 0] < b <= off[j - 1, 1]
    m = D.maschera_token_esclusi(testo, off)
    esclusi = "".join(testo[x:y] for (x, y), e in zip(off, m, strict=True) if e)
    assert "pagina" in esclusi and "2]]" in esclusi
    assert "Utile" not in esclusi and "bilancio" not in esclusi


@pytest.mark.skipif(not (ROOT / "data" / "extracted").is_dir(), reason="dati reali non presenti")
def test_esempi_reali_coincidono_con_answer_text(tok_reale):
    """Su 60 domande dev reali: tutti gli span in token coprono answer_text."""
    p = ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"
    if not p.is_file():
        pytest.skip("dev non presente")
    dom = D.leggi_jsonl(p)
    scelte = [q for q in dom if q["doc_id"] in {"77353be2be9cdebc", "1434723f5ac49636"}][:60]
    if not scelte:
        pytest.skip("documenti piccoli non presenti")
    contesti, st = D.costruisci_contesti(scelte, tok_reale, token_contesto=4096)
    assert st["n_esclusi_totali"] == 0 and st["n_domande"] == len(scelte)


def test_batch_senza_due_ritagli_dello_stesso_documento(estrazioni):
    est, docs = estrazioni
    _, par = docs["lungo"]
    _, par_c = docs["corto"]
    dom = [
        _domanda(f"l{i}", "lungo", par[i], fin=(par[i - 1][0], par[i + 1][1]))
        for i in range(2, 100, 14)
    ]
    dom += [_domanda("c1", "corto", par_c[2], fin=(par_c[1][0], par_c[3][1]))]
    ds = D.DatasetTrain(dom, TokFinto(), token_contesto=150, seed=2, estrazioni=est)
    for epoca in range(3):
        batch = list(ds.batches(epoca, 2))
        visti = [c.domande[0].qid for b in batch for c in b.contesti]
        assert sorted(visti) == sorted(q["qid"] for q in dom)
        assert len({c.doc_id for c in batch[0].contesti}) == len(batch[0].contesti)
