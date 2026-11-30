"""ar.train.data, dataset v2: intestazione esplicita, multihop, question_alt, batch per base,
duplicati nelle basi, lettura v2 e disgiunzione in make_dataset(domande=...).

Dati sintetici piccoli; tokenizer finto deterministico tra processi (crc32, non hash())."""

from __future__ import annotations

import json
import random
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ar.train import data as D

ROOT = Path(__file__).resolve().parents[1]


class TokFinto:
    """Un token = spazi + parola, oppure a-capo: come un BPE grezzo."""

    name_or_path = "finto-v2"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, testo, add_special_tokens=False, return_offsets_mapping=False):
        pezzi = list(self._RE.finditer(testo))
        out = {"input_ids": [zlib.crc32(m.group().encode()) % 997 for m in pezzi]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pezzi]
        return out


def _documento(n_par: int, seed: int) -> tuple[str, list[tuple[int, int, str]]]:
    """Testo con righe di pagina e righe vuote; paragrafi come (inizio, fine, testo)."""
    rng = np.random.default_rng(seed)
    parti, par, pos = [], [], 0
    for i in range(n_par):
        if i % 5 == 0:
            m = f"[[pagina {i // 5 + 1}]]\n"
            parti.append(m)
            pos += len(m)
        p = " ".join(f"p{i}w{int(x)}" for x in rng.integers(0, 50, 30))
        par.append((pos, pos + len(p), p))
        parti.append(p + "\n\n")
        pos += len(p) + 2
    return "".join(parti), par


def _risposta(par_k) -> tuple[int, int, str]:
    """Span e testo della risposta: parole 3..8 del paragrafo."""
    a, _, p = par_k
    ris = " ".join(p.split(" ")[3:9])
    inizio = a + p.index(ris)
    return inizio, inizio + len(ris), ris


def _domanda(qid, doc, par, k, *, fin=None, tipo="puntuale", **extra) -> dict:
    ini, fine, ris = _risposta(par[k])
    a, b, _ = par[k]
    return {
        "qid": qid,
        "doc_id": doc,
        "type": tipo,
        "question": f"domanda {qid}?",
        "answer_char_spans": [[ini, fine]],
        "answer_text": ris,
        "lingua": "it",
        "finestra": list(fin or (a, b)),
        **extra,
    }


def _scrivi_jsonl(p: Path, recs: list[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), "utf-8")


@pytest.fixture()
def est(tmp_path):
    """``extracted/doc0``..``doc12`` (30 paragrafi ciascuno): (radice, {doc: (testo, par)})."""
    root = tmp_path / "extracted"
    docs = {}
    for i in range(13):
        testo, par = _documento(30, seed=i)
        (root / f"doc{i}").mkdir(parents=True)
        (root / f"doc{i}" / "text.txt").write_bytes(testo.replace("\n", "\r\n").encode())
        docs[f"doc{i}"] = (testo, par)
    return root, docs


# ---------------------------------------------------------------------------
# 1. intestazione di tabella
# ---------------------------------------------------------------------------


def test_intestazione_esplicita_e_regole_dei_record_vecchi(est):
    root, docs = est
    _, par = docs["doc0"]
    tok = TokFinto()
    doc = D.CacheDocumenti(tok, estrazioni=root).get("doc0")
    fin = (par[20][0], par[23][1])
    hdr = (par[20][0], par[20][0] + 12)  # intestazione: 12 caratteri all'inizio del paragrafo 20
    ans = _risposta(par[22])[:2]
    tab_vecchia = _domanda("tab-vecchia", "doc0", par, 22, fin=fin, tipo="tabella")
    tab_vecchia["answer_char_spans"] = [list(ans), list(hdr)]  # record pre-v2: [1] = intestazione
    tab_v2 = _domanda(
        "tab-v2",
        "doc0",
        par,
        22,
        fin=fin,
        tipo="tabella",
        header_char_spans=[list(hdr)],
    )
    tab_v2["answer_char_spans"] = [list(ans), list(hdr)]
    punt_hdr = _domanda("punt-hdr", "doc0", par, 22, fin=fin, header_char_spans=[list(hdr)])
    due_span_punt = _domanda("due-span", "doc0", par, 22, fin=fin)
    due_span_punt["answer_char_spans"] = [list(ans), list(hdr)]  # puntuale: [1] NON e' header

    contesti, _ = D.costruisci_contesti(
        [tab_vecchia, tab_v2, punt_hdr, due_span_punt],
        tok,
        token_contesto=600,
        seed=0,
        estrazioni=root,
    )
    assert len(contesti) == 1
    c = contesti[0]
    atteso_tok = D.span_in_token(doc.offsets, *hdr)
    atteso = (atteso_tok[0] - c.inizio_token, atteso_tok[1] - c.inizio_token)
    per_qid = {d.qid: d for d in c.domande}
    assert per_qid["tab-vecchia"].span_header == atteso
    assert per_qid["tab-v2"].span_header == atteso
    assert per_qid["punt-hdr"].span_header == atteso
    assert per_qid["due-span"].span_header is None
    assert per_qid["tab-v2"].tipo == "tabella"


# ---------------------------------------------------------------------------
# 2. multihop2
# ---------------------------------------------------------------------------


def test_multihop_esclusi_di_default_e_primo_salto_con_includi(est):
    root, docs = est
    _, par = docs["doc1"]
    tok = TokFinto()
    fin = (par[3][0], par[4][1])
    mh = _domanda("mh", "doc1", par, 3, fin=fin, tipo="multihop2")
    b_ini, b_fine, b_ris = _risposta(par[25])  # secondo salto, lontano: fuori dalla finestra
    mh["hop_spans"] = [list(mh["answer_char_spans"][0]), [b_ini, b_fine]]
    mh["answer_char_spans"] = [list(mh["answer_char_spans"][0]), [b_ini, b_fine]]
    mh["header_char_spans"] = []
    ok = _domanda("ok", "doc1", par, 3, fin=fin)

    contesti, st = D.costruisci_contesti([mh, ok], tok, token_contesto=300, seed=0, estrazioni=root)
    assert st["esclusi_multihop"] == 1 and st["n_esclusi_totali"] == 1
    assert [d.qid for c in contesti for d in c.domande] == ["ok"]

    contesti, st = D.costruisci_contesti(
        [mh, ok], tok, token_contesto=300, seed=0, estrazioni=root, includi_multihop=True
    )
    assert st["esclusi_multihop"] == 0 and st["n_esclusi_totali"] == 0
    c = next(c for c in contesti if any(d.qid == "mh" for d in c.domande))
    d = next(x for x in c.domande if x.qid == "mh")
    doc = D.CacheDocumenti(tok, estrazioni=root).get("doc1")
    i, j = d.span[0] + c.inizio_token, d.span[1] + c.inizio_token
    coperto = docs["doc1"][0][doc.offsets[i, 0] : doc.offsets[j - 1, 1]]
    assert mh["answer_text"] in coperto  # il primo salto e' la risposta
    assert d.span_header is None  # il secondo salto non e' un'intestazione


# ---------------------------------------------------------------------------
# 3. question_alt come query
# ---------------------------------------------------------------------------


def test_question_alt_frazione_deterministica(est):
    root, docs = est
    _, par = docs["doc2"]
    tok = TokFinto()
    dom = [
        _domanda(f"q{k}", "doc2", par, k, question_alt=f"alt {k}?", lingua_alt="en")
        for k in range(30)
    ]
    dom.append(_domanda("senza-alt", "doc2", par, 0))

    def testi(epoca=1, **kw):
        cs, st = D.costruisci_contesti(
            dom, tok, token_contesto=300, seed=4, epoca=epoca, estrazioni=root, **kw
        )
        return {d.qid: (d.testo, d.lingua) for c in cs for d in c.domande}, st

    base, st0 = testi()
    zero, st_zero = testi(frazione_alt=0.0)
    assert base == zero and st0 == st_zero  # frazione 0 = comportamento di sempre
    assert st0["n_query_alt"] == 0
    assert all(base[f"q{k}"] == (f"domanda q{k}?", "it") for k in range(30))

    tutte, st1 = testi(frazione_alt=1.0)
    assert all(tutte[f"q{k}"] == (f"alt {k}?", "en") for k in range(30))
    assert tutte["senza-alt"] == ("domanda senza-alt?", "it")  # senza question_alt: invariata
    assert st1["n_query_alt"] == 30

    meta, _ = testi(frazione_alt=0.5)
    assert meta == testi(frazione_alt=0.5)[0]  # deterministico
    scelte = {q for q, (t, _) in meta.items() if t.startswith("alt")}
    assert 5 <= len(scelte) <= 25  # circa meta', entro il rumore di 30 domande
    altra_epoca, _ = testi(epoca=2, frazione_alt=0.5)
    assert scelte != {q for q, (t, _) in altra_epoca.items() if t.startswith("alt")}

    # nessun uso del random globale
    np.random.seed(0)
    random.seed(0)
    x = testi(frazione_alt=0.5)[0]
    np.random.seed(1)
    random.seed(99)
    assert x == testi(frazione_alt=0.5)[0]

    with pytest.raises(ValueError, match="frazione_alt"):
        testi(frazione_alt=1.5)


# ---------------------------------------------------------------------------
# 4. batch dalla stessa base
# ---------------------------------------------------------------------------

BASI = [
    ["doc0", "doc1", "doc2", "doc3"],
    ["doc4", "doc5", "doc6", "doc7"],
    ["doc8", "doc9", "doc10", "doc11", "doc0"],  # doc0 sta anche qui: vale la prima base
]


def _domande_per_documento(docs, nomi) -> list[dict]:
    """Tre domande per documento, ciascuna nella sua finestra (= un contesto a testa)."""
    dom = []
    for nome in nomi:
        _, par = docs[nome]
        for k in (3, 13, 23):
            dom.append(_domanda(f"{nome}-{k}", nome, par, k))
    return dom


def test_batch_dalla_stessa_base(est):
    root, docs = est
    tok = TokFinto()
    dom = _domande_per_documento(docs, [f"doc{i}" for i in range(13)])  # doc12: in nessuna base
    ds = D.DatasetTrain(dom, tok, token_contesto=300, seed=2, estrazioni=root, basi=BASI)
    assert ds.basi == BASI
    lotti = list(ds.batches(0, 4))
    assert sorted(c.domande[0].qid for b in lotti for c in b.contesti) == sorted(
        q["qid"] for q in dom
    )  # ogni contesto una volta sola
    # stesso documento mai due volte nel batch finche' ci sono alternative: solo gli ultimi 3
    # batch possono avere doppioni (restano al massimo 9 contesti, cioe' 3 batch)
    assert all(len({c.doc_id for c in b.contesti}) == len(b.contesti) for b in lotti[:-3])
    assert ds.statistiche_batch(0, 4)["batch_con_doppio_documento"] <= 3

    def ordine(d, e):
        return [[c.domande[0].qid for c in b.contesti] for b in d.batches(e, 4)]

    assert ordine(ds, 0) == ordine(ds, 0) and ordine(ds, 0) != ordine(ds, 1)

    pieni = [len(b.contesti) for b in ds.batches(0, 4, scarta_ultimo_incompleto=True)]
    assert all(n == 4 for n in pieni) and sum(pieni) == (len(dom) // 4) * 4


def test_quota_stessa_base_supera_la_casuale(est):
    root, docs = est
    tok = TokFinto()
    # doc0 sta in due basi: vale la prima (B1). Se contasse in B3, B1 avrebbe 9 contesti
    # (non multipli di 4) e la quota scenderebbe sotto 1.
    dom = _domande_per_documento(docs, [f"doc{i}" for i in range(12)])
    con_basi = D.DatasetTrain(dom, tok, token_contesto=300, seed=2, estrazioni=root, basi=BASI)
    q_base = con_basi.statistiche_batch(0, 4)["quota_stessa_base"]
    assert q_base == pytest.approx(1.0)
    # linea di base: batch casuali sullo stesso dataset, media su 20 seed
    casuali = []
    for s in range(5):
        d = D.DatasetTrain(dom, tok, token_contesto=300, seed=s, estrazioni=root)
        casuali.append(d.statistiche_batch(0, 4, basi=BASI)["quota_stessa_base"])
    q_casuale = float(np.mean(casuali))
    assert q_casuale < 0.6 and q_base > q_casuale + 0.3
    # senza basi la quota non e' definita
    casuale = D.DatasetTrain(dom, tok, token_contesto=300, seed=2, estrazioni=root)
    assert casuale.statistiche_batch(0, 4)["quota_stessa_base"] is None
    # con un documento senza base (3 contesti orfani: il batch che parte da lui conta 0)
    dom13 = _domande_per_documento(docs, [f"doc{i}" for i in range(13)])
    con_orfano = D.DatasetTrain(dom13, tok, token_contesto=300, seed=2, estrazioni=root, basi=BASI)
    assert con_orfano.statistiche_batch(0, 4)["quota_stessa_base"] > 0.6


# ---------------------------------------------------------------------------
# 5. duplicati della risposta nelle basi
# ---------------------------------------------------------------------------


def _domanda_testo(qid, doc, risposta) -> dict:
    return {"qid": qid, "doc_id": doc, "answer_text": risposta, "question": "q", "type": "puntuale"}


def test_filtra_duplicati_in_base(tmp_path):
    est_dir = tmp_path / "extracted"
    testi = {
        "a": (
            "Introduzione. Il limite  massimo e' 500 euro\nannui per ogni cliente, da regolamento."
        ),
        "b": "Altro testo. IL LIMITE MASSIMO E' 500 EURO ANNUI PER OGNI CLIENTE, da regolamento.",
        "c": "Documento terzo: il limite massimo e' 500 euro annui per ogni cliente.",
        "d": "Testo corto e non correlato.",
        "x": "Un altro documento senza basi.",
    }
    for nome, t in testi.items():
        (est_dir / nome).mkdir(parents=True)
        (est_dir / nome / "text.txt").write_text(t, "utf-8")
    lim = "Il limite  massimo e' 500 euro\nannui per ogni cliente"
    frase = "il limite massimo e' 500 euro annui per ogni cliente"
    dom = [
        _domanda_testo("qa", "a", lim),  # in b, stessa base: scartata
        _domanda_testo("qb", "b", "IL LIMITE MASSIMO E' 500 EURO ANNUI PER OGNI CLIENTE"),
        _domanda_testo("qc", "c", frase),  # in c stesso, ma d (la sua base) non la contiene
        _domanda_testo("qcorta", "a", "500 euro"),  # sotto min_car: tenuta
        _domanda_testo("qsolo", "a", "questa frase compare solo nel documento a e non altrove"),
        _domanda_testo("qx", "x", frase),  # documento in nessuna base
    ]
    basi = [["a", "b"], ["c", "d"]]
    tenute, st = D.filtra_duplicati_in_base(dom, basi, estrazioni=est_dir)
    assert [q["qid"] for q in tenute] == ["qc", "qcorta", "qsolo", "qx"]
    assert st["scartate"] == 2 and st["n_domande_out"] == 4 and st["n_domande_in"] == 6
    assert st["senza_vicini"] == 1 and st["candidate"] == 5
    assert {e["qid"]: e["trovato_in"] for e in st["esempi"]} == {"qa": "b", "qb": "a"}
    assert st["documenti_senza_testo"] == 0


def test_filtra_duplicati_uguale_al_confronto_diretto(tmp_path):
    """Il prefiltro sui quadrigrammi non cambia l'esito rispetto al confronto diretto."""
    rng = np.random.default_rng(7)
    nomi = [f"d{i}" for i in range(8)]
    parole = [f"parola{k}" for k in range(9)]
    est_dir = tmp_path / "extracted"
    toks = {}
    for nome in nomi:
        toks[nome] = [parole[k] for k in rng.integers(0, len(parole), 300)]
        testo = " ".join(toks[nome])
        (est_dir / nome).mkdir(parents=True)
        # alcuni documenti in maiuscolo: il confronto e' senza distinzione di maiuscole
        (est_dir / nome / "text.txt").write_text(
            testo.upper() if nome in ("d1", "d4") else testo, "utf-8"
        )
    dom = []
    for nome in nomi:
        for j in range(6):
            src = nomi[int(rng.integers(0, len(nomi)))]  # risposta copiata da src
            a = int(rng.integers(0, 280))
            ris = " ".join(toks[src][a : a + int(rng.integers(10, 14))])
            dom.append(_domanda_testo(f"{nome}-{j}", nome, ris))
    dom.append(_domanda_testo("inventata", "d0", "questa risposta non compare in nessun testo"))
    basi = [["d0", "d1", "d2", "d3"], ["d3", "d4", "d5"], ["d6", "d7", "d0"]]

    # riferimento: confronto diretto, documento per documento
    vicini: dict[str, set[str]] = {}
    for base in basi:
        for d in base:
            vicini.setdefault(d, set()).update(x for x in base if x != d)
    testi_norm = {n: D.normalizza_spazi(D.leggi_testo(n, est_dir)).lower() for n in nomi}
    attesi = []
    for q in dom:
        r = D.normalizza_spazi(q["answer_text"])
        duplicata = len(r) >= 40 and any(
            r.lower() in testi_norm[e] for e in vicini.get(q["doc_id"], ())
        )
        if not duplicata:
            attesi.append(q["qid"])

    tenute, st = D.filtra_duplicati_in_base(dom, basi, estrazioni=est_dir)
    assert [q["qid"] for q in tenute] == attesi
    assert 0 < st["scartate"] < len(dom)


# ---------------------------------------------------------------------------
# 6. lettura del dataset v2
# ---------------------------------------------------------------------------


def test_leggi_domande_v2_filtro_validita_e_campione_p3(tmp_path):
    v2, valide, p3 = tmp_path / "v2.jsonl", tmp_path / "valide.jsonl", tmp_path / "p3.jsonl"

    def rec(qid, tipo="puntuale", spans=((0, 5),)):
        return {
            "qid": qid,
            "doc_id": "d",
            "split": "train",
            "type": tipo,
            "answer_char_spans": [list(s) for s in spans],
            "answer_text": "xxxxx",
            "question": "q",
        }

    buone = [rec(f"v2-{i}", "puntuale" if i % 2 else "tabella") for i in range(40)]
    mh = rec("v2-mh", "multihop2", spans=((0, 5), (9, 12)))
    extra = [
        rec("v2-amb"),
        rec("v2-nr"),
        rec("v2-nogiu"),
        rec("v2-null"),
        rec("v2-0"),  # duplicato del primo v2-0
        rec("v2-span", spans=()),
        rec("v2-fig", tipo="figura"),
    ]
    giu = [
        {"qid": f"v2-{i}", "qualita": {"risponde": "si", "ambigua": "no", "naturale": 4}}
        for i in range(40)
    ]
    giu += [
        {"qid": "v2-mh", "qualita": {"risponde": "si", "ambigua": "no", "naturale": 4}},
        {"qid": "v2-amb", "qualita": {"risponde": "si", "ambigua": "si", "naturale": 4}},
        {"qid": "v2-nr", "qualita": {"risponde": "no", "ambigua": "no", "naturale": 4}},
        {"qid": "v2-null", "qualita": None},
    ]
    _scrivi_jsonl(v2, buone + [mh] + extra)
    _scrivi_jsonl(valide, giu)
    pool = [rec(f"p3-{i}", "puntuale" if i % 3 else "tabella") for i in range(30)]
    pool += [
        rec("p3-fig", tipo="figura"),
        rec("p3-nospan", spans=()),
        rec("v2-0"),  # qid gia' in v2: non si ripete
    ]
    _scrivi_jsonl(p3, pool)

    dom, st = D.leggi_domande_v2([v2], valide, [p3], quota_p3=0.15, seed=1)
    assert st["n_v2_in"] == 40 + 1 + 7
    assert st["n_v2_tenute"] == 41
    assert st["scartate_non_valide"] == 2 and st["scartate_senza_giudizio"] == 2
    assert st["duplicate"] == 1 and st["senza_span"] == 1 and st["tipo"] == 1
    assert st["n_p3_disponibili"] == 30
    atteso = round(41 * 0.15 / 0.85)
    assert st["n_p3_richieste"] == atteso and st["n_p3"] == atteso
    qids = [q["qid"] for q in dom]
    assert qids[:41] == [f"v2-{i}" for i in range(40)] + ["v2-mh"]
    assert all(q.startswith("p3-") for q in qids[41:]) and len(qids) == 41 + atteso
    assert "v2-null" not in qids and "v2-amb" not in qids and "p3-fig" not in qids

    assert [q["qid"] for q in D.leggi_domande_v2([v2], valide, [p3], seed=1)[0]] == qids
    assert [q["qid"] for q in D.leggi_domande_v2([v2], valide, [p3], seed=2)[0][41:]] != qids[41:]

    sol, st0 = D.leggi_domande_v2([v2], valide, [p3], quota_p3=0.0)
    assert st0["n_p3"] == 0 and len(sol) == 41
    _, st6 = D.leggi_domande_v2([v2], None, [p3], quota_p3=0.6)
    assert st6["n_p3"] == 30 and st6["scartate_senza_giudizio"] == 0  # senza valide: nessun filtro
    with pytest.raises(ValueError, match="quota_p3"):
        D.leggi_domande_v2([v2], valide, [p3], quota_p3=1.0)


# ---------------------------------------------------------------------------
# 7. basi.json e make_dataset(domande=...)
# ---------------------------------------------------------------------------


def test_carica_basi_regimi(tmp_path):
    p = tmp_path / "basi.json"
    p.write_text(
        json.dumps(
            {
                "per_split": {
                    "train": [
                        {"id": "t0", "regime": "tipica", "doc_ids": ["a", "b"]},
                        {"id": "d0", "regime": "difficile", "doc_ids": ["c"]},
                        {"id": "g", "regime": "grande", "doc_ids": ["a", "b", "c"]},
                    ],
                    "dev": [],
                }
            }
        ),
        "utf-8",
    )
    assert D.carica_basi(p) == [["a", "b"], ["c"]]  # tutti tranne grande, ordine del file
    assert D.carica_basi(p, regimi=("difficile",)) == [["c"]]
    assert D.carica_basi(p, regimi="grande") == [["a", "b", "c"]]
    assert D.carica_basi(p, "dev") == []
    with pytest.raises(ValueError, match="test"):
        D.carica_basi(p, "test")


@pytest.mark.skipif(not (ROOT / "data/synth-v2/basi.json").is_file(), reason="basi v2 non presenti")
def test_carica_basi_dati_reali():
    basi = D.carica_basi(ROOT / "data/synth-v2/basi.json")
    assert len(basi) == 300 + 150 and all(b for b in basi)


def test_make_dataset_domande_applica_la_disgiunzione(tmp_path):
    csvp = tmp_path / "documents.csv"
    csvp.write_text(
        "doc_id,split,ruolo,gruppo\na,train,principale,g1\nb,dev,principale,g2\n", "utf-8"
    )
    est_dir = tmp_path / "extracted"
    testo, par = _documento(20, seed=1)
    (est_dir / "a").mkdir(parents=True)
    (est_dir / "a" / "text.txt").write_text(testo, "utf-8")
    cfg = SimpleNamespace(
        train=SimpleNamespace(seed=3, teacher=SimpleNamespace(length_tokens={"short": 300})),
        search=SimpleNamespace(
            query=SimpleNamespace(template=D.TEMPLATE_DOMANDA, max_vectors=D.MAX_TOKEN_DOMANDA)
        ),
    )
    kw = dict(
        tokenizer=TokFinto(),
        estrazioni=est_dir,
        cache_dir=tmp_path / "cache",
        documenti_csv=csvp,
        includi_multihop=True,
        frazione_alt=0.25,
        basi=[["a"]],
    )
    ds = D.make_dataset(cfg, domande=[_domanda("ok", "a", par, 3)], **kw)
    assert len(ds.domande) == 1 and ds.includi_multihop and ds.frazione_alt == 0.25
    assert ds.basi == [["a"]] and ds.seed == 3
    with pytest.raises(ValueError, match="disgiunzione"):  # doc 'b' sta in dev
        D.make_dataset(cfg, domande=[_domanda("fuga", "b", par, 3)], **kw)
    with pytest.raises(ValueError, match="alternativi"):
        D.make_dataset(cfg, domande=[], percorsi=[tmp_path / "x.jsonl"], **kw)
