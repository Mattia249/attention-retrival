"""ar.eval.baselines.late_chunking: finestre, containment, pooling, classifica, cache, righe.

Nei test il modello e' un finto (un vettore one-hot per id, sentinella per gli speciali) e il
tokenizzatore e' a parole, con offset come HF. Il tokenizer jina reale serve solo per la
tokenizzazione (test d), il Qwen solo per gli offset. Nessun forward vero, GPU o rete.
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ar.eval.baselines import late_chunking as LC
from ar.train import data as D
from ar.train import eval_rapida as E

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures"
PREFISSO = "Represent the document for retrieval: "  # come in V10 (retrieval.passage)
DIM = 5200  # una dimensione per parola (id % (DIM - 1)) piu' la sentinella in fondo
SPECIALI_FINTI = frozenset({0, 2, *range(900, 1000)})  # CLS, SEP e prefisso del TokFinto

TESTO_A = (
    "Il pluto è un pianeta nano del sistema solare. Fu scoperto nel 1930 dall'astronomo "
    "Tombaugh. Nel 2006 l'Unione astronomica lo ha riclassificato."
)
TESTO_B = "La tabella mostra i ricavi del 2019 e il codice ZEBRA-42 per il fornitore principale."


def id_parola(parola: str) -> int:
    return 1000 + zlib.crc32(parola.encode("utf-8")) % 4096


class TokFinto:
    """Tokenizzatore a parole con offset come HF: CLS=0 e SEP=2 con offset (0, 0).

    Le parole del prefisso di task hanno id 900+k (sentinella); le altre ``id_parola``.
    """

    name_or_path = "finto/parole"

    def __call__(self, testo, add_special_tokens=True, return_offsets_mapping=True):
        lp = len(PREFISSO) if testo.startswith(PREFISSO) else 0
        ids, offs, k = [], [], 0
        for m in re.finditer(r"\S+", testo):
            if m.end() <= lp:
                ids.append(900 + k)
                k += 1
            else:
                ids.append(id_parola(m.group()))
            offs.append((m.start(), m.end()))
        if add_special_tokens:
            ids, offs = [0, *ids, 2], [(0, 0), *offs, (0, 0)]
        return {"input_ids": ids, "offset_mapping": offs}


class ModelloFinto:
    """Stessa interfaccia di ``LC.Modello``. Un token e' one-hot su ``id % (dim - 1)``; gli id
    in ``speciali`` hanno una sentinella enorme nell'ultima dimensione, cosi' una fuga di
    speciali o di prefisso nel pooling si vede subito."""

    nome = "finto/jina"
    revisione = "rev-test"
    prefisso_passage = PREFISSO

    def __init__(self, dim: int = DIM, speciali: frozenset = SPECIALI_FINTI):
        self.dimensione = dim
        self.speciali = speciali
        self.forward: list[tuple[list[int], str]] = []
        self.encode_chiamate: list[tuple[list[str], str]] = []

    def _vec(self, i: int) -> np.ndarray:
        v = np.zeros(self.dimensione, dtype=np.float32)
        if i in self.speciali:
            v[-1] = 1e6
        else:
            v[i % (self.dimensione - 1)] = 1.0
        return v

    def token_embeddings(self, ids, task):
        self.forward.append((list(ids), task))
        return np.stack([self._vec(int(i)) for i in ids])

    def encode(self, testi, task):
        self.encode_chiamate.append((list(testi), task))
        out = []
        for t in testi:
            v = np.zeros(self.dimensione, dtype=np.float32)
            for m in re.finditer(r"\S+", t):
                v += self._vec(id_parola(m.group()))
            out.append(v / max(float(np.linalg.norm(v)), 1e-9))
        return np.stack(out)


def corpus_da_offset(tmp_path, testi: dict[str, str], offsets: list[np.ndarray]) -> E.CorpusDev:
    doc_ids = list(testi)
    limiti = [0]
    for off in offsets:
        limiti.append(limiti[-1] + len(off))
    return E.CorpusDev(
        tmp_path,
        doc_ids,
        np.asarray(limiti, dtype=np.int64),
        [np.asarray(o, dtype=np.int32).reshape(-1, 2) for o in offsets],
        np.zeros(limiti[-1], dtype=bool),
        dict(testi),
    )


def corpus_di(tmp_path, testi: dict[str, str]) -> E.CorpusDev:
    """Offset stile Qwen: un token per parola, senza spazi iniziali."""
    offsets = [[m.span() for m in re.finditer(r"\S+", testi[d])] for d in testi]
    return corpus_da_offset(tmp_path, testi, offsets)


def pezzi_a_gruppi(corpus, k: int) -> list[tuple[int, int, int]]:
    out = []
    for di in range(len(corpus.doc_ids)):
        base = int(corpus.limiti[di])
        n = int(corpus.limiti[di + 1]) - base
        out.extend((di, base + a, base + min(a + k, n)) for a in range(0, n, k))
    return out


def atteso_da_token(modello: ModelloFinto, token, cs: int, ce: int):
    """Oracolo: media normalizzata dei token ``(inizio, fine, id)`` dentro ``[cs, ce)``."""
    vs = [modello._vec(i) for s, e, i in token if s < e and cs <= s and e <= ce]
    if not vs:
        return None
    v = np.mean(np.stack(vs), axis=0)
    return v / np.linalg.norm(v)


def token_parole(testo: str):
    return [(m.start(), m.end(), id_parola(m.group())) for m in re.finditer(r"\S+", testo)]


# ---------------------------------------------------------------------------
# (a) finestre
# ---------------------------------------------------------------------------


def test_finestre_coprono_ogni_pezzo_e_rispettano_il_massimo():
    fissi = 2 + 5  # CLS, SEP e prefisso di task
    fin = LC.finestre_documento(20000, 8192, 1024, token_fissi=fissi)
    assert len(fin) == 3
    assert fin[0][0] == 0 and fin[-1][1] == 20000
    assert all((e - s) + fissi <= 8192 for s, e in fin)
    for (s1, e1), (s2, _) in zip(fin, fin[1:], strict=False):
        assert s1 < s2 and e1 - s2 >= 1024  # sovrapposizione almeno 1024
    rng = np.random.default_rng(0)
    pezzi = []
    for _ in range(2000):
        a = int(rng.integers(0, 20000 - 300))
        pezzi.append((a, a + int(rng.integers(1, 300))))
    for (a, b), k in zip(pezzi, LC.assegna_finestre(pezzi, fin), strict=True):
        s, e = fin[k]
        assert s <= a and b <= e


def test_finestre_documento_corto_e_parametri_errati():
    assert LC.finestre_documento(10, 8192, 1024) == [(0, 10)]
    assert LC.finestre_documento(0) == []
    with pytest.raises(ValueError):
        LC.finestre_documento(10, 100, 100)  # sovrapposizione >= finestra
    with pytest.raises(ValueError):
        LC.finestre_documento(10, 100, 10, token_fissi=95)


# ---------------------------------------------------------------------------
# (c) finestra piu' centrale
# ---------------------------------------------------------------------------


def test_assegna_il_pezzo_alla_finestra_piu_centrale():
    fin = [(0, 8182), (7158, 12000)]
    asg = LC.assegna_finestre([(7200, 7250), (8000, 8050), (7170, 7180), None, (7000, 7010)], fin)
    assert asg == [0, 1, 0, None, 0]
    # a parita' di distanza vince la prima
    assert LC.assegna_finestre([(40, 60)], [(0, 100), (0, 100)]) == [0]
    # un pezzo che non sta in nessuna finestra e' un errore
    with pytest.raises(ValueError):
        LC.assegna_finestre([(50, 150)], [(0, 100)])


# ---------------------------------------------------------------------------
# (b) pooling: media esatta dei soli token dentro il pezzo, senza prefisso e speciali
# ---------------------------------------------------------------------------


def test_pooling_e_media_esatta_senza_prefisso_ne_speciali(tmp_path):
    corpus = corpus_di(tmp_path, {"a": TESTO_A})
    pezzi = pezzi_a_gruppi(corpus, 3)
    m = ModelloFinto()
    mat, pz = LC.index_document(0, corpus, m, TokFinto(), pezzi=pezzi)
    assert mat.shape == (len(pezzi), DIM) and pz == pezzi
    toks = token_parole(TESTO_A)
    for p, (_, a, b) in enumerate(pz):
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        np.testing.assert_allclose(mat[p], atteso_da_token(m, toks, cs, ce), atol=1e-6)
    # un solo forward: [CLS] + prefisso + testo + [SEP], task di passaggio
    assert len(m.forward) == 1
    ids, task = m.forward[0]
    assert task == "retrieval.passage"
    assert ids[0] == 0 and ids[-1] == 2
    assert ids[1:6] == [900, 901, 902, 903, 904]
    assert len(ids) == 2 + 5 + len(toks)


def test_pooling_con_piu_finestre_usa_la_posizione_giusta(tmp_path):
    testo = " ".join(f"w{k}" for k in range(120))
    corpus = corpus_di(tmp_path, {"a": testo})
    pezzi = pezzi_a_gruppi(corpus, 5)
    m = ModelloFinto()
    mat, pz = LC.index_document(
        0, corpus, m, TokFinto(), pezzi=pezzi, max_token=40, sovrapposizione=8
    )
    assert len(m.forward) > 3
    assert all(len(ids) <= 40 for ids, _ in m.forward)
    toks = token_parole(testo)
    for p, (_, a, b) in enumerate(pz):
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        exp = atteso_da_token(m, toks, cs, ce)
        np.testing.assert_allclose(mat[p], exp, atol=1e-6)


def test_documento_lungo_con_il_massimo_reale_di_8192(tmp_path):
    testo = " ".join(f"parola{k % 997}" for k in range(20000))
    corpus = corpus_di(tmp_path, {"lungo": testo})
    pezzi = pezzi_a_gruppi(corpus, 12)
    m = ModelloFinto(dim=8, speciali=frozenset({0, 2, *range(900, 1000)}))
    mat, pz = LC.index_document(0, corpus, m, TokFinto(), pezzi=pezzi)
    assert len(m.forward) == 3
    assert all(len(ids) <= 8192 for ids, _ in m.forward)
    assert all(ids[0] == 0 and ids[-1] == 2 for ids, _ in m.forward)
    assert all(task == "retrieval.passage" for _, task in m.forward)
    # oracolo su un pezzo ogni 37 (il corpo e' lungo): ogni pezzo sta intero in una finestra
    toks = token_parole(testo)
    for p in range(0, len(pz), 37):
        _, a, b = pz[p]
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        np.testing.assert_allclose(mat[p], atteso_da_token(m, toks, cs, ce), atol=1e-6)


# ---------------------------------------------------------------------------
# pezzi senza token jina, classifica, query
# ---------------------------------------------------------------------------


def test_pezzo_senza_token_e_riga_zero_mai_restituita(tmp_path):
    testo = "uno   due"
    corpus = corpus_da_offset(tmp_path, {"d": testo}, [[(0, 3), (3, 6), (6, 9)]])
    pezzi = [(0, 0, 1), (0, 1, 2), (0, 2, 3)]  # il secondo copre solo spazi
    m = ModelloFinto()
    mat, pz = LC.index_document(0, corpus, m, TokFinto(), pezzi=pezzi)
    assert np.all(mat[1] == 0)
    np.testing.assert_allclose(np.linalg.norm(mat[[0, 2]], axis=1), 1.0, atol=1e-6)
    out = LC.classifica(np.ones(DIM, dtype=np.float32), mat, pz)
    assert {(d, a, b) for d, a, b, _ in out} == {(0, 0, 1), (0, 2, 3)}
    # documento senza pezzi: nessun forward
    mat0, pz0 = LC.index_document(0, corpus, m, TokFinto(), pezzi=[])
    assert mat0.shape == (0, DIM) and pz0 == []


def test_classifica_esclude_zero_ordina_e_tiene_i_negativi():
    matrice = np.array([[1, 0], [0, 0], [-1, 0], [0.6, 0.8], [1, 0]], dtype=np.float32)
    pezzi = [(0, 0, 3), (0, 3, 6), (1, 0, 3), (1, 3, 6), (1, 6, 9)]
    out = LC.classifica(np.array([1, 0], dtype=np.float32), matrice, pezzi, top_k=10)
    # riga 1 (zero) mai restituita; coseno -1 ancora dentro; a parita' vince l'indice minore
    assert [x[:3] for x in out] == [(0, 0, 3), (1, 6, 9), (1, 3, 6), (1, 0, 3)]
    assert all(x[:3] != (0, 3, 6) for x in out)
    assert LC.classifica(np.array([1, 0]), matrice, pezzi, top_k=2)[1][:3] == (1, 6, 9)
    assert LC.classifica(np.array([1, 0]), np.zeros((0, 2)), []) == []


def test_embedda_query_usa_encode_senza_aggiungere_prefisso(tmp_path):
    m = ModelloFinto()
    v = LC.embedda_query(["codice ZEBRA-42", "pianeta"], m, TokFinto())
    assert m.encode_chiamate == [(["codice ZEBRA-42", "pianeta"], "retrieval.query")]
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_tokenizzazione_separa_prefisso_e_testo():
    dt = LC.tokenizza_documento_jina(TokFinto(), PREFISSO, TESTO_B)
    parole = [m.group() for m in re.finditer(r"\S+", TESTO_B)]
    assert dt.prefisso == [900, 901, 902, 903, 904]
    assert dt.testo_ids == [id_parola(p) for p in parole]
    assert [TESTO_B[s:e] for s, e in zip(dt.ts, dt.te, strict=True)] == parole
    assert dt.cls == 0 and dt.sep == 2


# ---------------------------------------------------------------------------
# (d) offset Qwen -> caratteri -> token jina su testo reale (accenti, a capo)
# ---------------------------------------------------------------------------

TESTO_ACCENTI = "Città e perché: n° 3 €, «fine».\n\nNuova riga — ‘virgolette’ e Ångström.\n"


@pytest.fixture(scope="module")
def qwen_tok():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    except (OSError, ValueError, ImportError) as e:
        pytest.skip(f"tokenizer Qwen non in cache locale: {e}")


@pytest.fixture(params=["jina_reale", "finto"])
def tok_jina(request):
    if request.param == "finto":
        return TokFinto()
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            "jinaai/jina-embeddings-v3", trust_remote_code=True, local_files_only=True
        )
    except (OSError, ValueError, ImportError) as e:
        pytest.skip(f"tokenizer jina non in cache locale: {e}")


def test_offset_qwen_jina_allineati_su_testo_reale(qwen_tok, tok_jina, tmp_path):
    # Il fixture doc6k non e' allineato al Qwen attuale (7484 token contro 7421 dichiarati, e
    # gli span dei blocchi includono caratteri vicini): qui si usano solo testo e offset Qwen.
    d = json.loads((FIXTURE / "doc6k.json").read_text(encoding="utf-8"))
    testo = d["testo"] + "\n" + TESTO_ACCENTI
    ids_q, off_q = D.tokenizza_documento(qwen_tok, testo)
    corpus = corpus_da_offset(tmp_path, {"doc6k": testo}, [off_q])
    pezzi = pezzi_a_gruppi(corpus, 96)  # gruppi di 96 token Qwen, come i blocchi di E
    real = not isinstance(tok_jina, TokFinto)
    modello = ModelloFinto(speciali=frozenset({0, 2}) if real else SPECIALI_FINTI)

    dt = LC.tokenizza_documento_jina(tok_jina, PREFISSO, testo)
    # riferimento indipendente: offset grezzi, spazi tolti, relativi al testo
    lp = len(PREFISSO)
    enc = tok_jina(PREFISSO + testo, return_offsets_mapping=True, add_special_tokens=True)
    rif_ts, rif_te, rif_ids = [], [], []
    for i in range(1, len(enc["input_ids"]) - 1):
        s, e = (int(x) for x in enc["offset_mapping"][i])
        if s < lp:  # token del prefisso
            continue
        while s < e and (PREFISSO + testo)[s].isspace():
            s += 1
        while e > s and (PREFISSO + testo)[e - 1].isspace():
            e -= 1
        rif_ts.append(s - lp)
        rif_te.append(max(e, s) - lp)
        rif_ids.append(int(enc["input_ids"][i]))
    assert list(dt.ts) == rif_ts and list(dt.te) == rif_te
    assert dt.testo_ids == rif_ids

    ts, te = np.asarray(rif_ts), np.asarray(rif_te)
    non_spazio = np.array([not c.isspace() for c in testo])
    persi = 0
    token_per_pezzo = []
    for _, a, b in pezzi:
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        dentro = [j for j in range(len(ts)) if cs <= ts[j] and te[j] <= ce and te[j] > ts[j]]
        token_per_pezzo.append(dentro)
        # ogni carattere non-spazio del pezzo non coperto da token dentro deve stare in un
        # token che attraversa il bordo (containment: il token non entra in nessuno dei due)
        coperto = np.zeros(len(testo), dtype=bool)
        for j in dentro:
            coperto[ts[j] : te[j]] = True
        for p in range(cs, ce):
            if non_spazio[p] and not coperto[p]:
                persi += 1
                assert any(ts[j] <= p < te[j] and j not in dentro for j in range(len(ts))), (
                    f"carattere {p} perso senza token di confine"
                )
    assert persi < len(pezzi) * 4  # poche perdite, solo ai bordi

    mat, pz = LC.index_document(
        0, corpus, modello, tok_jina, pezzi=pezzi, max_token=512, sovrapposizione=192
    )
    assert len(modello.forward) > 5
    assert all(len(ids) <= 512 for ids, _ in modello.forward)
    assert all(ids[1 : 1 + len(dt.prefisso)] == dt.prefisso for ids, _ in modello.forward)
    for p, dentro in enumerate(token_per_pezzo):
        if not dentro:
            assert np.all(mat[p] == 0)
            continue
        exp = atteso_da_token(
            modello,
            [(rif_ts[j], rif_te[j], rif_ids[j]) for j in range(len(rif_ts))],
            *_span_caratteri(corpus, pezzi[p]),
        )
        np.testing.assert_allclose(mat[p], exp, atol=1e-5)


def _span_caratteri(corpus, pezzo):
    _, a, b = pezzo
    return int(corpus.offsets[0][a, 0]), int(corpus.offsets[0][b - 1, 1])


# ---------------------------------------------------------------------------
# (e) cache
# ---------------------------------------------------------------------------


def test_cache_non_ricalcola_e_chiave_locale(tmp_path):
    testi = {"a": TESTO_A, "b": TESTO_B}
    corpus = corpus_di(tmp_path, testi)
    pezzi = pezzi_a_gruppi(corpus, 4)
    cache = tmp_path / "cache"
    m = ModelloFinto(dim=64)
    mat1, p1 = LC.index_document(0, corpus, m, TokFinto(), pezzi=pezzi, cache_dir=cache)
    fwd = len(m.forward)
    assert fwd >= 1 and len(list(cache.glob("*.npz"))) == 1
    mat2, p2 = LC.index_document(0, corpus, m, TokFinto(), pezzi=pezzi, cache_dir=cache)
    assert len(m.forward) == fwd  # dalla cache, nessun forward
    np.testing.assert_array_equal(mat1, mat2)
    assert p1 == p2

    # un documento in piu' davanti: indici globali diversi, span locali uguali -> stessa chiave
    corpus2 = corpus_di(tmp_path, {"zero": "uno due tre", **testi})
    pezzi2 = pezzi_a_gruppi(corpus2, 4)
    mat3, p3 = LC.index_document(1, corpus2, m, TokFinto(), pezzi=pezzi2, cache_dir=cache)
    assert len(m.forward) == fwd
    np.testing.assert_array_equal(mat1, mat3)
    assert p3 == [p for p in pezzi2 if p[0] == 1]

    # parametri diversi: chiave nuova, ricalcolo
    LC.index_document(0, corpus, m, TokFinto(), pezzi=pezzi, cache_dir=cache, sovrapposizione=512)
    assert len(m.forward) > fwd
    assert len(list(cache.glob("*.npz"))) == 2

    # testo diverso: chiave nuova
    corpus_c = corpus_di(tmp_path, {"a": TESTO_A + " Altro."})
    fwd2 = len(m.forward)
    pezzi_c = pezzi_a_gruppi(corpus_c, 4)
    LC.index_document(0, corpus_c, m, TokFinto(), pezzi=pezzi_c, cache_dir=cache)
    assert len(m.forward) > fwd2


# ---------------------------------------------------------------------------
# (f) righe di metriche
# ---------------------------------------------------------------------------


def test_valuta_righe_formato_e_recupero(tmp_path):
    testi = {
        "d1": "Il pluto è un pianeta nano del sistema solare. Fu scoperto nel 1930.",
        "d2": "La tabella mostra i ricavi del 2019 e il codice ZEBRA-42 per il fornitore.",
    }
    corpus = corpus_di(tmp_path, testi)
    pezzi = pezzi_a_gruppi(corpus, 6)
    i2 = testi["d2"].index("ZEBRA-42")
    i1 = testi["d1"].index("pianeta")
    domande = [
        {
            "qid": "q1",
            "doc_id": "d2",
            "question": "codice ZEBRA-42",
            "type": "puntuale",
            "lingua": "it",
            "answer_char_spans": [[i2, i2 + len("ZEBRA-42")]],
        },
        {
            "qid": "q2",
            "doc_id": "d1",
            "question": "pianeta nano",
            "type": "puntuale",
            "lingua": "it",
            "answer_char_spans": [[i1, i1 + len("pianeta nano")]],
        },
    ]
    righe = LC.valuta_late_chunking(
        corpus, domande, "late_chunking", modello=ModelloFinto(), tokenizer=TokFinto(), pezzi=pezzi
    )
    assert [r["qid"] for r in righe] == ["q1", "q2"]
    assert all(r["sistema"] == "late_chunking" for r in righe)
    budgets = [1024, 2048, 4096, 8192, 12288]
    chiavi_attese = (
        set(E._base(domande[0], "x"))
        | set(E._riga_metriche([], corpus, domande[0], budgets, 2048))
        | {"latenza_ms"}
    )
    assert set(righe[0]) - {"secondi_indice_corpus"} == chiavi_attese
    assert "secondi_indice_corpus" in righe[0] and "secondi_indice_corpus" not in righe[1]
    for nome in ("1K", "2K", "4K", "8K", "12K"):
        assert f"recall@{nome}" in righe[0]
    assert all(r["recall"] == 1.0 and r["rango_oro"] == 1 for r in righe)
    assert all(0.0 <= r["copertura"] <= 1.0 and r["latenza_ms"] >= 0 for r in righe)
    assert all(r["n_finestre"] <= LC.TOP_K for r in righe)


# ---------------------------------------------------------------------------
# caricamento in cascata (finti: nessun modello vero, nessuna GPU, nessuna rete)
# ---------------------------------------------------------------------------


class _ModelloCaricatoFinto:
    """Modello caricato finto: la dtype dei parametri e' quella del caricamento simulato."""

    def __init__(self, dtype):
        import torch

        self._p = torch.zeros(2, dtype=dtype)
        self.config = SimpleNamespace(hidden_size=8, _commit_hash="rev-finta")
        self._task_instructions = {LC.TASK_PASSAGE: PREFISSO}
        self._adaptation_map = {LC.TASK_PASSAGE: 1}
        self.eventi: list[str] = []

    def to(self, device):
        self.eventi.append(f"to:{device}")
        return self

    def eval(self):
        self.eventi.append("eval")
        return self

    def half(self):
        self.eventi.append("half")
        self._p = self._p.half()
        return self

    def float(self):
        self.eventi.append("float")
        self._p = self._p.float()
        return self

    def parameters(self):
        return [self._p]


class _AutoModelFinto:
    """``from_pretrained`` finto: solleva TypeError finche' ``fallisce(kwargs)`` e' vera."""

    def __init__(self, fallisce, dtype_caricato):
        self.fallisce = fallisce
        self.dtype_caricato = dtype_caricato
        self.chiamate: list[dict] = []
        self.ultimo: _ModelloCaricatoFinto | None = None

    def from_pretrained(self, nome, **kwargs):
        assert nome == LC.MODELLO
        self.chiamate.append(kwargs)
        if self.fallisce(kwargs):
            raise TypeError("attribute name must be string, not 'torch.dtype'")
        self.ultimo = _ModelloCaricatoFinto(self.dtype_caricato)
        return self.ultimo


class _AutoTokenizerFinto:
    @staticmethod
    def from_pretrained(nome, **kwargs):
        assert nome == LC.MODELLO and kwargs.get("local_files_only") is True
        return "tokenizer-finto"


def _monta_caricamento(monkeypatch, auto_model):
    import transformers

    monkeypatch.setattr(transformers, "AutoModel", auto_model)
    monkeypatch.setattr(transformers, "AutoTokenizer", _AutoTokenizerFinto)


def test_cascata_dtype_passa_alla_variante_stringa(monkeypatch):
    import torch

    # come nel remote code: l'oggetto torch.dtype in "dtype" fallisce, la stringa va
    auto = _AutoModelFinto(lambda kw: "dtype" in kw, torch.float32)
    _monta_caricamento(monkeypatch, auto)
    jm, tok = LC.carica_jina("cpu")
    assert tok == "tokenizer-finto"
    assert [sorted(kw) for kw in auto.chiamate] == [
        ["dtype", "local_files_only", "trust_remote_code"],
        ["local_files_only", "torch_dtype", "trust_remote_code"],
    ]
    assert auto.chiamate[1]["torch_dtype"] == "float32"
    assert all(kw["trust_remote_code"] is True for kw in auto.chiamate)
    assert jm.dtype_caricamento == "torch_dtype='float32'"
    assert len(jm.errori_caricamento) == 1
    assert jm.errori_caricamento[0].startswith("dtype=float32: TypeError")
    # gia' fp32 su cpu: nessun cast; un solo to e un solo eval
    assert auto.ultimo.eventi == ["to:cpu", "eval"]
    assert jm.prefisso_passage == PREFISSO and jm.dimensione == 8
    assert jm.revisione == "rev-finta"


def test_cascata_allinea_la_dtype_se_il_caricamento_e_fp16_su_cpu(monkeypatch):
    import torch

    # le prime tre varianti falliscono (anche con ValueError), l'ultima ({}) carica in fp16
    def fallisce(kw):
        return "dtype" in kw or "torch_dtype" in kw  # le varianti con dtype esplicita

    auto = _AutoModelFinto(fallisce, torch.float16)
    _monta_caricamento(monkeypatch, auto)
    jm, _ = LC.carica_jina("cpu")
    assert jm.dtype_caricamento == "default"
    assert len(auto.chiamate) == 4 and auto.chiamate[-1] == {
        "trust_remote_code": True,
        "local_files_only": True,
    }
    assert len(jm.errori_caricamento) == 3
    assert auto.ultimo.eventi == ["to:cpu", "float", "eval"]
    assert auto.ultimo._p.dtype == torch.float32


def test_cascata_senza_variante_valida_solleva(monkeypatch):
    import torch

    _monta_caricamento(monkeypatch, _AutoModelFinto(lambda kw: True, torch.float32))
    with pytest.raises(RuntimeError, match="nessuna variante di caricamento"):
        LC.carica_jina("cpu")


def test_allinea_dtype_su_cuda_porta_a_fp16_senza_toccare_la_gpu():
    import torch

    # oggetti finti: il flag cuda decide solo quale cast chiamare, nessun tensore va su GPU
    fp32 = _ModelloCaricatoFinto(torch.float32)
    LC._allinea_dtype(fp32, cuda=True)
    assert fp32.eventi == ["half"]
    fp16 = _ModelloCaricatoFinto(torch.float16)
    LC._allinea_dtype(fp16, cuda=True)
    assert fp16.eventi == []
