"""ar.train.eval_rapida e ar.train.hidden: smoothing, picchi, budget, copertura, BM25, run."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ar.eval.bootstrap import decide, paired_bootstrap  # noqa: E402
from ar.train import data as D  # noqa: E402
from ar.train import eval_rapida as E  # noqa: E402
from ar.train import hidden as H  # noqa: E402


class TokFinto:
    name_or_path = "finto"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, testo, add_special_tokens=False, return_offsets_mapping=False):
        pezzi = list(self._RE.finditer(testo))
        out = {"input_ids": [(hash(m.group()) % 997) for m in pezzi]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pezzi]
        return out


class FakeHead(torch.nn.Module):
    """Stessa interfaccia della IndexerHead (keys, queries, score); proiezione identita'."""

    def __init__(self, d: int, segno: float = 1.0):
        super().__init__()
        self.Wk = torch.nn.Parameter(torch.eye(d), requires_grad=False)
        self.Wq = torch.nn.Parameter(torch.eye(d), requires_grad=False)
        self.segno = segno

    def keys(self, h):
        return h @ self.Wk

    def queries(self, h):
        return (h @ self.Wq)[:, None, :], torch.full((h.shape[0], 1), self.segno)

    def score(self, q, w, k):
        s = torch.einsum("tjd,sd->tjs", q, k).relu()
        return (w[:, :, None] * s).sum((0, 1))


def test_token_caratteri_e_tutti_gli_span():
    from types import SimpleNamespace

    corpus = SimpleNamespace(
        doc_ids=["doc"], limiti=np.array([0, 4]),
        offsets=[np.array([[0, 10], [10, 11], [11, 12], [12, 13]], dtype=np.int32)],
    )
    q = {"doc_id": "doc", "answer_char_spans": [[0, 12], [12, 13]]}
    r = E._riga_metriche([(0, 0, 1)], corpus, q, [2], 2)
    assert r["recall@2"] == 1
    assert r["recall_token_primo@2"] == 0
    r = E._riga_metriche([(0, 0, 2)], corpus, q, [2], 2)
    assert r["recall_token_primo@2"] == 1
    assert r["recall_token_ogni_span@2"] == 0


def test_copertura_non_duplica_un_carattere_condiviso_da_due_token():
    from types import SimpleNamespace

    corpus = SimpleNamespace(limiti=[0, 2], offsets=[np.array([[0, 1], [0, 1]])])
    intervalli = [(0, 0, 1), (0, 1, 2)]
    assert E.copertura_oro(intervalli, corpus, 0, [(0, 1)]) == 1.0


# ---------------------------------------------------------------------------
# piano delle finestre di hidden_dev
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 99, 100, 101, 250, 1000])
def test_piano_finestre_senza_buchi_ne_duplicati(n):
    piano = H.piano_finestre(n, 100, 20)
    tenuti = np.zeros(n, int)
    for inizio, fine, tieni in piano:
        assert 0 <= inizio <= tieni <= fine <= n and fine - inizio <= 100
        tenuti[tieni:fine] += 1
    assert (tenuti == 1).all()
    if n <= 100:
        assert piano == [(0, n, 0)]
    else:  # le finestre si sovrappongono di 20 token e la parte tenuta e' solo quella nuova
        assert all(piano[i + 1][0] == piano[i][1] - 20 for i in range(len(piano) - 1))
    assert H.piano_finestre(0, 100, 20) == []
    with pytest.raises(ValueError):
        H.piano_finestre(10, 20, 20)


def test_bit_bf16_andata_e_ritorno(tmp_path):
    x = torch.randn(7, 16).bfloat16()
    bit = H.da_torch_bf16(x)
    assert bit.dtype == np.uint16
    H.scrivi_npy_atomico(tmp_path / "a.npy", bit)
    y = H.a_torch_bf16(H.leggi_hidden(tmp_path, "a"))
    assert y.dtype == torch.bfloat16 and torch.equal(x, y)


# ---------------------------------------------------------------------------
# smoothing, picchi, budget
# ---------------------------------------------------------------------------


def _smussa_riferimento(x, validi, limiti, larghezza):
    r = larghezza // 2
    out = np.full(len(x), -np.inf)
    for d in range(len(limiti) - 1):
        s, e = limiti[d], limiti[d + 1]
        for i in range(s, e):
            if not validi[i]:
                continue
            a, b = max(i - r, s), min(i + larghezza - 1 - r, e - 1)
            v = [x[j] for j in range(a, b + 1) if validi[j]]
            out[i] = np.mean(v)
    return out


@pytest.mark.parametrize("larghezza", [1, 5, 15])
def test_smussa_contro_riferimento_semplice(larghezza):
    rng = np.random.default_rng(0)
    limiti = np.array([0, 40, 41, 100])
    x = rng.normal(size=100).astype(np.float32)
    validi = rng.random(100) > 0.2
    lo, hi = E.indici_smoothing(limiti, larghezza, "cpu")
    sm = E.smussa(torch.from_numpy(x), torch.from_numpy(validi), lo, hi).numpy()
    ref = _smussa_riferimento(x, validi, limiti, larghezza)
    assert np.array_equal(np.isinf(sm), np.isinf(ref))
    assert np.allclose(sm[~np.isinf(sm)], ref[~np.isinf(ref)], atol=1e-5)


def test_smussa_non_attraversa_i_documenti_e_scarta_gli_esclusi():
    limiti = np.array([0, 10, 20])
    x = torch.cat([torch.zeros(10), torch.full((10,), 100.0)])
    validi = torch.ones(20, dtype=torch.bool)
    validi[3] = False
    lo, hi = E.indici_smoothing(limiti, 15, "cpu")
    sm = E.smussa(x, validi, lo, hi)
    assert torch.all(sm[:10][validi[:10]] == 0)  # il documento a 100 non "sporca" il primo
    assert torch.all(sm[10:] == 100)
    assert sm[3] == -math.inf


def test_scegli_finestre_nms_bordi_e_documenti_corti():
    limiti = np.array([0, 300, 310, 600])
    sm = torch.zeros(600)
    sm[100] = 5.0
    sm[130] = 4.9  # a distanza < 96 dal primo: soppresso
    sm[250] = 4.0
    sm[2] = 3.0  # vicino al bordo: la finestra si sposta dentro il documento
    sm[305] = 2.0  # documento da 10 token: tutto il documento
    sm[590] = 1.0
    fin = E.scegli_finestre(sm, limiti, 96, 10)
    posti = [(d, a, b) for d, a, b, _ in fin[:5]]
    assert posti[0] == (0, 52, 148) and posti[1] == (0, 202, 298)
    assert [v for *_, v in fin[:3]] == [5.0, 4.0, 3.0]
    assert (0, 0, 96) in posti  # picco a 2 -> finestra [0, 96)
    assert (1, 300, 310) in posti
    assert all(b - a <= 96 for _, a, b, _ in fin)
    # il picco a 130 (a 30 token dal primo) e' soppresso: nessun'altra finestra attorno a lui
    assert not any(d == 0 and 130 - 20 < (a + b) // 2 < 130 + 20 for d, a, b, _ in fin)
    # tutti -inf: nessuna finestra
    assert E.scegli_finestre(torch.full((600,), -math.inf), limiti, 96, 5) == []


def test_applica_budget_sovrapposizioni_e_troncamento():
    # due finestre sovrapposte: i token in comune si contano una volta
    iv = E.applica_budget([(0, 0, 100, 1.0), (0, 50, 150, 0.9)], budget=1000)
    assert sum(b - a for _, a, b in iv) == 150
    # troncamento all'ultima unita': 100 + 20
    iv = E.applica_budget([(0, 0, 100, 1.0), (0, 500, 600, 0.9), (1, 0, 100, 0.8)], budget=120)
    assert sum(b - a for _, a, b in iv) == 120
    assert iv[0] == (0, 0, 100) and iv[1] == (0, 540, 560)  # l'unita' troncata resta centrata
    assert E.applica_budget([], 10) == []
    # budget esatto: niente finestra in piu'
    iv = E.applica_budget([(0, 0, 100, 1.0), (0, 200, 300, 0.9)], budget=100)
    assert iv == [(0, 0, 100)]


def _corpus_a_mano(offsets_per_doc):
    limiti = np.cumsum([0] + [len(o) for o in offsets_per_doc]).astype(np.int64)
    return E.CorpusDev(
        hidden_dir=None,
        doc_ids=[f"d{i}" for i in range(len(offsets_per_doc))],
        limiti=limiti,
        offsets=offsets_per_doc,
        esclusi=np.zeros(int(limiti[-1]), bool),
        testi={},
    )


def test_copertura_in_caratteri():
    off = np.array([(i * 10, i * 10 + 10) for i in range(50)], dtype=np.int32)  # 10 car/token
    c = _corpus_a_mano([off, off])
    gold = [(100, 200)]  # token 10..19 del documento 0
    assert E.copertura_oro([(0, 10, 20)], c, 0, gold) == 1.0
    assert E.copertura_oro([(0, 10, 15)], c, 0, gold) == 0.5
    assert E.copertura_oro([(0, 12, 14), (0, 15, 17)], c, 0, gold) == 0.4
    assert E.copertura_oro([(1, 60, 70)], c, 0, gold) == 0.0  # finestra di un altro documento
    # secondo documento: i token sono globali (offset 50)
    assert E.copertura_oro([(1, 60, 70)], c, 1, gold) == 1.0
    # span multipli (intestazione): copertura sul totale dei caratteri
    assert E.copertura_oro([(0, 10, 20)], c, 0, [(100, 200), (0, 100)]) == 0.5


# ---------------------------------------------------------------------------
# mini corpus: un punteggio perfetto da recall 1
# ---------------------------------------------------------------------------


def _testo(n_par: int, seed: int):
    rng = np.random.default_rng(seed)
    parti, pars, pos = [], [], 0
    for i in range(n_par):
        if i % 10 == 0:
            m = f"[[pagina {i // 10 + 1}]]\n"
            parti.append(m)
            pos += len(m)
        p = " ".join(f"par{seed}x{i}x{int(x)}" for x in rng.integers(0, 30, 40))
        pars.append((pos, pos + len(p), p))
        parti.append(p + "\n\n")
        pos += len(p) + 2
    return "".join(parti), pars


@pytest.fixture()
def mini(tmp_path):
    """3 documenti da ~1.800 token, 6 domande (2 per documento), hidden one-hot sull'oro."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    est, hid = tmp_path / "extracted", tmp_path / "hidden"
    hid.mkdir()
    tok = TokFinto()
    domande, gold_per_doc = [], {}
    d_feat = 7  # 6 domande + 1 libera
    k = 0
    for di in range(3):
        nome = f"doc{di}"
        testo, pars = _testo(45, seed=di)
        (est / nome).mkdir(parents=True)
        (est / nome / "text.txt").write_bytes(testo.replace("\n", "\r\n").encode())
        ids, off = D.tokenizza_documento(tok, testo)
        h = np.zeros((len(ids), d_feat), dtype=np.float32)
        golds = []
        for j, ip in enumerate((12, 31)):
            a, b, p = pars[ip]
            parole = p.split(" ")
            ris = " ".join(parole[5:11])
            ca = a + p.index(ris)
            sp = [[ca, ca + len(ris)]]
            tipo = "puntuale"
            if j == 1:  # tabella: l'intestazione e' un secondo span, lontano
                sp.append([pars[ip - 5][0], pars[ip - 5][0] + 10])
                tipo = "tabella"
            s0, s1 = D.span_in_token(off, *sp[0])
            h[s0:s1, k] = 1.0
            domande.append(
                {
                    "qid": f"q{k}",
                    "doc_id": nome,
                    "type": tipo,
                    "lingua": "it" if k % 2 == 0 else "en",
                    "question": ris,
                    "answer_char_spans": sp,
                    "answer_text": ris,
                    "header_text": None,
                }
            )
            golds.append((s0, s1))
            k += 1
        gold_per_doc[nome] = golds
        H.scrivi_npy_atomico(hid / f"{nome}.npy", H.da_torch_bf16(torch.from_numpy(h).bfloat16()))
        H.scrivi_npy_atomico(hid / f"{nome}.offsets.npy", off.astype(np.int32))
        # blocks.parquet: un blocco per paragrafo + una figura senza testo
        cs = [a for a, _, _ in pars] + [-1]
        ce = [b for _, b, _ in pars] + [-1]
        pq.write_table(pa.table({"char_start": cs, "char_end": ce}), est / nome / "blocks.parquet")
    hq = {}
    for i, q in enumerate(domande):
        v = torch.zeros(5, d_feat)
        v[:, i] = 1.0  # tutti i token della domanda puntano alla feature della domanda
        v[0, :] = 0.0
        v[0, (i + 1) % 6] = 1.0  # il token del template NON deve influire
        hq[q["qid"]] = (v.bfloat16(), 1)
    return est, hid, domande, hq


KW = dict(budget=64, smoothing=5, finestra=32, budget_extra=(32, 128), device="cpu")


def test_punteggio_perfetto_da_recall_1(mini):
    est, hid, domande, hq = mini
    righe = E.valuta(FakeHead(7), hid, domande, hidden_domande=hq, estrazioni=est, **KW)
    assert len(righe) == 6
    assert all(r["recall"] == 1.0 and r["copertura"] == 1.0 for r in righe)
    assert all(r["rango_oro"] == 1 for r in righe)
    assert {r["sistema"] for r in righe} == {"head"}
    # nel budget da 64 token: due finestre da 32; il budget da 32: una sola
    assert all(r["recall@32"] == 1.0 and r["n_token_restituiti"] == 64 for r in righe)
    # la copertura con l'intestazione (secondo span) conta solo le tabelle e resta < 1
    tab = [r for r in righe if r["type"] == "tabella"]
    assert all(r["copertura_con_header"] < 1.0 for r in tab)
    assert all(r["copertura_con_header"] == 1.0 for r in righe if r["type"] == "puntuale")


def test_punteggio_invertito_da_recall_0_e_il_template_non_conta(mini):
    est, hid, domande, hq = mini
    righe = E.valuta(FakeHead(7, segno=-1.0), hid, domande, hidden_domande=hq, estrazioni=est, **KW)
    assert all(r["recall"] == 0.0 for r in righe)
    # il template di q0 punta alla feature 1 (gold di q1): se contasse, q0 troverebbe l'oro di q1
    r0 = E.valuta(FakeHead(7), hid, domande[:1], hidden_domande=hq, estrazioni=est, **KW)[0]
    assert r0["copertura"] == 1.0


def test_testa_casuale_riproducibile_e_diversa(mini):
    est, hid, domande, hq = mini
    h = FakeHead(7)
    a, b, c = E.testa_casuale(h, 0), E.testa_casuale(h, 0), E.testa_casuale(h, 1)
    assert torch.equal(a.Wk, b.Wk) and torch.equal(a.Wq, b.Wq)
    assert not torch.equal(a.Wk, c.Wk) and not torch.equal(a.Wk, h.Wk)
    assert not torch.equal(a.Wk, a.Wq)  # query e key riestratte in modo indipendente
    assert torch.equal(h.Wk, torch.eye(7))  # la head originale non si tocca
    righe = E.valuta(a, hid, domande, hidden_domande=hq, estrazioni=est, **KW)
    assert np.mean([r["recall"] for r in righe]) < 1.0


def test_budget_piu_piccolo_non_aumenta_la_recall(mini):
    est, hid, domande, hq = mini
    righe = E.valuta(
        E.testa_casuale(FakeHead(7), 3), hid, domande, hidden_domande=hq, estrazioni=est, **KW
    )
    for r in righe:
        assert r["copertura@32"] <= r["copertura"] <= r["copertura@128"] + 1e-9


def test_domande_di_documenti_assenti(mini):
    est, hid, domande, hq = mini
    corpus = E.CorpusDev.carica(hid, ["doc0"], est)
    with pytest.raises(KeyError):
        E.valuta(FakeHead(7), hid, domande, hidden_domande=hq, corpus=corpus, estrazioni=est, **KW)


def test_corpus_controlla_il_manifest(mini):
    est, hid, domande, _ = mini
    H.scrivi_manifest(hid, {"documenti": {"doc0": {"sha256_testo": "x", "n_token": 1}}})
    with pytest.raises(ValueError, match="e' cambiato"):
        E.CorpusDev.carica(hid, ["doc0"], est)


# ---------------------------------------------------------------------------
# BM25 sui blocchi
# ---------------------------------------------------------------------------


def test_pezzi_dei_blocchi_tagliati_a_96(mini):
    est, hid, domande, hq = mini
    corpus = E.CorpusDev.carica(hid, ["doc0", "doc1"], est)
    pezzi = E.pezzi_dei_blocchi(corpus, est, 96)
    # paragrafi da ~40 token: nessun taglio; la figura senza testo e' saltata
    assert all(b - a <= 96 for _, a, b in pezzi) and len(pezzi) >= 90
    pezzi_20 = E.pezzi_dei_blocchi(corpus, est, 20)
    assert len(pezzi_20) > len(pezzi) and all(b - a <= 20 for _, a, b in pezzi_20)
    # i pezzi di un blocco tagliato sono contigui e coprono tutti i suoi token
    per_doc = [(a, b) for d, a, b in pezzi_20 if d == 0]
    assert all(per_doc[i][1] <= per_doc[i + 1][0] for i in range(len(per_doc) - 1))


def test_bm25_trova_il_paragrafo_giusto(mini):
    est, hid, domande, hq = mini
    corpus = E.CorpusDev.carica(hid, sorted({q["doc_id"] for q in domande}), est)
    righe = E.valuta_bm25(corpus, domande, estrazioni=est, budget=64, budget_extra=(32, 128))
    assert len(righe) == 6 and {r["sistema"] for r in righe} == {"bm25_blocchi"}
    assert all(r["recall"] == 1.0 for r in righe)
    assert all(r["rango_oro"] == 1 for r in righe)


# ---------------------------------------------------------------------------
# riepilogo, bootstrap, record
# ---------------------------------------------------------------------------


def test_bootstrap_appaiato_e_decide():
    a = np.array([1, 1, 1, 1, 0, 1, 1, 1] * 40, float)
    b = np.zeros_like(a)
    r = paired_bootstrap(a, b, n=2000, seed=1)
    assert r.lo > 0 and r.lo <= r.mean <= r.hi and decide(r, 0.03) == "batte"
    assert decide(paired_bootstrap(b, a, n=2000), 0.03) == "perde"
    r0 = paired_bootstrap(a, a, n=500)
    assert (r0.mean, r0.lo, r0.hi) == (0.0, 0.0, 0.0) and decide(r0, 0.03) == "pareggio"
    rumore = np.random.default_rng(0).normal(0, 1, 20)
    assert decide(paired_bootstrap(rumore, np.zeros(20), n=1000), 0.03) == "inconclusivo"
    assert paired_bootstrap(a, b, n=300, seed=3) == paired_bootstrap(a, b, n=300, seed=3)
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:-1])


def test_valuta_checkpoint_scrive_il_record(mini, tmp_path):
    est, hid, domande, hq = mini
    out = E.valuta_checkpoint(
        FakeHead(7),
        hid,
        domande,
        "prova",
        hidden_domande=hq,
        estrazioni=est,
        runs_dir=tmp_path / "runs",
        giorno="2026-11-25",
        **{k: v for k, v in KW.items() if k in ("budget", "smoothing", "finestra", "device")},
    )
    cart = out["cartella"]
    assert cart.name == "2026-11-25-prova"
    for f in ("config.yaml", "meta.json", "per_question.jsonl", "summary.json"):
        assert (cart / f).is_file()
    righe = [json.loads(r) for r in (cart / "per_question.jsonl").read_text("utf-8").splitlines()]
    assert len(righe) == 18 and {r["sistema"] for r in righe} == {"head", "casuale", "bm25_blocchi"}
    s = json.loads((cart / "summary.json").read_text("utf-8"))
    assert s["sistemi"]["head"]["recall"] == 1.0 and s["sistemi"]["head"]["n"] == 6
    assert set(s["sistemi"]["head"]["per_tipo"]) == {"puntuale", "tabella"}
    assert set(s["sistemi"]["head"]["per_lingua"]) == {"it", "en"}
    assert set(s["confronti"]) == {"head_vs_casuale", "head_vs_bm25_blocchi"}
    assert s["confronti"]["head_vs_casuale"]["recall"]["differenza"] > 0
    assert s["margine"] == 0.03


def test_confronta_richiede_le_stesse_domande():
    a = [{"qid": "1", "recall": 1.0, "copertura": 1.0}]
    b = [{"qid": "2", "recall": 1.0, "copertura": 1.0}]
    with pytest.raises(ValueError):
        E.confronta(a, b)


def test_stesso_smoothing_e_stessi_picchi_della_loss():
    """La valutazione rapida e la loss (``ar.train.losses``) usano lo stesso scorer."""
    losses = pytest.importorskip("ar.train.losses")
    rng = np.random.default_rng(1)
    n = 700
    limiti = np.array([0, 250, 260, 700])
    x = torch.from_numpy(rng.normal(size=n).astype(np.float32))
    esclusi = torch.from_numpy(rng.random(n) < 0.1)
    lo, hi = E.indici_smoothing(limiti, 15, "cpu")
    mio = E.smussa(x, ~esclusi, lo, hi)
    loro = losses.smooth_scores(x, limiti, esclusi, 15)
    assert torch.equal(torch.isinf(mio), torch.isinf(loro))
    fin = torch.isfinite(mio)
    assert torch.allclose(mio[fin], loro[fin], atol=1e-5)
    # picchi dentro un solo documento: stessi indici e stesso ordine
    d0 = slice(260, 700)
    mie = E.scegli_finestre(mio[d0], np.array([0, 440]), 96, 8)
    loro_p = losses.top_peaks(loro[d0], 8, 96)
    assert len(mie) == len(loro_p)
    for (_, a, _b, v), p in zip(mie, loro_p.tolist(), strict=True):
        assert v == pytest.approx(float(loro[d0][p]), abs=1e-5)
        assert a == min(max(p - 48, 0), 440 - 96)
