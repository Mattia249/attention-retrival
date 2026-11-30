"""ar.train.loop: mini-training CPU con backbone finto (hidden deterministici dagli id)."""

from __future__ import annotations

import json
import re
import zlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ar.indexer.head import IndexerHead  # noqa: E402
from ar.train import data as D  # noqa: E402
from ar.train import loop as LP  # noqa: E402

HIDDEN = 1024


class TokCrc:
    """Un token = spazi + parola (o a-capo); id = crc32 % 997 (deterministico tra processi)."""

    name_or_path = "crc"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, testo, add_special_tokens=False, return_offsets_mapping=False):
        pezzi = list(self._RE.finditer(testo))
        out = {"input_ids": [zlib.crc32(m.group().encode()) % 997 for m in pezzi]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pezzi]
        return out


class BackboneFinto:
    """``encode(ids) -> [1, T, 1024]`` bf16: tabella di embedding casuale fissa (nessun grad)."""

    def __init__(self):
        g = torch.Generator().manual_seed(123)
        self.emb = torch.nn.Embedding(997, HIDDEN)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(997, HIDDEN, generator=g))
        self.emb.weight.requires_grad_(False)
        self.n_encode = 0

    def encode(self, ids):
        self.n_encode += 1
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        with torch.no_grad():
            return self.emb(ids).to(torch.bfloat16)


def _paragrafo(i: int, n: int = 40) -> str:
    return " ".join(f"p{i}w{(i * 7 + k * 13) % 97}k{k}" for k in range(n))


@pytest.fixture()
def mondo(tmp_path):
    """3 documenti da 20 paragrafi; una domanda ogni due (la domanda e' il testo della risposta)."""
    est = tmp_path / "extracted"
    domande = []
    for dn in range(3):
        parti, pos, pars = [], 0, []
        for i in range(20):
            p = _paragrafo(dn * 100 + i)
            pars.append((pos, pos + len(p), p))
            parti.append(p + "\n")
            pos += len(p) + 1
        (est / f"d{dn}").mkdir(parents=True)
        (est / f"d{dn}" / "text.txt").write_text("".join(parti), "utf-8")
        for i in range(0, 20, 2):
            a, b, p = pars[i]
            parole = p.split(" ")
            ris = " ".join(parole[3:9])
            ini = a + p.index(ris)
            domande.append(
                {
                    "qid": f"d{dn}-{i}",
                    "doc_id": f"d{dn}",
                    "type": "puntuale",
                    "question": ris,
                    "answer_char_spans": [[ini, ini + len(ris)]],
                    "answer_text": ris,
                    "lingua": "it",
                    "finestra": [a, b],
                }
            )
    return est, domande


def _dataset(mondo, **kw):
    est, domande = mondo
    return D.DatasetTrain(domande, TokCrc(), token_contesto=250, seed=1, estrazioni=est, **kw)


def _head():
    torch.manual_seed(0)
    return IndexerHead(hidden=HIDDEN, n_heads=2, dim=16)


def _cfg():
    return SimpleNamespace(
        train=SimpleNamespace(epochs=2, lr=1e-3, weight_decay=0.0, seed=0, lambda_kl=1.0),
        search=SimpleNamespace(stage1=SimpleNamespace(smoothing_width=5)),
    )


def _opz(**kw):
    base = dict(
        epoche=2,
        batch_contesti=3,
        lr=1e-3,
        weight_decay=0.0,
        tau=1.0,
        smoothing=5,
        checkpoint_ogni=4,
        n_hard_same=2,
        warmup_frac=0.1,
    )
    base.update(kw)
    return LP.OpzioniTrain(**base)


def _log(cartella):
    righe = [json.loads(r) for r in (cartella / "train_log.jsonl").read_text("utf-8").splitlines()]
    return [r for r in righe if r.get("tipo") == "train"]


def _run(mondo, tmp_path, nome, **kw):
    bb = BackboneFinto()
    head = kw.pop("head", None) or _head()
    return (
        LP.train(
            _cfg(),
            _dataset(mondo),
            head,
            backbone=bb,
            nome=nome,
            runs_dir=tmp_path / "runs",
            giorno="2026-01-01",
            stampa=None,
            **kw,
        ),
        head,
        bb,
    )


# ---------------------------------------------------------------------------------------------


def test_lr_warmup_e_decadimento():
    v = [LP.lr_al_passo(p, 100, 1.0, 0.1, 0.1) for p in range(100)]
    assert v[0] == pytest.approx(0.1) and v[9] == pytest.approx(1.0)
    assert all(a >= b - 1e-12 for a, b in zip(v[9:], v[10:], strict=False))
    assert v[-1] == pytest.approx(0.1, abs=0.02)
    assert LP.lr_al_passo(0, 10, 1.0, 0.0, 0.5) == pytest.approx(1.0)


def test_la_loss_scende_e_i_gradienti_sono_solo_della_head(mondo, tmp_path):
    ris, head, bb = _run(mondo, tmp_path, "scende", opzioni=_opz(epoche=3, checkpoint_ogni=0))
    log = _log(ris.cartella)
    assert len(log) == ris.passi == 3 * LP.n_batch_epoca(len(_dataset(mondo).contesti(0)), 3, None)
    prime = [r["loss"] for r in log[:4]]
    ultime = [r["loss"] for r in log[-4:]]
    assert sum(ultime) / 4 < 0.6 * sum(prime) / 4, (prime, ultime)
    assert log[-1]["acc_top1"] > log[0]["acc_top1"] or log[-1]["acc_top1"] == 1.0
    # il backbone non e' stato toccato
    assert bb.emb.weight.grad is None and not bb.emb.weight.requires_grad
    assert all(r["lr"] > 0 for r in log) and "esempi_s" in log[0]
    meta = json.loads((ris.cartella / "meta.json").read_text("utf-8"))
    for k in ("commit", "seed", "gpu", "durata_s", "hash_dati", "parametri_head"):
        assert k in meta
    assert (ris.cartella / "config.yaml").is_file()


def test_gradienti_solo_head_e_checkpoint_gradiente_equivalente(mondo):
    ds = _dataset(mondo)
    batch = next(iter(ds.batches(0, 3)))
    gr = []
    for ck in (True, False):
        head = _head()
        op = _opz(checkpoint_gradiente=ck).risolvi(_cfg())
        bb = BackboneFinto()
        loss, diag = LP.calcola_loss(head, bb, batch, LP.HiddenDomande(bb, ds, "cpu"), op, "cpu")
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
        assert diag["n_queries"] > 0 and diag["n_contesti"] == 3
        gr.append([p.grad.clone() for p in head.parameters()])
    for a, b in zip(*gr, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_checkpoint_e_ripresa_riproducono_il_run_continuo(mondo, tmp_path):
    cont, h_cont, _ = _run(mondo, tmp_path, "continuo", opzioni=_opz())
    parz, _, _ = _run(mondo, tmp_path, "ripreso", opzioni=_opz(max_passi=5))
    assert parz.passi == 5 and (parz.cartella / "ultimo.pt").is_file()
    ck = LP.carica_checkpoint(parz.cartella)
    for k in ("head", "opt", "passo", "epoca", "batch_in_epoca", "seed", "hash_dati", "cfg"):
        assert k in ck
    assert ck["passo"] == 5 and ck["head_config"]["n_heads"] == 2
    assert list(parz.cartella.glob("ckpt-passo*.pt"))
    # ripresa: la head iniziale e' DIVERSA (zero): deve contare solo il checkpoint
    h2 = IndexerHead(hidden=HIDDEN, n_heads=2, dim=16)
    fin, _, _ = _run(
        mondo, tmp_path, "x", opzioni=_opz(), head=h2, riprendi=parz.cartella / "ultimo.pt"
    )
    assert fin.cartella == parz.cartella and fin.passi == cont.passi
    for (n, a), (_, b) in zip(h_cont.state_dict().items(), h2.state_dict().items(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, msg=n)
    # il log continua senza buchi e con le stesse loss del run continuo
    lc = [r["loss"] for r in _log(cont.cartella)]
    lr_ = [r["loss"] for r in _log(fin.cartella)]
    assert [r["passo"] for r in _log(fin.cartella)] == list(range(1, cont.passi + 1))
    torch.testing.assert_close(torch.tensor(lr_), torch.tensor(lc), rtol=1e-4, atol=1e-6)


def test_ripresa_rifiuta_dati_o_batch_diversi(mondo, tmp_path):
    parz, _, _ = _run(mondo, tmp_path, "a", opzioni=_opz(max_passi=2))
    with pytest.raises(ValueError, match="batch_contesti"):
        _run(mondo, tmp_path, "b", opzioni=_opz(batch_contesti=2), riprendi=parz.cartella)
    est, domande = mondo
    altro = D.DatasetTrain(domande[:-1], TokCrc(), token_contesto=250, seed=1, estrazioni=est)
    with pytest.raises(ValueError, match="hash_dati"):
        LP.train(
            _cfg(), altro, _head(), backbone=BackboneFinto(), opzioni=_opz(),
            runs_dir=tmp_path / "runs", riprendi=parz.cartella, stampa=None,
        )  # fmt: skip


def test_lambda_kl_zero_senza_etichette_e_kl_con_etichette(mondo, tmp_path):
    ris, _, _ = _run(mondo, tmp_path, "nokl", opzioni=_opz(epoche=1, lambda_kl=0.0))
    assert all(r["loss_kl"] == 0.0 for r in _log(ris.cartella))
    with pytest.raises(ValueError, match="etichette"):
        _run(mondo, tmp_path, "kl-senza", opzioni=_opz(epoche=1, lambda_kl=1.0))

    def etichette(dom, ctx):
        i, j = dom.span
        return SimpleNamespace(
            topk_idx=list(range(i, j)), topk_p=[0.9 / (j - i)] * (j - i), residual_mass=0.1
        )

    ris2, _, _ = _run(
        mondo,
        tmp_path,
        "kl",
        opzioni=_opz(epoche=1, lambda_kl=1.0, lambda_tok=0.0, max_passi=2),
        etichette=etichette,
    )
    r = _log(ris2.cartella)[0]
    assert r["loss_kl"] > 0 and r["loss"] == pytest.approx(
        r["loss_infonce"] + r["loss_kl"], rel=1e-4
    )


def test_ce_listwise_si_somma_alla_infonce(mondo, tmp_path):
    ris, _, _ = _run(mondo, tmp_path, "tok", opzioni=_opz(epoche=1, max_passi=2))
    r = _log(ris.cartella)[0]
    assert r["loss_tok"] > 0
    assert r["loss"] == pytest.approx(r["loss_infonce"] + r["loss_tok"], rel=1e-4)


def test_tok_cross_allarga_il_denominatore_della_ce_listwise(mondo):
    ds = _dataset(mondo)
    ctxs = ds.contesti(0)
    due = [ctxs[0], next(c for c in ctxs if c.doc_id != ctxs[0].doc_id)]
    bb = BackboneFinto()
    val = {}
    for cross in (False, True):
        op = _opz(lambda_tok=1.0, tok_cross=cross).risolvi(_cfg())
        _, diag = LP.calcola_loss(
            _head(), bb, D.Batch(due), LP.HiddenDomande(bb, ds, "cpu"), op, "cpu"
        )
        val[cross] = diag["loss_tok"]
    assert val[True] > val[False] > 0  # piu' termini al denominatore: la CE non puo' scendere


def test_nessun_negativo_da_un_contesto_dello_stesso_documento(mondo):
    ds = _dataset(mondo)
    ctxs = [c for c in ds.contesti(0) if c.doc_id == "d0"][:2]
    assert len(ctxs) == 2
    bb = BackboneFinto()
    op = _opz(n_hard_same=0, n_cross_topk=1).risolvi(_cfg())
    _, diag = LP.calcola_loss(
        _head(), bb, D.Batch(ctxs), LP.HiddenDomande(bb, ds, "cpu"), op, "cpu"
    )
    assert diag["n_queries"] == 0 and diag["n_skipped"] == diag["n_domande"]  # nessun negativo
    altri = [ctxs[0], next(c for c in ds.contesti(0) if c.doc_id == "d1")]
    _, diag = LP.calcola_loss(
        _head(), bb, D.Batch(altri), LP.HiddenDomande(bb, ds, "cpu"), op, "cpu"
    )
    assert diag["n_queries"] == diag["n_domande"]


def test_max_contesti_e_cache_delle_domande(mondo, tmp_path):
    ris, _, bb = _run(mondo, tmp_path, "max", opzioni=_opz(epoche=2, max_contesti=7))
    assert ris.passi == 2 * LP.n_batch_epoca(99, 3, 7) == 6
    assert ris.n_contesti == 14
    # ogni contesto un forward + ogni domanda una sola volta (cache tra le epoche)
    assert bb.n_encode <= 14 + 2 * 7


def test_valutazione_non_disponibile_si_salta_con_avviso(mondo, tmp_path):
    msg: list[str] = []
    ev = LP.ValutazioneRapida(tmp_path / "vuota", [{"doc_id": "d0", "qid": "q"}], {})
    assert ev.disponibile()[0] is False
    LP.train(
        _cfg(), _dataset(mondo), _head(), backbone=BackboneFinto(),
        opzioni=_opz(epoche=1, max_passi=2, eval_ogni=1), runs_dir=tmp_path / "runs",
        valutazione=ev, stampa=msg.append,
    )  # fmt: skip
    assert any("valutazione rapida saltata" in m for m in msg)
