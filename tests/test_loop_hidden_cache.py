"""ar.train.loop: cache degli hidden dei contesti (HiddenContesti), plateau, migliore.pt, parser.

Dati finti come in test_train_loop.py: il backbone e' una tabella di embedding (ogni token
indipendente dal contesto), quindi la fetta degli hidden del documento intero coincide col forward
del ritaglio: il confronto deve essere ESATTO.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ar.indexer.head import IndexerHead  # noqa: E402
from ar.train import data as D  # noqa: E402
from ar.train import hidden as H  # noqa: E402
from ar.train import loop as LP  # noqa: E402

HIDDEN = 1024
ROOT = Path(__file__).resolve().parents[1]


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
    """``encode(ids) -> [1, T, 1024]`` bf16: embedding casuale fisso, nessun contesto."""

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
                    "lingua": "it" if i % 4 == 0 else "en",
                    "finestra": [a, b],
                }
            )
    return est, domande


def _dataset(mondo):
    est, domande = mondo
    return D.DatasetTrain(domande, TokCrc(), token_contesto=250, seed=1, estrazioni=est)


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
        checkpoint_ogni=0,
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


def costruisci_cache(ds, cartella: Path) -> None:
    """Come ``scripts/hidden_dev.py``: hidden del documento INTERO, un file per documento."""
    cartella.mkdir(parents=True, exist_ok=True)
    bb = BackboneFinto()
    manifest: dict = {"documenti": {}}
    for d in sorted({c.doc_id for c in ds.contesti(0)}):
        doc = ds.cache.get(d)
        with torch.no_grad():
            h = bb.encode(torch.from_numpy(doc.ids.astype(np.int64)).unsqueeze(0))[0]
        H.scrivi_npy_atomico(cartella / f"{d}.npy", H.da_torch_bf16(h))
        H.scrivi_npy_atomico(cartella / f"{d}.offsets.npy", doc.offsets)
        manifest["documenti"][d] = {
            "n_token": len(doc.ids),
            "sha256_testo": D.sha256_testo(ds.cache.testo(d)),
        }
    H.scrivi_manifest(cartella, manifest)


def _valuta_finta(valori: list[float]):
    """Sostituto di ``_valuta``: restituisce i recall scritti, uno per valutazione."""
    it = iter(valori)

    def finta(head, ev, passo, cartella, stato_ev, device):
        v = next(it)
        return {
            "recall": {"head": v},
            "copertura": {},
            "per_tipo_head": {},
            "confronti": {},
            "recall_2K": {"totale": v, "A": v, "B": v, "media": v},
            "per_blocco": {},
            "per_lingua": {},
            "secondi": 0.0,
        }

    return finta


def _ev_finta():
    return SimpleNamespace(
        disponibile=lambda: (True, ""),
        domande_dev=[],
        hidden_dir="non-usata",
        hidden_domande={},
        tokenizer=None,
        estrazioni=None,
    )


# ---------------------------------------------------------------------------------------------
# cache degli hidden dei contesti
# ---------------------------------------------------------------------------------------------


def test_la_fetta_dalla_cache_coincide_con_il_forward_del_ritaglio(mondo, tmp_path):
    ds = _dataset(mondo)
    cart = tmp_path / "hid"
    costruisci_cache(ds, cart)
    hc = LP.HiddenContesti(cart, ds, "cpu")
    hc.verifica(c.doc_id for c in ds.contesti(0))
    bb = BackboneFinto()
    ctxs = ds.contesti(0)
    assert any(c.inizio_token > 0 for c in ctxs)  # il caso con offset non nullo e' coperto
    for ctx in ctxs:
        h = hc(ctx)
        assert h.dtype == torch.bfloat16 and h.shape == (len(ctx), HIDDEN)
        atteso = bb.encode(torch.from_numpy(ctx.ids.astype(np.int64)).unsqueeze(0))[0]
        assert torch.equal(h, atteso), ctx.doc_id
    assert len(hc._mm) <= hc.max_documenti  # LRU: al massimo 2 documenti aperti


def test_loss_e_gradienti_identici_con_e_senza_cache_e_backbone_solo_per_domande(mondo, tmp_path):
    ds = _dataset(mondo)
    cart = tmp_path / "hid"
    costruisci_cache(ds, cart)
    batch = next(iter(ds.batches(0, 3)))
    risultati = []
    for con_cache in (False, True):
        head = _head()
        op = _opz().risolvi(_cfg())
        bb = BackboneFinto()
        hc = LP.HiddenContesti(cart, ds, "cpu") if con_cache else None
        loss, diag = LP.calcola_loss(
            head,
            bb,
            batch,
            LP.HiddenDomande(bb, ds, "cpu"),
            op,
            "cpu",
            hidden_contesti=hc,
        )
        loss.backward()
        grad = [p.grad.clone() for p in head.parameters()]
        risultati.append((float(loss.detach()), grad, bb.n_encode))
        n_dom = len({d.qid for c in batch.contesti for d in c.domande})
        if con_cache:
            assert bb.n_encode == n_dom  # il backbone codifica solo le domande
        else:
            assert bb.n_encode == n_dom + len(batch.contesti)
    (l0, g0, _), (l1, g1, _) = risultati
    assert l0 == pytest.approx(l1, rel=1e-6, abs=1e-9)
    for a, b in zip(g0, g1, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)


def test_training_con_cache_uguale_al_training_con_backbone(mondo, tmp_path):
    ds = _dataset(mondo)
    cart = tmp_path / "hid"
    costruisci_cache(ds, cart)
    senza, _, bb0 = _run(mondo, tmp_path, "senza", opzioni=_opz(epoche=2))
    con, _, bb1 = _run(
        mondo, tmp_path, "con", opzioni=_opz(epoche=2, hidden_train_dir=str(cart))
    )
    la = torch.tensor([r["loss"] for r in _log(senza.cartella)])
    lb = torch.tensor([r["loss"] for r in _log(con.cartella)])
    torch.testing.assert_close(la, lb, rtol=1e-5, atol=1e-7)
    assert bb1.n_encode == 30 and bb0.n_encode > bb1.n_encode  # 30 domande; senza cache + contesti
    meta = json.loads((con.cartella / "meta.json").read_text("utf-8"))
    assert meta["hidden_train_dir"] == str(cart) and meta["motivo_stop"] == "completato"


def test_domanda_con_altro_testo_non_riusa_la_cache(mondo):
    """frazione_alt: stesso qid, testo originale in un'epoca e question_alt in un'altra."""
    ds = _dataset(mondo)
    bb = BackboneFinto()
    hq = LP.HiddenDomande(bb, ds, "cpu")
    orig = D.DomandaTrain("d0-0", "alfa beta gamma", (0, 1), "puntuale", "it")
    alt = D.DomandaTrain("d0-0", "delta epsilon zeta eta", (0, 1), "puntuale", "en")
    h1, _ = hq(orig)
    h2, _ = hq(alt)
    assert bb.n_encode == 2  # due codifiche, una per testo
    assert not (h1.shape == h2.shape and torch.equal(h1, h2))
    h1b, _ = hq(orig)  # stessa coppia (qid, testo): nessuna nuova codifica
    assert bb.n_encode == 2 and torch.equal(h1, h1b)


def test_n_token_incoerente_da_errore_con_doc_id(mondo, tmp_path):
    ds = _dataset(mondo)
    cart = tmp_path / "hid"
    costruisci_cache(ds, cart)
    man = json.loads((cart / "manifest.json").read_text("utf-8"))
    man["documenti"]["d1"]["n_token"] += 1  # si cambia solo il manifest
    H.scrivi_manifest(cart, man)
    hc = LP.HiddenContesti(cart, ds, "cpu")
    with pytest.raises(ValueError, match="d1: token incoerenti"):
        hc.verifica(c.doc_id for c in ds.contesti(0))


def test_documento_senza_voce_nel_manifest_o_testo_cambiato(mondo, tmp_path):
    ds = _dataset(mondo)
    cart = tmp_path / "hid"
    costruisci_cache(ds, cart)
    man = json.loads((cart / "manifest.json").read_text("utf-8"))
    del man["documenti"]["d2"]
    H.scrivi_manifest(cart, man)
    with pytest.raises(ValueError, match="d2: nessuna voce nel manifest"):
        LP.HiddenContesti(cart, ds, "cpu").verifica(["d2"])

    cart2 = tmp_path / "hid2"
    costruisci_cache(ds, cart2)
    man = json.loads((cart2 / "manifest.json").read_text("utf-8"))
    man["documenti"]["d0"]["sha256_testo"] = "0" * 64  # come se text.txt fosse cambiato
    H.scrivi_manifest(cart2, man)
    with pytest.raises(ValueError, match="d0: text.txt cambiato"):
        LP.HiddenContesti(cart2, ds, "cpu").verifica(["d0"])


def test_opzione_cache_come_str_e_serializzabile(tmp_path):
    op = _opz(hidden_train_dir=tmp_path).risolvi(_cfg())
    assert isinstance(op.hidden_train_dir, str)
    import yaml

    assert "hidden_train_dir" in yaml.safe_load(LP._yaml({"o": dataclasses.asdict(op)}))["o"]


def test_senza_cache_il_percorso_resta_quello_storico(mondo):
    ds = _dataset(mondo)
    batch = next(iter(ds.batches(0, 3)))
    op = _opz().risolvi(_cfg())
    assert op.hidden_train_dir is None and op.stop_plateau == 0 and op.metrica_eval == "totale"
    bb = BackboneFinto()
    LP.calcola_loss(_head(), bb, batch, LP.HiddenDomande(bb, ds, "cpu"), op, "cpu")
    assert bb.n_encode == len({d.qid for c in batch.contesti for d in c.domande}) + len(
        batch.contesti
    )


# ---------------------------------------------------------------------------------------------
# regola di plateau, migliore.pt, valutazioni per blocco e lingua
# ---------------------------------------------------------------------------------------------


def _primo_stop(valori: list[float], n: int, delta: float) -> int | None:
    for i in range(len(valori)):
        if LP.decide_plateau(valori[: i + 1], n, delta):
            return i
    return None


def test_decide_plateau_ferma_alla_valutazione_giusta():
    # migliore delle 2 precedenti: 0.55 al passo 2 (indice 1) poi 0.56; indice 2: +1 punto: no stop
    valori = [0.50, 0.55, 0.56, 0.56, 0.5601]
    assert _primo_stop(valori, 2, 0.5) == 3  # 0.56 < max(0.55, 0.56) + 0.005
    assert _primo_stop([0.50, 0.55, 0.56], 2, 0.5) is None  # +1 punto rispetto a 0.55: continua
    assert _primo_stop([0.50, 0.505, 0.506], 2, 0.5) == 2  # +0.1 punti: si ferma
    assert _primo_stop([0.5, 0.5, 0.5], 0, 0.5) is None  # regola spenta
    assert not LP.decide_plateau([0.5, 0.5], 2, 0.5)  # finestra non piena: nessuna decisione


def test_riepilogo_blocchi_regola_di_parita_e_lingue():
    assert LP.blocco_documenti(["d3", "d0", "d1", "d2", "d0"]) == {
        "d0": "A",
        "d1": "B",
        "d2": "A",
        "d3": "B",
    }
    righe = [
        {"doc_id": "d0", "lingua": "it", "recall": 1.0},
        {"doc_id": "d2", "lingua": "en", "recall": 0.0},
        {"doc_id": "d1", "lingua": "it", "recall": 1.0},
        {"doc_id": "d3", "lingua": "en", "recall": 0.5},
    ]
    r = LP.riepilogo_blocchi(righe, ["d0", "d1", "d2", "d3"])
    assert r["recall_2K"]["totale"] == pytest.approx(0.625)
    assert r["recall_2K"]["A"] == pytest.approx(0.5)  # d0, d2
    assert r["recall_2K"]["B"] == pytest.approx(0.75)  # d1, d3
    assert r["recall_2K"]["media"] == pytest.approx(0.625)
    assert r["per_blocco"]["A"]["n"] == 2
    assert r["per_lingua"]["it"]["recall_2K"] == pytest.approx(1.0)
    assert r["per_lingua"]["en"]["recall_2K"] == pytest.approx(0.25)


def test_plateau_ferma_il_training_scrive_ultimo_e_migliore(mondo, tmp_path, monkeypatch):
    # valutazioni ogni 2 passi (passi 2, 4, 6, 8, ...); recall 0.40, 0.50, 0.52, 0.52, ...
    # alla 4a (passo 8) il 0.52 non supera di 0.5 punti il migliore delle 2 precedenti (0.52)
    monkeypatch.setattr(LP, "_valuta", _valuta_finta([0.40, 0.50, 0.52, 0.52, 0.52, 0.52]))
    ris, _, _ = _run(
        mondo,
        tmp_path,
        "plateau",
        opzioni=_opz(epoche=3, eval_ogni=2, stop_plateau=2, plateau_delta=0.5),
        valutazione=_ev_finta(),
    )
    assert ris.motivo_stop == "plateau" and ris.passi == 8
    meta = json.loads((ris.cartella / "meta.json").read_text("utf-8"))
    assert meta["motivo_stop"] == "plateau" and meta["fermato_a_max_passi"] is False
    assert meta["fermato_plateau"]["passo"] == 8
    assert meta["migliore"]["passo"] == 6 and meta["migliore"]["metrica"] == pytest.approx(0.52)
    assert LP.carica_checkpoint(ris.cartella / "ultimo.pt")["passo"] == 8
    assert LP.carica_checkpoint(ris.cartella / "migliore.pt")["passo"] == 6
    # la ripresa legge la storia dal log: al passo 10 il plateau scatta subito
    fin, _, _ = _run(
        mondo,
        tmp_path,
        "ripresa",
        opzioni=_opz(epoche=3, eval_ogni=2, stop_plateau=2, plateau_delta=0.5),
        valutazione=_ev_finta(),
        head=IndexerHead(hidden=HIDDEN, n_heads=2, dim=16),
        riprendi=ris.cartella / "ultimo.pt",
    )
    assert fin.passi == 10 and fin.motivo_stop == "plateau"


def test_senza_plateau_il_training_arriva_in_fondo(mondo, tmp_path, monkeypatch):
    monkeypatch.setattr(LP, "_valuta", _valuta_finta([0.40] + [0.52] * 14))
    ris, _, _ = _run(
        mondo, tmp_path, "pieno", opzioni=_opz(epoche=3, eval_ogni=2), valutazione=_ev_finta()
    )
    assert ris.motivo_stop == "completato" and ris.passi == 30
    meta = json.loads((ris.cartella / "meta.json").read_text("utf-8"))
    assert meta["fermato_plateau"] is None and meta["migliore"]["passo"] == 4  # primo 0.52


def test_plateau_richiede_valutazioni_in_training():
    with pytest.raises(ValueError, match="eval_ogni"):
        _opz(stop_plateau=3, eval_ogni=0).risolvi(_cfg())
    with pytest.raises(ValueError, match="metrica_eval"):
        _opz(metrica_eval="X").risolvi(_cfg())


# ---------------------------------------------------------------------------------------------
# parser di scripts/addestra_indexer.py (nessun backbone, nessun dataset)
# ---------------------------------------------------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location(
        "addestra_indexer_test", ROOT / "scripts" / "addestra_indexer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parser_default_invariati_e_alias_hidden_dev():
    mod = _script()
    a = mod.parser().parse_args([])
    assert a.hidden_dev == str(mod.HIDDEN_DIR) and a.hidden_train is None
    assert a.cache_domande_dev is None and a.domande_v2 is None and a.stop_plateau == 0
    assert a.frazione_alt == 0.0 and a.includi_multihop is False and a.riuso_p3_quota == 0.15
    b = mod.parser().parse_args(["--hidden-dir", "X", "--hidden-train", "T"])
    assert b.hidden_dev == "X" and b.hidden_train == "T"
    c = mod.parser().parse_args(["--hidden-dev", "Y", "--cache-domande-dev", "Z.pt"])
    assert c.hidden_dev == "Y" and c.cache_domande_dev == "Z.pt"



def test_carica_dati_default_chiama_make_dataset_come_prima(tmp_path, monkeypatch):
    from ar.train import data as D

    spec = _script()
    p3 = tmp_path / "p3.jsonl"
    p3.write_text(json.dumps({"qid": "q"}) + "\n", "utf-8")
    chiamata = {}
    monkeypatch.setattr(D, "percorsi_train_default", lambda: [p3])
    monkeypatch.setattr(D, "carica_domande", lambda percorsi, split: [{"qid": "q", "doc_id": "d"}])
    monkeypatch.setattr(D, "leggi_jsonl", lambda p: [])
    monkeypatch.setattr(D, "split_dei_documenti", lambda: {})
    monkeypatch.setattr(
        D, "verifica_disgiunzione", lambda *a, **k: {"train": set(), "dev": set(), "test": set()}
    )
    monkeypatch.setattr(
        D,
        "make_dataset",
        lambda cfg, **kw: chiamata.update(kw=kw) or SimpleNamespace(),
    )
    a = spec.parser().parse_args([])
    spec.carica_dati(SimpleNamespace(), a)
    assert chiamata["kw"] == {"percorsi": [p3], "limite_domande": None, "token_contesto": None}


def test_carica_dati_v2_collega_le_api_e_registra_le_statistiche(tmp_path, monkeypatch):
    from ar.train import data as D

    spec = _script()
    v2 = tmp_path / "v2.jsonl"
    v2.write_text("", "utf-8")
    vp = tmp_path / "valide.jsonl"
    chiamate: dict = {}

    def leggi(percorsi, valide=None, percorsi_p3=None, quota_p3=0.15, seed=0):
        chiamate.update(valide=valide, quota=quota_p3, p3=percorsi_p3)
        return [{"qid": "q1", "doc_id": "d0"}, {"qid": "q2", "doc_id": "d1"}], {"scarti": 1}

    def make(cfg, **kw):
        chiamate["kw"] = kw
        return SimpleNamespace(batches=lambda epoca, n: [SimpleNamespace(contesti=[])])

    monkeypatch.setattr(D, "leggi_domande_v2", leggi)
    monkeypatch.setattr(D, "percorsi_train_default", lambda: [tmp_path / "p3.jsonl"])
    monkeypatch.setattr(D, "carica_basi", lambda percorso, split, regimi: [["d0", "d1"]])
    monkeypatch.setattr(
        D, "filtra_duplicati_in_base", lambda dom, basi, estrazioni=None: (dom[:1], {"tolte": 1})
    )
    monkeypatch.setattr(D, "leggi_jsonl", lambda p: [])
    monkeypatch.setattr(D, "split_dei_documenti", lambda: {})
    monkeypatch.setattr(
        D, "verifica_disgiunzione", lambda *a, **k: {"train": set(), "dev": set(), "test": set()}
    )
    monkeypatch.setattr(D, "quota_stessa_base", lambda lotti, basi: 0.5)
    monkeypatch.setattr(D, "make_dataset", make)
    a = spec.parser().parse_args(
        [
            "--domande-v2", str(v2), "--valide-train", str(vp), "--basi", "b.json",
            "--regimi-basi", "tipica", "--frazione-alt", "0.3333", "--includi-multihop",
        ]
    )  # fmt: skip
    ds, dev, stat = spec.carica_dati_v2(SimpleNamespace(train=SimpleNamespace(seed=0)), a, D)
    assert chiamate["valide"] == str(vp) and chiamate["quota"] == 0.15
    assert chiamate["kw"]["domande"] == [{"qid": "q1", "doc_id": "d0"}]  # dopo il filtro
    assert chiamate["kw"]["basi"] == [["d0", "d1"]] and chiamate["kw"]["frazione_alt"] == 0.3333
    assert chiamate["kw"]["includi_multihop"] is True
    assert stat["domande_v2"] == {"scarti": 1} and stat["duplicati_in_base"] == {"tolte": 1}
    assert stat["domande_train"] == 1 and stat["quota_stessa_base_batch"] == 0.5
