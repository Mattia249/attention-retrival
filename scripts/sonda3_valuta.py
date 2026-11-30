"""Sonda 3 (parte 2): lo stato DeltaNet come prior di documento, contro BM25 di documento.

Definizioni (PREREG sonda 3 + brief, fissate PRIMA dei numeri):
  e(l,h,t) = || q_t^T S_d(l,h) ||^2 sui token t della domanda (dal primo token dopo il template "Query: ");
  E(d,q,l) = media su teste e token;  s(d,q,l) = E(d,q,l) - media_{q' in B} E(d,q',l)  (B = 100 domande di
  sfondo di train, seme 20261127, fuori dalle 300 coppie). Variante NON primaria: E / mean_h||S_d(l,h)||_F^2
  prima della sottrazione dello sfondo. "Media sui layer" = media dei s (grezzi) sui 9 layer.
  Fusione RRF 1:1, k=60, tra rango BM25 e rango dello stato a livello di documento.
  Regola del layer (decisa prima di guardare dev1): layer col top-1 di routing piu' alto sulle coppie di
  train; a parita' la media dei layer.

Fasi:
  --fase train   coppie di train congelate (SHA verificato): accuratezza a coppie, routing su 344 documenti,
                 BM25, fusione, terzili; SCEGLIE il layer e scrive runs/2026-11-27-sonda3/scelta_layer.json
  --fase dev1    una volta, a configurazione bloccata (rifiuta di partire senza scelta_layer.json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from sistema_finale import DocBM25, _priorita_processo, log_softmax_prior  # noqa: E402

OUT = RADICE / "runs/2026-11-27-sonda3"
COPPIE = RADICE / "runs/2026-11-27-sonde-meccanismi/coppie.jsonl"
SHA_COPPIE = "450c6eab562437696b8cd4d539d355f1a565fd7db968b83337d227d299cf1f7f"
SEME_SFONDO = 20261127
N_SFONDO = 100
K_RRF = 60
LAYERS = (0, 1, 2, 4, 5, 6, 8, 9, 10)
NOMI_LAYER = [f"L{l}" for l in LAYERS] + ["media"]
HIDDEN_TRAIN = RADICE / "data/hidden/train-L12-w32k"
HIDDEN_DEV = RADICE / "data/hidden/qwen3.5-0.8b-L12-w32k"
N_BOOT = 2000


# ------------------------------------------------------------------ statistiche (CPU, numpy)


def credito_topk(punti: np.ndarray, oro: np.ndarray, k: int) -> np.ndarray:
    """Credito atteso del top-k con spareggio casuale: ``punti`` [N, D], ``oro`` [N] (indice colonna)."""
    g = punti[np.arange(len(oro)), oro][:, None]
    maggiori = (punti > g).sum(1)
    pari = (punti == g).sum(1)  # include l'oro
    return np.clip((k - maggiori) / pari, 0.0, 1.0)


def ranghi_ordinali(punti: np.ndarray) -> np.ndarray:
    """Rango 1.. per riga (punteggio decrescente, spareggio stabile per indice di colonna)."""
    ordine = np.argsort(-punti, axis=1, kind="stable")
    r = np.empty_like(ordine)
    np.put_along_axis(r, ordine, np.arange(1, punti.shape[1] + 1)[None, :].repeat(len(punti), 0), axis=1)
    return r


def rrf_doc(punti_a: np.ndarray, punti_b: np.ndarray) -> np.ndarray:
    """RRF 1:1 (k=60) tra i ranghi ordinali dei due punteggi di documento."""
    return 1.0 / (K_RRF + ranghi_ordinali(punti_a)) + 1.0 / (K_RRF + ranghi_ordinali(punti_b))


def bootstrap_cluster(valori: np.ndarray, cluster: np.ndarray, seed: int = 0, n_boot: int = N_BOOT):
    """Media e IC 95% (percentile) con ricampionamento dei cluster (documenti)."""
    valori = np.asarray(valori, float)
    ud, inv = np.unique(cluster, return_inverse=True)
    s = np.bincount(inv, weights=valori, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(valori.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(x) -> str:
    return f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def terzile(pos: np.ndarray) -> np.ndarray:
    return np.minimum((pos * 3).astype(int), 2)


# ------------------------------------------------------------------ modello e stati


def carica_stati(doc_ids: list[str], device="cuda"):
    """``S`` [D, 9, 16, 128, 128] fp32 sul device e info per documento."""
    import torch

    pezzi, infos = [], []
    for d in doc_ids:
        f = torch.load(OUT / "stati" / f"{d}.pt", weights_only=False)
        assert f["info"]["layers"] == list(LAYERS), d
        pezzi.append(f["stati"])
        infos.append(f["info"])
    return torch.stack(pezzi).to(device), infos


def codifica_q(bb, tok, testi: list[str]):
    """Per ogni domanda: ``{layer: q [T', 16, 128] fp32 GPU}`` dai token dopo il template."""
    import torch

    from ar.model import stato_deltanet as SD
    from ar.train import data as D

    out = []
    with SD.cattura_q(bb, LAYERS) as qs, torch.no_grad():
        for t in testi:
            ids, ini = D.codifica_domanda(tok, t, D.TEMPLATE_DOMANDA, D.MAX_TOKEN_DOMANDA)
            x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to("cuda")
            bb.encode(x)
            out.append({l: qs[l][ini:].clone() for l in LAYERS})
    return out


def energie(qs: list[dict], S, blocco_doc: int = 128) -> np.ndarray:
    """``E`` [Nq, D, 9]: media su teste e token di ``|| q_t^T S ||^2``."""
    import torch

    D = S.shape[0]
    E = np.zeros((len(qs), D, len(LAYERS)), dtype=np.float64)
    with torch.no_grad():
        for i, q in enumerate(qs):
            for li, l in enumerate(LAYERS):
                qh = q[l].permute(1, 0, 2)[None]  # [1, H, T, dk]
                for a in range(0, D, blocco_doc):
                    Sl = S[a : a + blocco_doc, li]  # [d, H, dk, dv]
                    o = torch.matmul(qh, Sl)  # [d, H, T, dv]
                    E[i, a : a + blocco_doc, li] = (o * o).sum(-1).mean((1, 2)).double().cpu().numpy()
    return E


def frobenius(S) -> np.ndarray:
    """mean_h ||S_d(l,h)||_F^2: [D, 9]."""
    return (S * S).sum((-1, -2)).mean(-1).double().cpu().numpy()


def punteggi_s(E_q: np.ndarray, E_bg: np.ndarray) -> np.ndarray:
    """s = E - media sullo sfondo, per documento e layer; ``E_q`` [Nq, D, 9] -> [Nq, D, 9]."""
    return E_q - E_bg.mean(0, keepdims=True)


def con_media_layer(s: np.ndarray) -> np.ndarray:
    """[Nq, D, 9] -> [Nq, D, 10]: aggiunge la media sui layer come ultima colonna."""
    return np.concatenate([s, s.mean(-1, keepdims=True)], axis=-1)


def carica_modello():
    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.model.backbone import Backbone

    cfg = ar.config.load(RADICE / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.da_copia(
        str(RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"), device="cuda", attn_impl="sdpa"
    )
    return bb, tok


def sfondo() -> list[dict]:
    """100 domande di sfondo di train (seme fisso), fuori dalle 300 coppie. Salvate in sfondo.json."""
    f = OUT / "sfondo.json"
    if f.is_file():
        return json.loads(f.read_text("utf-8"))
    escl = {json.loads(r)["qid"] for r in COPPIE.read_text("utf-8").splitlines() if r.strip()}
    valide = set()
    for r in map(json.loads, (RADICE / "data/synth-v2/train-v2-valide.jsonl").read_text("utf-8").splitlines()):
        if r.get("valida") is True:
            valide.add(r["qid"])
    pool = {}
    for nome in ("train-p4t-luna-full-puntuale", "train-p4t-luna-full-tabella"):
        p = RADICE / f"data/synth-v2/{nome}/{nome}.jsonl"
        for r in map(json.loads, p.read_text("utf-8").splitlines()):
            if r["qid"] in valide and r["qid"] not in escl:
                pool[r["qid"]] = {"qid": r["qid"], "doc_id": r["doc_id"], "question": r["question"], "lingua": r["lingua"]}
    scelte = random.Random(SEME_SFONDO).sample(sorted(pool), N_SFONDO)
    out = [pool[q] for q in scelte]
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


def doc_pool_train() -> list[str]:
    """I 344 documenti di training con domande valide (pool di routing delle coppie)."""
    ids = set()
    for r in map(json.loads, (RADICE / "data/synth-v2/train-v2-valide.jsonl").read_text("utf-8").splitlines()):
        if r.get("valida") is True:
            ids.add(r["doc_id"])
    return sorted(ids)


def pos_oro_token(hid_dir: Path, doc_id: str, c0: int) -> int:
    from ar.train import hidden as H

    off = H.leggi_offsets(hid_dir, doc_id)
    return int(np.searchsorted(off[:, 1], c0, side="right"))


# ------------------------------------------------------------------ analisi comune


def analizza(s10, sN10, bm, oro, cluster, pos_rel, coperto, nomi_doc, titolo):
    """Metriche per layer (10 colonne) e per le fusioni. ``s10`` [N, D, 10], ``bm`` [N, D], ``oro`` [N]."""
    N = len(oro)
    r = {"titolo": titolo, "n": int(N)}
    cred = lambda p, k: credito_topk(p, oro, k)
    r["bm25"] = {k: bootstrap_cluster(cred(bm, k), cluster) for k in (1, 3)}
    r["stato"], r["stato_norm"], r["fusione"], r["fusione_norm"] = {}, {}, {}, {}
    for j, nome in enumerate(NOMI_LAYER):
        for chiave, M in (("stato", s10), ("stato_norm", sN10)):
            r[chiave][nome] = {k: bootstrap_cluster(cred(M[:, :, j], k), cluster) for k in (1, 3)}
        for chiave, M in (("fusione", s10), ("fusione_norm", sN10)):
            f = rrf_doc(bm, M[:, :, j])
            r[chiave][nome] = {k: bootstrap_cluster(cred(f, k), cluster) for k in (1, 3)}
    return r


def per_terzile(punti: dict[str, np.ndarray], oro, cluster, pos_rel, coperto):
    """top-1 per terzile di posizione relativa dell'oro e per oro coperto/non coperto dallo stato."""
    out = {}
    ter = terzile(pos_rel)
    for nome, p in punti.items():
        c1 = credito_topk(p, oro, 1)
        d = {}
        for t in range(3):
            m = ter == t
            d[f"terzile{t + 1}"] = {"n": int(m.sum()), "top1": bootstrap_cluster(c1[m], cluster[m]) if m.sum() else None}
        for nm, m in (("oro_coperto", coperto), ("oro_non_coperto", ~coperto)):
            d[nm] = {"n": int(m.sum()), "top1": bootstrap_cluster(c1[m], cluster[m]) if m.sum() >= 2 else None}
        out[nome] = d
    return out


def diff_appaiate(bm, st, fus, oro, cluster, pos_rel):
    """Differenze appaiate (cluster per documento): fusione-BM25 e stato-BM25, top-1 e top-3, e terzili 1/3."""
    dif = {}
    for k in (1, 3):
        b = credito_topk(bm, oro, k)
        dif[f"fusione-bm25 top{k}"] = bootstrap_cluster(credito_topk(fus, oro, k) - b, cluster, seed=1)
        dif[f"stato-bm25 top{k}"] = bootstrap_cluster(credito_topk(st, oro, k) - b, cluster, seed=2)
    b = credito_topk(bm, oro, 1)
    for nome, m in (("terzile3", terzile(pos_rel) == 2), ("terzile1", terzile(pos_rel) == 0)):
        dif[f"fusione-bm25 top1 {nome}"] = bootstrap_cluster((credito_topk(fus, oro, 1) - b)[m], cluster[m], seed=3)
        dif[f"stato-bm25 top1 {nome}"] = bootstrap_cluster((credito_topk(st, oro, 1) - b)[m], cluster[m], seed=4)
    return dif


def stampa(r):
    print(f"\n== {r['titolo']} (n={r['n']}) ==  top-1 / top-3 con IC95 (cluster)")
    print(f"  BM25 documento           top-1 {fmt(r['bm25'][1])}   top-3 {fmt(r['bm25'][3])}")
    for chiave, etichetta in (("stato", "stato"), ("fusione", "RRF 1:1 BM25+stato"), ("stato_norm", "[non primaria] stato/||S||^2"), ("fusione_norm", "[non primaria] RRF con stato/||S||^2")):
        for nome in NOMI_LAYER:
            v = r[chiave][nome]
            print(f"  {etichetta:36s} {nome:6s} top-1 {fmt(v[1])}   top-3 {fmt(v[3])}")


# ------------------------------------------------------------------ fase train


def fase_train():
    import torch

    from ar.train import data as D

    t_ini = time.perf_counter()
    sha = hashlib.sha256(COPPIE.read_bytes()).hexdigest()
    if sha != SHA_COPPIE:
        raise SystemExit(f"coppie.jsonl modificato: {sha}")
    righe = [json.loads(r) for r in COPPIE.read_text("utf-8").splitlines() if r.strip()]
    pool = doc_pool_train()
    assert len(pool) == 344, len(pool)
    assert all(r["doc_id"] in set(pool) for r in righe), "documento oro fuori dal pool di 344"
    print(f"coppie {len(righe)} (SHA ok), pool di routing {len(pool)} documenti", flush=True)
    tutti = sorted(json.loads((HIDDEN_TRAIN / "manifest.json").read_text("utf-8"))["documenti"])
    assert set(pool) <= set(tutti)
    # stati su GPU per i 348 (le coppie negative possono pescare fuori dal pool di 344)
    S, infos = carica_stati(tutti)
    col = {d: i for i, d in enumerate(tutti)}
    colpool = np.array([col[d] for d in pool])
    sf = sfondo()
    print(f"sfondo: {len(sf)} domande su {len({x['doc_id'] for x in sf})} documenti", flush=True)

    bb, tok = carica_modello()
    qs = codifica_q(bb, tok, [r["domanda"] for r in righe] + [x["question"] for x in sf])
    E = energie(qs, S)  # [400, 348, 9]
    Eq, Ebg = E[: len(righe)], E[len(righe) :]
    fro = frobenius(S)  # [348, 9]
    s = punteggi_s(Eq, Ebg)
    sN = punteggi_s(Eq / fro[None], Ebg / fro[None])
    s10, sN10 = con_media_layer(s), con_media_layer(sN)

    # coppie: oro contro negativo (d)
    i_oro = np.array([col[r["doc_id"]] for r in righe])
    i_neg = np.array([col[r["neg_altro_doc"]["doc"]] for r in righe])
    cluster = np.array([hash_stabile(r["doc_id"]) for r in righe])
    ar_ = np.arange(len(righe))
    coppia = {}
    for chiave, M in (("stato", s10), ("stato_norm", sN10)):
        coppia[chiave] = {}
        for j, nome in enumerate(NOMI_LAYER):
            v = (M[ar_, i_oro, j] > M[ar_, i_neg, j]).astype(float) + 0.5 * (M[ar_, i_oro, j] == M[ar_, i_neg, j])
            coppia[chiave][nome] = bootstrap_cluster(v, cluster)
    # routing sui 344
    oro_p = np.array([pool.index(r["doc_id"]) for r in righe])
    bmdoc = DocBM25(RADICE / "data" / "extracted")
    bm = np.stack([bmdoc.punteggi(r["domanda"])[[bmdoc.pos[d] for d in pool]] for r in righe])
    s10p, sN10p = s10[:, colpool], sN10[:, colpool]
    res = analizza(s10p, sN10p, bm, oro_p, cluster, None, None, pool, "train: routing su 344 documenti")
    res["accuratezza_a_coppie_oro_vs_altro_doc"] = coppia

    # scelta del layer: top-1 piu' alto sulle coppie di train; a parita' la media (REGOLA FISSATA PRIMA)
    top1 = np.array([credito_topk(s10p[:, :, j], oro_p, 1).sum() for j in range(len(LAYERS))])
    mx = top1.max()
    migliori = [i for i in range(len(LAYERS)) if abs(top1[i] - mx) < 1e-9]
    if len(migliori) == 1:
        scelto, motivo = f"L{LAYERS[migliori[0]]}", "layer col top-1 di routing piu' alto sulle coppie di train"
    else:
        scelto, motivo = "media", f"parita' tra {[f'L{LAYERS[i]}' for i in migliori]}: media dei layer"
    scelta = {
        "scelto": scelto,
        "motivo": motivo,
        "regola": "il layer col top-1 di routing piu' alto sulle coppie di train; a parita' la media dei layer",
        "top1_routing_train_per_layer": {f"L{LAYERS[i]}": round(float(top1[i]) / len(righe), 4) for i in range(len(LAYERS))},
        "top1_routing_train_media_layer": round(float(credito_topk(s10p[:, :, 9], oro_p, 1).mean()), 4),
        "sha256_coppie": sha,
        "n_coppie": len(righe),
        "pool": len(pool),
        "scritto": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "scelta_layer.json").write_text(json.dumps(scelta, ensure_ascii=False, indent=1), "utf-8")
    print("SCELTA:", json.dumps(scelta, ensure_ascii=False), flush=True)

    # terzili e copertura (posizione dell'oro); per il layer scelto e per BM25/fusione
    pos_rel, coperto, lunghi = [], [], []
    for r, inf in zip(righe, [infos[col[r["doc_id"]]] for r in righe], strict=True):
        testo = D.leggi_testo(r["doc_id"])
        c0 = r["span_oro"][0]
        pos_rel.append(c0 / max(1, len(testo)))
        coperto.append(pos_oro_token(HIDDEN_TRAIN, r["doc_id"], c0) >= inf["inizio"])
        lunghi.append(inf["inizio"] > 0)
    pos_rel, coperto, lunghi = np.array(pos_rel), np.array(coperto), np.array(lunghi)
    j = 9 if scelto == "media" else LAYERS.index(int(scelto[1:]))
    punti = {"bm25": bm, f"stato[{scelto}]": s10p[:, :, j], f"fusione[{scelto}]": rrf_doc(bm, s10p[:, :, j])}
    res["terzili"] = per_terzile(punti, oro_p, cluster, pos_rel, coperto)
    res["documenti_oltre_limite"] = {
        "n_coppie_con_documento_oltre_262144": int(lunghi.sum()),
        "n_coppie_con_oro_non_coperto": int((~coperto).sum()),
    }
    res["per_lunghezza"] = per_terzile(
        {k: v for k, v in punti.items()}, oro_p, cluster, np.where(lunghi, 0.9, 0.1), coperto
    )
    res["differenze_appaiate"] = diff_appaiate(bm, punti[f"stato[{scelto}]"], punti[f"fusione[{scelto}]"], oro_p, cluster, pos_rel)
    res["scelta"] = scelta
    res["secondi"] = round(time.perf_counter() - t_ini, 1)
    (OUT / "risultati_train.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), "utf-8")
    np.savez_compressed(
        OUT / "energie_train.npz", E=E, frob=fro, doc_ids=np.array(tutti), pool=np.array(pool),
        qid=np.array([r["qid"] for r in righe]), qid_sfondo=np.array([x["qid"] for x in sf]), layers=np.array(LAYERS),
    )
    stampa(res)
    print("\naccuratezza a coppie (oro vs neg_altro_doc):")
    for chiave in ("stato", "stato_norm"):
        print("  ", chiave, {n: fmt(v) for n, v in coppia[chiave].items()})
    print("terzili:", json.dumps(res["terzili"], default=float)[:3000])
    print("differenze appaiate (train):", {k: fmt(v) for k, v in res["differenze_appaiate"].items()})
    print("oltre limite:", res["documenti_oltre_limite"])
    print(f"tempo {res['secondi']}s, VRAM picco {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def hash_stabile(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


# ------------------------------------------------------------------ fase dev1


def fase_dev1():
    import torch

    from ar.train import data as D
    from oracolo_pool import valide_grande

    t_ini = time.perf_counter()
    sc_path = OUT / "scelta_layer.json"
    if not sc_path.is_file():
        raise SystemExit("scelta_layer.json assente: prima la fase train")
    if (OUT / "risultati_dev1.json").is_file():
        raise SystemExit("dev1 si guarda UNA volta: risultati_dev1.json esiste gia'")
    scelta = json.loads(sc_path.read_text("utf-8"))
    scelto = scelta["scelto"]
    print("configurazione bloccata:", json.dumps(scelta, ensure_ascii=False), flush=True)
    ammesse = valide_grande(
        RADICE / "data/synth-v2/dev-p4-valida-dev1/valide.jsonl", RADICE / "data/synth-v2/basi.json", "dev"
    )
    dom = [
        r for r in map(json.loads, (RADICE / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl").read_text("utf-8").splitlines())
        if r["qid"] in ammesse
    ]
    assert len(dom) == 499, len(dom)
    docs = sorted(json.loads((HIDDEN_DEV / "manifest.json").read_text("utf-8"))["documenti"])
    col = {d: i for i, d in enumerate(docs)}
    S, infos = carica_stati(docs)
    sf = sfondo()
    bb, tok = carica_modello()
    qs = codifica_q(bb, tok, [r["question"] for r in dom] + [x["question"] for x in sf])
    E = energie(qs, S)
    Eq, Ebg = E[: len(dom)], E[len(dom) :]
    fro = frobenius(S)
    s10 = con_media_layer(punteggi_s(Eq, Ebg))
    sN10 = con_media_layer(punteggi_s(Eq / fro[None], Ebg / fro[None]))
    oro = np.array([col[r["doc_id"]] for r in dom])
    cluster = np.array([hash_stabile(r["doc_id"]) for r in dom])
    bmdoc = DocBM25(RADICE / "data" / "extracted")
    cols_bm = [bmdoc.pos[d] for d in docs]
    bm_grezzo = np.stack([bmdoc.punteggi(r["question"]) for r in dom])  # [499, 488]
    bm = bm_grezzo[:, cols_bm]
    res = analizza(s10, sN10, bm, oro, cluster, None, None, docs, "dev1: routing su 51 documenti (499 valide)")

    pos_rel, coperto, lunghi = [], [], []
    for r in dom:
        testo = D.leggi_testo(r["doc_id"])
        c0 = r["answer_char_spans"][0][0]
        pos_rel.append(c0 / max(1, len(testo)))
        inf = infos[col[r["doc_id"]]]
        coperto.append(pos_oro_token(HIDDEN_DEV, r["doc_id"], c0) >= inf["inizio"])
        lunghi.append(inf["inizio"] > 0)
    pos_rel, coperto, lunghi = np.array(pos_rel), np.array(coperto), np.array(lunghi)
    j = 9 if scelto == "media" else LAYERS.index(int(scelto[1:]))
    st = s10[:, :, j]
    fus = rrf_doc(bm, st)
    punti = {"bm25": bm, f"stato[{scelto}]": st, f"fusione[{scelto}]": fus}
    res["terzili"] = per_terzile(punti, oro, cluster, pos_rel, coperto)
    res["per_lunghezza"] = per_terzile(punti, oro, cluster, np.where(lunghi, 0.9, 0.1), coperto)
    res["documenti_oltre_limite"] = {
        "n_documenti_dev_oltre_262144": int(sum(1 for i in infos if i["inizio"] > 0)),
        "n_domande_con_documento_oltre": int(lunghi.sum()),
        "n_domande_con_oro_non_coperto": int((~coperto).sum()),
    }
    dif = diff_appaiate(bm, st, fus, oro, cluster, pos_rel)
    res["differenze_appaiate"] = dif
    # controllo sul BM25: pool di 51 contro 488 documenti
    res["bm25_top1_pool_488"] = float(
        credito_topk(bm_grezzo, np.array([bmdoc.pos[docs[i]] for i in oro]), 1).mean()
    )
    res["scelta"] = scelta
    res["secondi"] = round(time.perf_counter() - t_ini, 1)
    (OUT / "risultati_dev1.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), "utf-8")
    (OUT / "dev1_guardato.json").write_text(
        json.dumps({"scritto": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "scelta_layer_sha256": hashlib.sha256(sc_path.read_bytes()).hexdigest()}, indent=1), "utf-8"
    )

    lsm = lambda M: np.stack([log_softmax_prior(r) for r in M])
    np.savez_compressed(
        OUT / "punteggi_doc_dev1.npz",
        qid=np.array([r["qid"] for r in dom]),
        doc_ids=np.array(docs),
        doc_oro=np.array([docs[i] for i in oro]),
        stato_lsm=lsm(st),
        bm25_lsm_prod=np.stack([log_softmax_prior(r)[cols_bm] for r in bm_grezzo]),
        bm25_lsm_pool=lsm(bm),
        stato_s_scelto=st,
        stato_s_per_layer=s10[:, :, :9],
        layer_scelto=np.array(scelto),
        layers=np.array(LAYERS),
        nota=np.array(
            "stato_lsm = log_softmax_prior(s) (s/std su 51 doc, poi log-softmax: stessa forma del prior di produzione); "
            "bm25_lsm_prod = log_softmax_prior sui 488 documenti estratti, poi colonne dei 51 dev (come sistema_finale); "
            "bm25_lsm_pool = log_softmax_prior ristretto ai 51; stato_s_per_layer = s grezzo per i 9 layer"
        ),
    )
    stampa(res)
    print("\nterzili:", json.dumps(res["terzili"], default=float))
    print("\ndifferenze appaiate:", {k: fmt(v) for k, v in dif.items()})
    print("oltre limite:", res["documenti_oltre_limite"], "| BM25 top-1 su pool 488:", round(res["bm25_top1_pool_488"], 4))
    print(f"tempo {res['secondi']}s")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fase", choices=("train", "dev1"), required=True)
    a = p.parse_args(argv)
    print("priorita' processo (letta):", _priorita_processo(), flush=True)
    from sonda3_stati import guardia_gpu

    guardia_gpu("sonda3_valuta")
    OUT.mkdir(parents=True, exist_ok=True)
    {"train": fase_train, "dev1": fase_dev1}[a.fase]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
