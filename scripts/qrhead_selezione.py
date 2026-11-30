"""Cancello B della PREREG QRHead: selezione delle teste (ICR) su domande di TRAINING.

Esempi: una domanda valida per documento di training (``data/synth-v2/train-v2-valide.jsonl`` unita per qid ai
``train-p4t-luna-full-*``), ritaglio di ~8K token che contiene lo span oro (seme fisso). Mai dev1, mai la
fetta interna, mai esterni. Scelte libere in ``runs/2026-11-27-qrhead/costanti_congelate.json``.

Scrive in ``runs/2026-11-27-qrhead/``:
  esempi_teste.jsonl       l'elenco degli esempi (qid, documento, ritaglio, span nel ritaglio, meta')
  qrheads.parquet          classifica delle 48 teste (massa ICR media, errore standard, layer, rango, top16)
  per_esempio.npy          matrice [n_esempi, 48] delle masse
  risultati_teste.json     Jaccard fra le meta', layer delle teste, byte/token, tempi, avvisi

Uso (GPU libera):
  .venv/Scripts/python.exe -X utf8 scripts/qrhead_selezione.py [--n 200]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

USCITA = RADICE / "runs" / "2026-11-27-qrhead"
COSTANTI = json.loads((USCITA / "costanti_congelate.json").read_text(encoding="utf-8"))
SEME = COSTANTI["cancello_B"]["seme"]
N_ESEMPI = COSTANTI["cancello_B"]["n_esempi"]
TOKEN_CONTESTO = COSTANTI["cancello_B"]["token_contesto"]
K = COSTANTI["cancello_B"]["k"]
SOGLIA_JACCARD = COSTANTI["cancello_B"]["soglia_jaccard"]
SPAN_MAX_TOKEN = 4096  # span di risposta piu' lunghi di cosi' non entrano (nessuno li ha, ma e' dichiarato)


def domande_idonee():
    """``{doc_id: [record con span]}``: valide, puntuale/tabella, documenti di training."""
    from ar.train import data as D

    giudizi = {r["qid"]: r for r in D.leggi_jsonl(RADICE / "data/synth-v2/train-v2-valide.jsonl")}
    split = D.split_dei_documenti()
    per_doc: dict[str, list[dict]] = {}
    visti = set()
    for t in D.TIPI_AMMESSI:
        p = RADICE / f"data/synth-v2/train-p4t-luna-full-{t}/train-p4t-luna-full-{t}.jsonl"
        for r in D.leggi_jsonl(p):
            q = (giudizi.get(r["qid"]) or {}).get("qualita")
            if not isinstance(q, dict) or q.get("risponde") != "si" or q.get("ambigua") == "si":
                continue
            if split.get(r["doc_id"]) != "train" or r["qid"] in visti or not r.get("answer_char_spans"):
                continue
            visti.add(r["qid"])
            per_doc.setdefault(r["doc_id"], []).append(r)
    return per_doc


def costruisci_esempi(tok, per_doc, n_max: int, scarti: dict):
    """Elenco ordinato (seme fisso) di esempi, uno per documento, fino a ``n_max`` (o tutti i documenti)."""
    from ar.train import data as D

    docs = sorted(per_doc)
    random.Random(SEME).shuffle(docs)
    out = []
    for doc in docs:
        if len(out) >= n_max:
            break
        testo = D.leggi_testo(doc)
        ids, off = D.tokenizza_documento(tok, testo)
        qs = sorted(per_doc[doc], key=lambda r: r["qid"])
        random.Random(f"{SEME}:{doc}").shuffle(qs)
        scelto = None
        for r in qs:
            cs, ce = r["answer_char_spans"][0]
            sp = D.span_in_token(off, int(cs), int(ce))
            if sp is None:
                scarti["senza_span_token"] = scarti.get("senza_span_token", 0) + 1
                continue
            if not D.coincide(testo, off, sp, r["answer_texts"][0]):
                scarti["span_non_coincide"] = scarti.get("span_non_coincide", 0) + 1
                continue
            if sp[1] - sp[0] > SPAN_MAX_TOKEN:
                scarti["span_troppo_lungo"] = scarti.get("span_troppo_lungo", 0) + 1
                continue
            scelto = (r, sp)
            break
        if scelto is None:
            scarti["documento_senza_esempio"] = scarti.get("documento_senza_esempio", 0) + 1
            continue
        r, (a, b) = scelto
        n = len(ids)
        if n <= TOKEN_CONTESTO:
            c0, c1 = 0, n
        else:
            lo, hi = max(0, b - TOKEN_CONTESTO), min(a, n - TOKEN_CONTESTO)
            c0 = random.Random(f"{SEME}:ritaglio:{r['qid']}").randint(lo, hi)
            c1 = c0 + TOKEN_CONTESTO
        out.append(
            {
                "ordine": len(out),
                "qid": r["qid"],
                "doc_id": doc,
                "type": r["type"],
                "lingua": r.get("lingua"),
                "question": r["question"],
                "n_token_documento": n,
                "ritaglio_token": [c0, c1],
                "span_nel_ritaglio": [a - c0, b - c0],
                "span_car": [int(r["answer_char_spans"][0][0]), int(r["answer_char_spans"][0][1])],
                "_ids": ids[c0:c1].copy(),
            }
        )
    return out


def jaccard_meta(masse: np.ndarray, teste, k: int):
    from ar.teacher.qrhead import jaccard, select_heads, tabella_teste

    n = masse.shape[0]
    h = n // 2
    a = select_heads(tabella_teste(masse[:h], teste), k)
    b = select_heads(tabella_teste(masse[h:], teste), k)
    return jaccard(a, b), a, b


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=N_ESEMPI)
    p.add_argument("--n-estensione", type=int, default=400)
    p.add_argument("--solo-esempi", action="store_true", help="costruisce e salva l'elenco, senza GPU")
    a = p.parse_args(argv)

    from sistema_finale import _priorita_processo

    priorita = _priorita_processo()
    print("priorita' processo (letta):", priorita, flush=True)

    import dataclasses

    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.train import data as D

    cfg = ar.config.load(RADICE / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    per_doc = domande_idonee()
    print(f"documenti di training con domande valide: {len(per_doc)}", flush=True)

    # ---- disgiunzioni -------------------------------------------------------------------------------
    split = D.split_dei_documenti()
    dev1 = {r["doc_id"] for r in D.leggi_jsonl(RADICE / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl")}
    fetta = json.loads((RADICE / "data/slice-interna/split.json").read_text(encoding="utf-8"))
    doc_fetta = set()

    def raccogli(x):
        if isinstance(x, str) and len(x) == 16:
            doc_fetta.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                raccogli(v)
        elif isinstance(x, list):
            for v in x:
                raccogli(v)

    raccogli(fetta)
    assert all(split[d] == "train" for d in per_doc)
    assert not (set(per_doc) & dev1), "documenti di dev1 fra gli esempi"
    assert not (set(per_doc) & doc_fetta), "documenti della fetta interna fra gli esempi"

    scarti: dict = {}
    t0 = time.perf_counter()
    def salva_elenco(lista):
        assert len({e["doc_id"] for e in lista}) == len(lista)
        with (USCITA / "esempi_teste.jsonl").open("w", encoding="utf-8") as f:
            for e in lista:
                f.write(json.dumps({k: v for k, v in e.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")

    esempi = costruisci_esempi(tok, per_doc, a.n, scarti)
    print(f"esempi costruiti: {len(esempi)} (scarti {scarti}) in {time.perf_counter() - t0:.0f} s", flush=True)
    salva_elenco(esempi)
    if a.solo_esempi:
        return 0

    from ar.model.backbone import Backbone
    from ar.teacher.qrhead import (
        TUTTE_LE_TESTE,
        esempio_da_testo,
        jaccard,
        select_heads,
        tabella_teste,
    )

    bcfg = dataclasses.replace(cfg.backbone, layer=24)
    bb = Backbone(bcfg, device="cuda", attn_impl="sdpa")

    def esegui(lotto):
        from ar.teacher.qrhead import score_heads

        ex = [
            esempio_da_testo(tok, e["_ids"], e["question"], e["span_nel_ritaglio"], meta={"qid": e["qid"]})
            for e in lotto
        ]
        t = time.perf_counter()
        df = score_heads(
            bb,
            ex,
            progresso=lambda i, n: print(f"  esempio {i}/{n} ({time.perf_counter() - t:.0f} s)", flush=True)
            if i % 20 == 0
            else None,
        )
        return df.attrs["per_esempio"], df.attrs["tempi"], df["n_scartati"].sort_index().to_numpy()

    # df ordinato per rango: per ricostruire le colonne in ordine TUTTE_LE_TESTE serve per_esempio (gia' in quell'ordine)
    esiti: dict = {"priorita_processo": priorita, "costanti": COSTANTI, "scarti_costruzione": scarti}
    t_tot = time.perf_counter()
    prima = esempi[: a.n]
    masse1, tempi1, _ = esegui(prima)
    j1, top_a, top_b = jaccard_meta(masse1, TUTTE_LE_TESTE, K)
    esiti["fase1"] = {"n_esempi": len(prima), "jaccard_meta": j1, "top16_prima_meta": top_a, "top16_seconda_meta": top_b, "tempi": tempi1}
    print(f"fase 1: {len(prima)} esempi, Jaccard top-{K} fra le meta': {j1:.3f}", flush=True)
    masse = masse1
    tempi = tempi1
    if j1 < SOGLIA_JACCARD:
        scarti2: dict = {}
        tutti = costruisci_esempi(tok, per_doc, a.n_estensione, scarti2)
        assert [e["qid"] for e in tutti[: len(prima)]] == [e["qid"] for e in prima]
        esempi = tutti
        salva_elenco(esempi)
        esiti["scarti_costruzione_estensione"] = scarti2
        resto = esempi[len(prima) :]
        masse2, tempi2, _ = esegui(resto)
        masse = np.vstack([masse1, masse2])
        tempi = {k: tempi1[k] + tempi2[k] for k in tempi1}
        j2, top_a, top_b = jaccard_meta(masse, TUTTE_LE_TESTE, K)
        esiti["fase2_estensione"] = {"n_esempi": len(masse), "jaccard_meta": j2, "top16_prima_meta": top_a, "top16_seconda_meta": top_b}
        print(f"fase 2 (estensione): {len(masse)} esempi, Jaccard: {j2:.3f}", flush=True)
        j_finale = j2
    else:
        j_finale = j1

    n_ex = masse.shape[0]
    df = tabella_teste(masse, TUTTE_LE_TESTE)
    top = select_heads(df, K)
    stabile = sorted(set(top_a) & set(top_b))
    usate = top if j_finale >= SOGLIA_JACCARD else stabile
    df["top16"] = [(int(l), int(h)) in set(top) for l, h in zip(df["layer"], df["head"], strict=True)]
    df["top16_prima_meta"] = [(int(l), int(h)) in set(top_a) for l, h in zip(df["layer"], df["head"], strict=True)]
    df["top16_seconda_meta"] = [(int(l), int(h)) in set(top_b) for l, h in zip(df["layer"], df["head"], strict=True)]
    df["stabile"] = [(int(l), int(h)) in set(stabile) for l, h in zip(df["layer"], df["head"], strict=True)]
    try:
        df.to_parquet(USCITA / "qrheads.parquet", index=False)
        formato = "parquet"
    except Exception as e:  # pragma: no cover
        df.to_csv(USCITA / "qrheads.csv", index=False)
        formato = f"csv ({type(e).__name__})"
    np.save(USCITA / "per_esempio.npy", masse)

    # Jaccard medio su 200 divisioni casuali (descrittivo)
    rng = np.random.default_rng(0)
    js = []
    for _ in range(200):
        perm = rng.permutation(n_ex)
        h = n_ex // 2
        ja = select_heads(tabella_teste(masse[perm[:h]], TUTTE_LE_TESTE), K)
        jb = select_heads(tabella_teste(masse[perm[h:]], TUTTE_LE_TESTE), K)
        js.append(jaccard(ja, jb))

    layer_top = {}
    for l, _h in top:
        layer_top[l] = layer_top.get(l, 0) + 1
    layer_usate = {}
    for l, _h in usate:
        layer_usate[l] = layer_usate.get(l, 0) + 1
    layer_kv = sorted({l for l, _ in usate})
    byte_token_per_layer = 2 * 256 * 2  # 2 teste KV x head_dim 256 x 2 byte (fp16)
    esiti.update(
        {
            "n_esempi_finali": n_ex,
            "n_documenti": len({e["doc_id"] for e in esempi[:n_ex]}),
            "jaccard_finale": j_finale,
            "jaccard_medio_200_divisioni_casuali": float(np.mean(js)),
            "jaccard_ic_95_divisioni_casuali": [float(np.percentile(js, 2.5)), float(np.percentile(js, 97.5))],
            "soglia": SOGLIA_JACCARD,
            "cancello_B": "PASSA" if j_finale >= SOGLIA_JACCARD else "NON PASSA (si usa l'insieme stabile)",
            "top16": [list(t) for t in top],
            "insieme_usato": [list(t) for t in usate],
            "insieme_usato_e": "top-16" if j_finale >= SOGLIA_JACCARD else "insieme stabile (nelle top-16 di entrambe le meta')",
            "layer_delle_top16": layer_top,
            "layer_dell_insieme_usato": layer_usate,
            "layer_kv_necessari": layer_kv,
            "layer_massimo": max(l for l, _ in usate) if usate else None,
            "byte_per_token_per_layer_fp16": byte_token_per_layer,
            "byte_per_token_K_insieme_usato": byte_token_per_layer * len(layer_kv),
            "byte_per_token_K_top16": byte_token_per_layer * len({l for l, _ in top}),
            "tempi_totali": tempi,
            "token_s_prefill_8K_24_layer": tempi["n_token_prefill"] / tempi["prefill_s"],
            "ms_per_domanda_continuazione_48_teste": 1e3 * tempi["continuazioni_s"] / tempi["n_continuazioni"],
            "secondi_totali": time.perf_counter() - t_tot,
            "formato_classifica": formato,
            "massa_attesa_a_caso_media": float(
                np.mean([(e["span_nel_ritaglio"][1] - e["span_nel_ritaglio"][0]) / (e["ritaglio_token"][1] - e["ritaglio_token"][0]) for e in esempi[:n_ex]])
            ),
        }
    )
    (USCITA / "risultati_teste.json").write_text(json.dumps(esiti, ensure_ascii=False, indent=1), encoding="utf-8")
    print(df.head(20).to_string())
    print(json.dumps({k: esiti[k] for k in ("n_esempi_finali", "jaccard_finale", "cancello_B", "layer_delle_top16", "byte_per_token_K_insieme_usato", "token_s_prefill_8K_24_layer", "ms_per_domanda_continuazione_48_teste")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
