#!/usr/bin/env python
"""Verifica GPU del prefill a blocchi (``ar.model.prefill``): equivalenza, valle, VRAM.

Due modi (richiedono la GPU libera: ``ar.gpu_guard``, nessun job se gira Strata/llama-server).

``--modo equivalenza`` (default): per ogni documento dev a UNA finestra nella cache
``data/hidden/qwen3.5-0.8b-L12`` (sola lettura) si
  1. rifa' il forward unico oggi (``bb.encode``) e lo confronta con la cache: soglia di rumore /
     determinismo (se non e' identico, i confronti sotto vanno letti contro QUESTO numero);
  2. codifica a blocchi (``--blocco``, almeno 3 blocchi) e confronta con la cache e col forward unico
     di oggi, per ogni token: coseno, max |diff| sui canali, errore relativo; aggregati per
     DISTANZA dall'inizio del blocco (un solo stato perso mostra un picco subito dopo il confine);
  3. valle: con la head ``--checkpoint`` (sola lettura) valuta le domande dev di quel documento con
     gli hidden della cache e con quelli nuovi (recall/copertura/rango dell'oro, correlazione dei
     punteggi, accordo dei picchi);
  4. riporta il picco di VRAM del prefill e quello del forward unico.
Gli hidden nuovi si scrivono SOLO in ``--out-dir`` (mai nella cache letta dalla catena).

``--modo grande --doc <id>``: prefill a blocchi di un documento enorme (es. 38687e6731abe1a4, 597881
token): picco di VRAM e tempo per blocco in funzione dei token in cache, ``--oltre-limite`` a scelta
(default finestre). ``--max-token N`` tronca per una prova piu' corta. ``--salva`` scrive anche
l'hidden nel ``--out-dir``.

Uso::

    python scripts/verifica_prefill.py
    python scripts/verifica_prefill.py --modo grande --doc 38687e6731abe1a4 --oltre-limite finestre
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

HIDDEN_DIR = ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12"
DOMANDE_DEV = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
CHECKPOINT = ROOT / "runs" / "2026-11-25-indexer-32k" / "ultimo.pt"
COPIA_L12 = ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
OUT_DEFAULT = ROOT / "runs" / "2026-11-26-verifica-prefill"
# documenti dev a una sola finestra (manifest della cache): 126977 e 109085 token
DOC_DEFAULT = ["0704eff86e303236", "19e41dc5154176f6"]
FRAZIONE_MEMORIA = 0.9
BIN = [0, 1, 2, 4, 8, 16, 64, 256, 1024, 4096, 1 << 62]  # distanza dall'inizio del blocco


def processi_strata() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


# ---------------------------------------------------------------------------- metriche


def metriche_token(nuovo, rif, *, fetta: int = 16384):
    """``(cos, maxabs, rel)`` per token, numpy float64 [N]; ``nuovo``/``rif`` torch [N, H] (CPU)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    cos, mx, rel = [], [], []
    for i in range(0, rif.shape[0], fetta):
        a, b = nuovo[i : i + fetta].float(), rif[i : i + fetta].float()
        d = a - b
        cos.append(F.cosine_similarity(a, b, dim=-1).double())
        mx.append(d.abs().amax(dim=-1).double())
        rel.append((d.norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).double())
    cat = lambda x: torch.cat(x).numpy() if x else np.zeros(0)  # noqa: E731
    return cat(cos), cat(mx), cat(rel)


def distanza_dal_blocco(n: int, piano: list[tuple[int, int]]):
    import numpy as np

    d = np.empty(n, dtype=np.int64)
    for a, b in piano:
        d[a:b] = np.arange(b - a)
    return d


def tabella_per_distanza(cos, mx, rel, dist) -> list[dict]:
    import numpy as np

    righe = []
    for lo, hi in zip(BIN[:-1], BIN[1:], strict=True):
        sel = (dist >= lo) & (dist < hi)
        if not sel.any():
            continue
        righe.append(
            {
                "da": lo,
                "a": None if hi >= 1 << 60 else hi,
                "n": int(sel.sum()),
                "1-cos_medio": float(np.mean(1 - cos[sel])),
                "1-cos_max": float(np.max(1 - cos[sel])),
                "maxabs_medio": float(np.mean(mx[sel])),
                "maxabs_p99": float(np.percentile(mx[sel], 99)),
                "maxabs_max": float(np.max(mx[sel])),
                "rel_medio": float(np.mean(rel[sel])),
            }
        )
    return righe


def riassunto(cos, mx, rel) -> dict:
    import numpy as np

    return {
        "cos_medio": float(np.mean(cos)),
        "cos_min": float(np.min(cos)),
        "maxabs_medio": float(np.mean(mx)),
        "maxabs_max": float(np.max(mx)),
        "rel_medio": float(np.mean(rel)),
        "rel_max": float(np.max(rel)),
    }


def stampa_tabella(titolo: str, righe: list[dict]) -> None:
    print(f"\n{titolo}")
    print(
        f"{'dist da inizio blocco':>22s} {'n':>8s} {'1-cos medio':>12s} {'1-cos max':>10s} "
        f"{'maxabs medio':>13s} {'p99':>8s} {'max':>8s} {'rel medio':>10s}"
    )
    for r in righe:
        intervallo = f"[{r['da']}, {r['a'] if r['a'] is not None else 'fine'})"
        print(
            f"{intervallo:>22s} {r['n']:8d} {r['1-cos_medio']:12.2e} {r['1-cos_max']:10.2e} "
            f"{r['maxabs_medio']:13.4f} {r['maxabs_p99']:8.4f} {r['maxabs_max']:8.4f} "
            f"{r['rel_medio']:10.2e}"
        )


def rapporto_picco(righe: list[dict]) -> float | None:
    """(1-cos medio per distanza < 4) / (1-cos medio per distanza >= 1024): >> 1 = stato perso."""
    vicino = [r for r in righe if r["a"] is not None and r["a"] <= 4]
    lontano = [r for r in righe if r["da"] >= 1024]
    if not vicino or not lontano:
        return None
    nv = sum(r["n"] for r in vicino)
    nl = sum(r["n"] for r in lontano)
    mv = sum(r["1-cos_medio"] * r["n"] for r in vicino) / nv
    ml = sum(r["1-cos_medio"] * r["n"] for r in lontano) / nl
    return mv / max(ml, 1e-30)


# ---------------------------------------------------------------------------- valle


def confronto_a_valle(head, cfg, doc_id, domande_doc, hq, dir_stored, dir_nuova, estrazioni, dev):
    """Recall/copertura con gli hidden della cache vs i nuovi, stessa head, stesse domande."""
    import numpy as np
    import torch

    from ar.train import eval_rapida as E

    corpus_s = E.CorpusDev.carica(dir_stored, [doc_id], estrazioni)
    corpus_n = E.CorpusDev.carica(dir_nuova, [doc_id], estrazioni, verifica_manifest=False)
    righe_s = E.valuta(
        head, dir_stored, domande_doc, hidden_domande=hq, corpus=corpus_s, device=dev
    )
    righe_n = E.valuta(head, dir_nuova, domande_doc, hidden_domande=hq, corpus=corpus_n, device=dev)
    chiavi = [k for k in righe_s[0] if k.startswith(("recall@", "copertura@"))]
    medie = {
        k: {
            "cache": float(np.mean([r[k] for r in righe_s])),
            "nuovo": float(np.mean([r[k] for r in righe_n])),
        }
        for k in chiavi
    }
    rango_s = [r["rango_oro"] for r in righe_s]
    rango_n = [r["rango_oro"] for r in righe_n]
    uguali = sum(a == b for a, b in zip(rango_s, rango_n, strict=True))

    # punteggi per token e picchi: correlazione e accordo della prima finestra / delle prime 5
    dt = E._param_dtype(head)
    keys_s = E.calcola_keys(head, corpus_s, dev)
    keys_n = E.calcola_keys(head, corpus_n, dev)
    validi = torch.from_numpy(~corpus_s.esclusi).to(dev)
    lo, hi = E.indici_smoothing(corpus_s.limiti, E.SMOOTHING, dev)
    corr, diff_max, top1, sovrap5 = [], [], [], []
    with torch.no_grad():
        for q in domande_doc:
            h, inizio = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            qq, ww = qq[inizio:].float(), ww[inizio:].float()
            sc_s = E.punteggi_token(head, qq, ww, keys_s)
            sc_n = E.punteggi_token(head, qq, ww, keys_n)
            v = validi
            corr.append(float(np.corrcoef(sc_s[v].cpu().numpy(), sc_n[v].cpu().numpy())[0, 1]))
            diff_max.append(float((sc_s - sc_n).abs().max()))
            f_s = E.scegli_finestre(E.smussa(sc_s, validi, lo, hi), corpus_s.limiti, E.FINESTRA, 5)
            f_n = E.scegli_finestre(E.smussa(sc_n, validi, lo, hi), corpus_s.limiti, E.FINESTRA, 5)
            top1.append(float(f_s[0][1] == f_n[0][1]) if f_s and f_n else 0.0)
            tok_s = {t for _, a, b, *_ in f_s for t in range(a, b)}
            tok_n = {t for _, a, b, *_ in f_n for t in range(a, b)}
            sovrap5.append(len(tok_s & tok_n) / max(1, len(tok_s | tok_n)))
    return {
        "n_domande": len(domande_doc),
        "medie": medie,
        "rango_oro_uguale": f"{uguali}/{len(domande_doc)}",
        "correlazione_punteggi_media": float(np.mean(corr)),
        "correlazione_punteggi_min": float(np.min(corr)),
        "diff_punteggio_max": float(np.max(diff_max)),
        "picco_top1_uguale": float(np.mean(top1)),
        "iou_top5_finestre_media": float(np.mean(sovrap5)),
    }


# ---------------------------------------------------------------------------- modi


def modo_equivalenza(a, bb, tok, cfg, dev) -> dict:
    import numpy as np
    import torch

    from ar.indexer.head import IndexerHead
    from ar.model import prefill as PF
    from ar.train import data as D
    from ar.train import eval_rapida as E
    from ar.train import hidden as H

    out_dir = Path(a.out_dir)
    manifest = H.leggi_manifest(a.hidden_dir).get("documenti", {})
    domande = D.leggi_jsonl(a.domande)
    cache = D.CacheDocumenti(tok, estrazioni=a.estrazioni)

    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st) if isinstance(st, dict) else st)
    head.eval()

    report: dict = {"documenti": {}, "blocchi": a.blocco}
    for d in a.doc:
        voce = manifest.get(d)
        if voce is None or voce.get("n_finestre") != 1:
            raise SystemExit(
                f"{d}: non e' un documento a una finestra nella cache ({voce and voce.get('n_finestre')})"
            )
        doc = cache.get(d)
        n = len(doc.ids)
        if n != voce["n_token"]:
            raise SystemExit(
                f"{d}: {n} token ora, {voce['n_token']} in cache: tokenizzazione diversa"
            )
        off_cache = H.leggi_offsets(a.hidden_dir, d)
        if not np.array_equal(off_cache, doc.offsets):
            raise SystemExit(f"{d}: offsets diversi dalla cache")
        stored = H.a_torch_bf16(H.leggi_hidden(a.hidden_dir, d))  # bf16 CPU
        rep_doc: dict = {"n_token": n}
        print(f"\n=== {d}: {n} token ===", flush=True)

        # 1) forward unico di oggi: rumore / determinismo
        singolo = None
        if not a.senza_singolo:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            x = torch.from_numpy(doc.ids.astype(np.int64)).unsqueeze(0).to(dev)
            singolo = bb.encode(x)[0].cpu()
            torch.cuda.synchronize()
            rep_doc["forward_unico"] = {
                "secondi": round(time.perf_counter() - t0, 1),
                "picco_MiB": round(torch.cuda.max_memory_allocated() / 2**20),
            }
            del x
            torch.cuda.empty_cache()
            c, m, r = metriche_token(singolo, stored)
            rep_doc["forward_unico_vs_cache"] = riassunto(c, m, r)
            print(
                "forward unico oggi vs cache:",
                json.dumps(rep_doc["forward_unico_vs_cache"]),
                "| picco",
                rep_doc["forward_unico"]["picco_MiB"],
                "MiB",
                flush=True,
            )

        # 2) prefill a blocchi
        torch.cuda.empty_cache()
        h, stats = PF.codifica_a_blocchi_con_stats(
            bb, doc.ids, blocco=a.blocco, attenzione=a.attenzione, oltre_limite="errore"
        )
        rep_doc["prefill"] = stats.a_dict()
        print(
            f"prefill: {stats.n_blocchi} blocchi da {a.blocco}, {stats.secondi:.1f} s, "
            f"picco {stats.picco_MiB:.0f} MiB, attenzione {stats.attenzione}",
            flush=True,
        )
        if stats.n_blocchi < 3:
            print("ATTENZIONE: meno di 3 blocchi, il test e' debole (abbassa --blocco)")
        piano = PF.piano_blocchi(n, a.blocco)
        dist = distanza_dal_blocco(n, piano)
        for nome, rif in (("cache", stored), ("forward_unico", singolo)):
            if rif is None:
                continue
            c, m, r = metriche_token(h, rif)
            righe = tabella_per_distanza(c, m, r, dist)
            rep_doc[f"prefill_vs_{nome}"] = {
                "riassunto": riassunto(c, m, r),
                "per_distanza": righe,
                "rapporto_picco": rapporto_picco(righe),
            }
            print(f"\nprefill vs {nome}: {json.dumps(riassunto(c, m, r))}")
            stampa_tabella(f"per distanza dall'inizio del blocco (vs {nome})", righe)
            print(f"rapporto picco (1-cos vicino/lontano): {rapporto_picco(righe)}")
            # i confini peggiori
            blocco_c = {}
            for k, (x0, x1) in enumerate(piano[1:], 1):
                s = slice(x0, min(x0 + 8, x1))
                blocco_c[k] = float(np.mean(1 - c[s]))
            peggiori = sorted(blocco_c.items(), key=lambda kv: -kv[1])[:3]
            rep_doc[f"prefill_vs_{nome}"]["confini_peggiori"] = peggiori
            print("confini peggiori (indice blocco, 1-cos medio dei primi 8 token):", peggiori)

        # 3) valle: scrivo SOLO nella cartella di verifica
        dir_nuova = out_dir / f"hidden-b{a.blocco}"
        dir_nuova.mkdir(parents=True, exist_ok=True)
        H.scrivi_npy_atomico(dir_nuova / f"{d}.npy", H.da_torch_bf16(h.to(torch.bfloat16)))
        H.scrivi_npy_atomico(dir_nuova / f"{d}.offsets.npy", doc.offsets.astype(np.int32))
        doms = [q for q in domande if q["doc_id"] == d]
        if a.max_domande:
            doms = doms[: a.max_domande]
        hq = E.domande_in_cache(Path(a.hidden_dir) / "domande.pt", doms)  # sola lettura
        if hq is None:
            print("cache delle domande mancante: salto la valle")
        elif doms:
            rep_doc["valle"] = confronto_a_valle(
                head, cfg, d, doms, hq, a.hidden_dir, dir_nuova, a.estrazioni, dev
            )
            print("\nvalle (cache vs nuovo):", json.dumps(rep_doc["valle"], indent=1), flush=True)
        report["documenti"][d] = rep_doc
        del h, stored, singolo
        torch.cuda.empty_cache()
    return report


def modo_grande(a, bb, tok, dev) -> dict:
    import torch

    from ar.model import prefill as PF
    from ar.train import data as D
    from ar.train import hidden as H

    d = a.doc[0]
    cache = D.CacheDocumenti(tok, estrazioni=a.estrazioni)
    doc = cache.get(d)
    ids = doc.ids[: a.max_token] if a.max_token else doc.ids
    print(
        f"{d}: {len(ids)} token (di {len(doc.ids)}), blocco {a.blocco}, "
        f"oltre_limite={a.oltre_limite}",
        flush=True,
    )
    torch.cuda.empty_cache()
    h, stats = PF.codifica_a_blocchi_con_stats(
        bb,
        ids,
        blocco=a.blocco,
        attenzione=a.attenzione,
        oltre_limite=a.oltre_limite,
        finestra_max=a.finestra_max,
        sovrapposizione=a.sovrapposizione,
        progresso=lambda f, t: print(f"  blocco {f}/{t}", flush=True) if f % 8 == 0 else None,
    )
    s = stats.a_dict(dettaglio=True)
    n_b = len(stats.secondi_blocchi)
    print(
        f"\n{len(ids)} token, {stats.n_blocchi} blocchi, {stats.n_flussi} flussi, "
        f"{stats.secondi:.1f} s ({len(ids) / stats.secondi:.0f} tok/s), "
        f"picco {stats.picco_MiB:.0f} MiB, attenzione {stats.attenzione}"
    )
    if n_b >= 3:
        k = [0, n_b // 2, n_b - 1]
        print(
            "blocco (token in cache -> secondi, picco MiB):",
            [
                (stats.token_blocchi[i], stats.secondi_blocchi[i], stats.picco_blocchi_MiB[i])
                for i in k
            ],
        )
    if a.salva:
        out = Path(a.out_dir) / "hidden-grande"
        out.mkdir(parents=True, exist_ok=True)
        H.scrivi_npy_atomico(out / f"{d}.npy", H.da_torch_bf16(h))
        print("hidden scritto in", out)
    return {"doc": d, "n_token": len(ids), "oltre_limite": a.oltre_limite, "stats": s}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--modo", choices=("equivalenza", "grande"), default="equivalenza")
    p.add_argument("--doc", nargs="*", default=None, help=f"default {DOC_DEFAULT} (equivalenza)")
    p.add_argument("--blocco", type=int, default=8192)
    p.add_argument("--attenzione", choices=("auto", "sdpa", "manuale", "nativa"), default="auto")
    p.add_argument(
        "--hidden-dir", default=str(HIDDEN_DIR), help="cache da confrontare (SOLA LETTURA)"
    )
    p.add_argument("--domande", default=str(DOMANDE_DEV))
    p.add_argument("--checkpoint", default=str(CHECKPOINT))
    p.add_argument("--copia", default=str(COPIA_L12))
    p.add_argument("--out-dir", default=str(OUT_DEFAULT))
    p.add_argument("--estrazioni", default=None)
    p.add_argument("--senza-singolo", action="store_true", help="salta il forward unico di oggi")
    p.add_argument("--max-domande", type=int, default=0, help="0 = tutte le domande del documento")
    p.add_argument(
        "--oltre-limite", choices=("errore", "estrapola", "finestre"), default="finestre"
    )
    p.add_argument("--finestra-max", type=int, default=262144)
    p.add_argument("--sovrapposizione", type=int, default=32768)
    p.add_argument("--max-token", type=int, default=0, help="(grande) tronca il documento")
    p.add_argument("--salva", action="store_true", help="(grande) scrive anche l'hidden")
    a = p.parse_args(argv)
    if a.doc is None:
        a.doc = ["38687e6731abe1a4"] if a.modo == "grande" else list(DOC_DEFAULT)

    out_dir = Path(a.out_dir).resolve()
    for protetta in (HIDDEN_DIR, ROOT / "data" / "hidden" / "train51-qwen3.5-0.8b-L12"):
        if protetta.resolve() in (out_dir, *out_dir.parents):
            print(f"{out_dir}: dentro una cache letta dalla catena, scelgo un'altra --out-dir")
            return 5

    from ar.gpu_guard import rifiuta_se_strata

    trovati = processi_strata()
    if trovati:
        print("Strata/llama-server in esecuzione: nessun job GPU.\n" + "\n".join(trovati))
        return 3
    rifiuta_se_strata("verifica_prefill.py")

    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.model.backbone import Backbone

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)
    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    bb = Backbone.da_copia(a.copia, device=dev, attn_impl="sdpa")
    print(f"backbone L={bb.L} caricato; GPU {torch.cuda.get_device_name(0)}", flush=True)

    report = (
        modo_equivalenza(a, bb, tok, cfg, dev)
        if a.modo == "equivalenza"
        else modo_grande(a, bb, tok, dev)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"report-{a.modo}.json"
    f.write_text(json.dumps(report, indent=1, ensure_ascii=False), "utf-8")
    print("\nreport:", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
