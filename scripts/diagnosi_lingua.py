"""Diagnosi della lingua sui dump (solo CPU): filtro di lingua e italiano contro inglese.

Ipotesi di prodotto (docs/11, memoria): la domanda e' nella stessa lingua del documento che cerca.
Quindi la lingua di un documento si prende dalla maggioranza delle lingue delle domande che lo hanno
come oro (nessun rilevatore), e la lista RRF salvata nel dump si filtra ai documenti della lingua della
domanda. APPROSSIMAZIONE (come docs/09 #2): head, BM25 e prior non sono ricalcolati sulla sola lingua,
quindi e' una stima, non la misura vera.

Misure:
  1. purezza della lingua per documento e numero di documenti per lingua;
  2. recall@1K..12K della lista RRF intera contro filtrata alla lingua della domanda;
  3. italiano contro inglese a parita' di tipo e di sovrapposizione lessicale (terzili), con la
     differenza stratificata (media delle differenze per cella pesata sulle domande italiane).

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/diagnosi_lingua.py --dump dump-p4dev1-w32k \\
      --domande data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valide data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-diagnosi-lingua/p4dev1-vecchio
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from ar.train import eval_rapida as E  # noqa: E402
from ar.train import hidden as H  # noqa: E402
from oracolo_pool import _ic_rapporto, valide_grande  # noqa: E402

BUDGETS = (1024, 2048, 4096, 8192, 12288)
NOMI = [E._nome_budget(b) for b in BUDGETS]


def _fmt(x) -> str:
    return "     -          " if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True)
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--domande", required=True)
    p.add_argument("--valide", default=None)
    p.add_argument("--basi", default=str(RADICE / "data" / "synth-v2" / "basi.json"))
    p.add_argument("--split", default="dev")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)

    cart = RADICE / "runs" / f"{args.data_run}-{args.dump}"
    meta = json.loads((cart / "meta.json").read_text(encoding="utf-8"))
    corpus = SimpleNamespace(
        limiti=np.array(meta["limiti"], dtype=np.int64),
        offsets=[H.leggi_offsets(meta["hidden_dir"], d) for d in meta["doc_ids"]],
        doc_ids=meta["doc_ids"],
    )
    doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}
    domande = {r["qid"]: r for r in map(json.loads, Path(args.domande).read_text(encoding="utf-8").splitlines())}
    ammesse = valide_grande(Path(args.valide), Path(args.basi), args.split) if args.valide else None
    righe = [json.loads(l) for l in (cart / "candidati.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # 1. lingua del documento = maggioranza delle lingue delle domande oro
    per_doc: dict[int, Counter] = defaultdict(Counter)
    for r in righe:
        per_doc[doc_idx[r["doc_id"]]][r["lingua"]] += 1
    lingua_doc = {d: c.most_common(1)[0][0] for d, c in per_doc.items()}
    purezza = {d: c.most_common(1)[0][1] / sum(c.values()) for d, c in per_doc.items()}
    misti = [meta["doc_ids"][d] for d, v in purezza.items() if v < 1.0]
    n_doc_lingua = Counter(lingua_doc.values())
    n_doc_senza_domande = len(meta["doc_ids"]) - len(lingua_doc)
    print(f"documenti con domande: {len(lingua_doc)} (it {n_doc_lingua['it']}, en {n_doc_lingua['en']}); "
          f"senza domande (lingua ignota, esclusi dal filtro): {n_doc_senza_domande}; con lingue miste nelle domande: {len(misti)}")

    # 2. recall intera contro filtrata
    sov = np.array([domande[q].get("sovrapposizione_lessicale", np.nan) for q in domande], dtype=float)
    t1, t2 = np.nanquantile(sov, [1 / 3, 2 / 3])
    recs = []
    for r in righe:
        di = doc_idx[r["doc_id"]]
        cs, ce = int(r["oro"]["cs"]), int(r["oro"]["ce"])
        q = domande[r["qid"]]
        lista = [tuple(x[:4]) for x in r["rrf"]]
        filtrata = [w for w in lista if lingua_doc.get(w[0], r["lingua"]) == r["lingua"]]
        # documenti senza domande restano (lingua ignota)
        c0 = {n: E.copertura_oro(E.applica_budget(lista, b), corpus, di, [(cs, ce)]) for b, n in zip(BUDGETS, NOMI)}
        c1 = {n: E.copertura_oro(E.applica_budget(filtrata, b), corpus, di, [(cs, ce)]) for b, n in zip(BUDGETS, NOMI)}
        top_doc = lista[0][0] if lista else -1
        recs.append({
            "qid": r["qid"], "doc": r["doc_id"], "lingua": r["lingua"], "type": r["type"],
            "sov": q.get("sovrapposizione_lessicale"), "valida": ammesse is None or r["qid"] in ammesse,
            "c0": c0, "c1": c1, "prior_top1_ok": bool(r["diag"].get("prior_top1_ok")),
            "doc_altra_lingua_nella_lista": sum(1 for w in lista[:40] if lingua_doc.get(w[0], r["lingua"]) != r["lingua"]),
        })

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    risultati = {"dump": args.dump, "checkpoint": meta.get("checkpoint"), "approssimazione": "lista RRF filtrata a posteriori",
                 "n_doc_per_lingua": dict(n_doc_lingua), "documenti_misti": misti}

    def fetta_sov(x, nome):
        s = x["sov"]
        if s is None or not np.isfinite(t1):
            return False
        return {"sov_bassa": s <= t1, "sov_media": t1 < s <= t2, "sov_alta": s > t2}[nome]

    insiemi = {"tutte": lambda x: True}
    if ammesse is not None:
        insiemi = {"valide": lambda x: x["valida"], "tutte": lambda x: True}
    for inom, sel in insiemi.items():
        S0 = [x for x in recs if sel(x)]
        print(f"\n== {args.dump}: insieme {inom}, n={len(S0)} ==")
        risultati[inom] = {}
        for lingua in ("tutte", "it", "en"):
            S = [x for x in S0 if lingua == "tutte" or x["lingua"] == lingua]
            doc = np.array([hash(x["doc"]) for x in S])
            uno = np.ones(len(S))
            riga = {"n": len(S)}
            for n in NOMI:
                riga[f"intera@{n}"] = _ic_rapporto(np.array([x["c0"][n] >= 0.5 for x in S], float), uno, doc, args.n_boot)
                riga[f"filtrata@{n}"] = _ic_rapporto(np.array([x["c1"][n] >= 0.5 for x in S], float), uno, doc, args.n_boot)
                riga[f"diff@{n}"] = _ic_rapporto(
                    np.array([(x["c1"][n] >= 0.5) - (x["c0"][n] >= 0.5) for x in S], float), uno, doc, args.n_boot)
            riga["prior_top1"] = _ic_rapporto(np.array([x["prior_top1_ok"] for x in S], float), uno, doc, args.n_boot)
            riga["doc_altra_lingua_nei_primi_40"] = float(np.mean([x["doc_altra_lingua_nella_lista"] for x in S]))
            risultati[inom][lingua] = riga
            print(f" {lingua:5s} n={len(S):4d} prior top-1 {_fmt(riga['prior_top1'])} | finestre di documenti nell'altra lingua nei primi 40: "
                  f"{riga['doc_altra_lingua_nei_primi_40']:.2f}")
            print("       recall @1K/2K/4K/12K intera   : " + "  ".join(_fmt(riga[f'intera@{n}']) for n in ('1K', '2K', '4K', '12K')))
            print("       recall @1K/2K/4K/12K filtrata : " + "  ".join(_fmt(riga[f'filtrata@{n}']) for n in ('1K', '2K', '4K', '12K')))
            print("       filtrata - intera             : " + "  ".join(_fmt(riga[f'diff@{n}']) for n in ('1K', '2K', '4K', '12K')))

        # 3. italiano contro inglese a parita' di tipo e di sovrapposizione (lista intera, @2K)
        celle = {}
        for tipo in ("puntuale", "tabella"):
            for sb in ("sov_bassa", "sov_media", "sov_alta"):
                for lingua in ("it", "en"):
                    S = [x for x in S0 if x["type"] == tipo and fetta_sov(x, sb) and x["lingua"] == lingua]
                    celle[(tipo, sb, lingua)] = [float(x["c0"]["2K"] >= 0.5) for x in S]
        print("\n italiano contro inglese @2K a parita' di tipo e sovrapposizione (lista intera):")
        print("   cella                      n_it  rec_it   n_en  rec_en   diff(it-en)")
        num = den = 0.0
        tabella = {}
        for tipo in ("puntuale", "tabella"):
            for sb in ("sov_bassa", "sov_media", "sov_alta"):
                a, b = celle[(tipo, sb, "it")], celle[(tipo, sb, "en")]
                if a and b:
                    d = np.mean(a) - np.mean(b)
                    num += len(a) * d
                    den += len(a)
                    print(f"   {tipo:9s} {sb:10s}   {len(a):5d} {100 * np.mean(a):6.1f} {len(b):6d} {100 * np.mean(b):6.1f}   {100 * d:+6.1f}")
                    tabella[f"{tipo}/{sb}"] = {"n_it": len(a), "rec_it": float(np.mean(a)), "n_en": len(b), "rec_en": float(np.mean(b))}
                else:
                    print(f"   {tipo:9s} {sb:10s}   {len(a):5d}      - {len(b):6d}      -   (cella vuota)")
        grezza = np.mean([x["c0"]["2K"] >= 0.5 for x in S0 if x["lingua"] == "it"]) - np.mean(
            [x["c0"]["2K"] >= 0.5 for x in S0 if x["lingua"] == "en"])
        stratificata = num / den if den else float("nan")
        print(f"   differenza grezza it-en: {100 * grezza:+.1f}; stratificata (pesi = domande italiane per cella): {100 * stratificata:+.1f}")
        # intervallo: bootstrap a cluster per documento, documenti italiani e inglesi ricampionati
        # separatamente (le lingue hanno documenti diversi), differenza stratificata ricalcolata
        def _celle_x(qs):
            return [(x["type"], next((n for n in ("sov_bassa", "sov_media", "sov_alta") if fetta_sov(x, n)), None),
                     float(x["c0"]["2K"] >= 0.5)) for x in qs]

        per_doc_lingua = {l: defaultdict(list) for l in ("it", "en")}
        for x in S0:
            per_doc_lingua[x["lingua"]][x["doc"]].append(x)
        rng = np.random.default_rng(0)
        doc_l = {l: list(v) for l, v in per_doc_lingua.items()}

        def _strat(qit, qen):
            ci, ce_ = _celle_x(qit), _celle_x(qen)
            nn = dd = 0.0
            for tipo in ("puntuale", "tabella"):
                for sb in ("sov_bassa", "sov_media", "sov_alta"):
                    a = [v for t_, s_, v in ci if t_ == tipo and s_ == sb]
                    b = [v for t_, s_, v in ce_ if t_ == tipo and s_ == sb]
                    if a and b:
                        nn += len(a) * (np.mean(a) - np.mean(b))
                        dd += len(a)
            return nn / dd if dd else np.nan

        boot = []
        for _ in range(args.n_boot):
            qit = [q for d in rng.choice(doc_l["it"], size=len(doc_l["it"])) for q in per_doc_lingua["it"][d]]
            qen = [q for d in rng.choice(doc_l["en"], size=len(doc_l["en"])) for q in per_doc_lingua["en"][d]]
            boot.append(_strat(qit, qen))
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        print(f"   differenza stratificata it-en con IC 95% (bootstrap per documento): {100 * stratificata:+.1f} [{100 * lo:+.1f}; {100 * hi:+.1f}]")
        risultati[inom]["it_vs_en"] = {"grezza": float(grezza), "stratificata": float(stratificata),
                                       "stratificata_ic95": [float(lo), float(hi)], "celle": tabella}
        # cluster per documento: quanti documenti per lingua e dispersione per documento
        for lingua in ("it", "en"):
            per = defaultdict(list)
            for x in S0:
                if x["lingua"] == lingua:
                    per[x["doc"]].append(float(x["c0"]["2K"] >= 0.5))
            medie = [np.mean(v) for v in per.values()]
            print(f"   {lingua}: {len(per)} documenti con domande; recall @2K per documento: mediana {100 * np.median(medie):.0f}%, "
                  f"min {100 * min(medie):.0f}%, max {100 * max(medie):.0f}%")

    (out / "risultati.json").write_text(json.dumps(risultati, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nscritto", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
