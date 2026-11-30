"""Oracolo del pool di candidati e classificazione dei miss (solo CPU, nessun torch).

Legge un dump di ``dump_candidati.py`` (``runs/<data>-<dump>/candidati.jsonl``) e, per ogni domanda,
misura (sul PRIMO span oro): la copertura della produzione P(B) dalla lista ``rrf`` salvata; la
copertura dell'unione del pool U (senza budget); l'oracolo restituibile R(B) (finestre intere,
token unici <= B, soluzione esatta) e la distanza D dell'oro dalla finestra piu' vicina. Classifica i
miss a 2K in: (a) oro assente dal pool, (b) pool vicino ma copertura < soglia, (c) restituibile ma non
restituito (ordinamento), (d) non restituibile in budget.

Le definizioni sono fissate in ``runs/2026-11-27-oracolo-pool/PREREG.md`` PRIMA di guardare i numeri.
Prima di qualsiasi risultato si eseguono i controlli di riproduzione (gate): se falliscono lo script si
ferma con codice 2 e non stampa nessun numero dell'oracolo.

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/oracolo_pool.py --dump dump-p4dev1-caldo-w32k \\
      --domande data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valide data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-oracolo-pool/p4dev1-caldo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

from ar.eval import oracolo as O  # noqa: E402
from ar.train import eval_rapida as E  # noqa: E402
from ar.train import hidden as H  # noqa: E402

VERSIONE = "oracolo_pool-v1"
BUDGETS = (1024, 2048, 4096, 8192, 12288)
NOMI = [E._nome_budget(b) for b in BUDGETS]
B2K = 2048
SOGLIE = (0.5, 0.9)
POOL_NOMI = ("prod", "head300", "head400", "bm25")
PROF_K = (10, 20, 50, 128, 400)  # profondita' del riordino (aggiunta descrittiva)
TOL_GATE = 2e-5
EPS = 1e-9


def _corpus_minimo(meta: dict, hidden_dir: Path):
    return SimpleNamespace(
        limiti=np.array(meta["limiti"], dtype=np.int64),
        offsets=[H.leggi_offsets(hidden_dir, d) for d in meta["doc_ids"]],
        doc_ids=meta["doc_ids"],
    )


def _ic_rapporto(num: np.ndarray, den: np.ndarray, doc: np.ndarray, n_boot: int, seed: int = 0):
    """Rapporto sum(num)/sum(den) e IC 95% con bootstrap a cluster per documento."""
    if len(num) == 0 or den.sum() == 0:
        return None
    ud, inv = np.unique(doc, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(ud))
    sd = np.bincount(inv, weights=den, minlength=len(ud))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    d = sd[idx].sum(1)
    ok = d > 0
    m = sn[idx].sum(1)[ok] / d[ok]
    return float(num.sum() / den.sum()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _fmt(x) -> str:
    return "     -          " if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def valide_grande(valide: Path, basi: Path, split: str) -> set[str]:
    b = {x["id"]: x for x in json.loads(basi.read_text(encoding="utf-8"))["per_split"][split]}
    out = set()
    for r in map(json.loads, valide.read_text(encoding="utf-8").splitlines()):
        for bid, val in ((r.get("valida_in_basi")) or {}).items():
            if b[bid]["regime"] == "grande" and val is True:
                out.add(r["qid"])
    return out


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
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = _corpus_minimo(meta, Path(meta["hidden_dir"]))
    doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}
    n_prod, n_testa = int(meta["n_produzione"]), int(meta["n_testa"])
    if meta.get("raggio_nms") != 48 or n_prod != 300:
        raise SystemExit(f"{args.dump}: raggio_nms={meta.get('raggio_nms')} n_produzione={n_prod}")

    domande = {r["qid"]: r for r in map(json.loads, Path(args.domande).read_text(encoding="utf-8").splitlines())}
    sov = np.array([domande[q].get("sovrapposizione_lessicale", np.nan) for q in domande], dtype=float)
    t1, t2 = np.nanquantile(sov, [1 / 3, 2 / 3]) if np.isfinite(sov).any() else (np.nan, np.nan)
    ammesse_valide = valide_grande(Path(args.valide), Path(args.basi), args.split) if args.valide else None

    # --- passo 1: produzione P(B) + gate di riproduzione ------------------------------------------
    righe = []
    with (cart / "candidati.jsonl").open(encoding="utf-8") as f:
        for riga in f:
            if riga.strip():
                righe.append(json.loads(riga))
    P = np.zeros((len(righe), len(BUDGETS)))
    for i, r in enumerate(righe):
        di = doc_idx[r["doc_id"]]
        cs, ce = int(r["oro"]["cs"]), int(r["oro"]["ce"])
        lista = [tuple(x[:4]) for x in r["rrf"]]
        for j, b in enumerate(BUDGETS):
            P[i, j] = E.copertura_oro(E.applica_budget(lista, b), corpus, di, [(cs, ce)])
    recall = {f"recall@{n}": float((P[:, j] >= E.SOGLIA_COPERTURA).mean()) for j, n in enumerate(NOMI)}
    atteso = meta["controllo_recall_rrf_prior"]
    scarto = {k: abs(recall[k] - atteso[k]) for k in recall}
    gate1 = max(scarto.values()) <= TOL_GATE
    discord_span = [
        r["qid"]
        for r in righe
        if tuple(domande[r["qid"]]["answer_char_spans"][0]) != (int(r["oro"]["cs"]), int(r["oro"]["ce"]))
    ]
    # inclusione: ogni finestra della lista rrf e' nel pool di produzione
    non_incluse = 0
    for r in righe:
        pool = {(w[0], w[1], w[2]) for w in r["head"][:n_prod]} | {(w[0], w[1], w[2]) for w in r["bm25"][:400]}
        non_incluse += sum(1 for w in r["rrf"] if (w[0], w[1], w[2]) not in pool)
    gate = {
        "dump": args.dump,
        "n_righe": len(righe),
        "recall_ricalcolato": recall,
        "recall_meta": {k: atteso[k] for k in recall},
        "scarto_max": max(scarto.values()),
        "gate_recall_ok": gate1,
        "span_oro_discordanti_con_domande": discord_span,
        "finestre_rrf_fuori_dal_pool": non_incluse,
    }
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
    if not gate1 or discord_span:
        print("GATE DI RIPRODUZIONE FALLITO: nessun numero dell'oracolo viene calcolato.", file=sys.stderr)
        print(json.dumps(gate, ensure_ascii=False, indent=1), file=sys.stderr)
        return 2
    print(f"gate recall ok (scarto max {max(scarto.values()):.2e}); finestre rrf fuori dal pool: {non_incluse}")

    # --- passo 2: oracolo per pool ---------------------------------------------------------------
    def finestre_doc(lista, di):
        return [(int(w[1]), int(w[2]), int(w[4]), int(w[5])) for w in lista if int(w[0]) == di]

    pq = []
    violazioni = {nome: [] for nome in NOMI}
    n_avido = 0
    for i, r in enumerate(righe):
        di = doc_idx[r["doc_id"]]
        cs, ce = int(r["oro"]["cs"]), int(r["oro"]["ce"])
        pool = {
            "prod": finestre_doc(r["head"][:n_prod] + r["bm25"][:400], di),
            "head300": finestre_doc(r["head"][:n_prod], di),
            "head400": finestre_doc(r["head"][:n_testa], di),
            "bm25": finestre_doc(r["bm25"][:400], di),
        }
        q = domande[r["qid"]]
        rec = {
            "qid": r["qid"], "doc": r["doc_id"], "type": r["type"], "lingua": r["lingua"],
            "sov": q.get("sovrapposizione_lessicale"), "valida": (ammesse_valide is None) or (r["qid"] in ammesse_valide),
            "P": {n: float(P[i, j]) for j, n in enumerate(NOMI)},
        }
        for nome, fw in pool.items():
            u = O.copertura_unione(fw, cs, ce)
            d = O.distanza_oro(fw, cs, ce)
            bud = BUDGETS if nome == "prod" else (B2K,)
            rr = {}
            for b in bud:
                cov, avido = O.oracolo_restituibile(fw, cs, ce, b)
                n_avido += int(avido)
                rr[E._nome_budget(b)] = cov
            rec[nome] = {"U": u, "D": d, "R": rr, "n_toccanti": sum(1 for f in fw if min(ce, f[3]) > max(cs, f[2]))}
        # AGGIUNTA NON PRE-REGISTRATA (descrittiva): oracolo con profondita' K = miglior scelta tra le
        # prime K finestre della lista RRF di produzione (cio' che un riordino di profondita' K puo'
        # al massimo ottenere), entro 2K token unici.
        rec["prof"] = {}
        for k in PROF_K:
            fk = finestre_doc(r["rrf"][:k], di)
            cov_k, avido = O.oracolo_restituibile(fk, cs, ce, B2K)
            n_avido += int(avido)
            rec["prof"][str(k)] = {"U": O.copertura_unione(fk, cs, ce), "R2K": cov_k}
        for j, nome in enumerate(NOMI):
            if rec["prod"]["R"][nome] + EPS < P[i, j]:
                violazioni[nome].append(r["qid"])
        for s in SOGLIE:
            sn = "50" if s == 0.5 else "90"
            rec[f"classe{sn}"] = O.classe_miss(
                P[i, 1], rec["prod"]["U"], rec["prod"]["R"]["2K"], rec["prod"]["D"], soglia=s
            )
        pq.append(rec)
    gate["violazioni_R_minore_di_P"] = {k: v for k, v in violazioni.items()}
    gate["n_soluzioni_avide"] = n_avido
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rec in pq:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # --- statistiche -----------------------------------------------------------------------------
    def fetta(rec, nome):
        if nome == "tutte":
            return True
        if nome in ("puntuale", "tabella"):
            return rec["type"] == nome
        if nome in ("it", "en"):
            return rec["lingua"] == nome
        s = rec["sov"]
        if s is None or not np.isfinite(t1):
            return False
        return {"sov_bassa": s <= t1, "sov_media": t1 < s <= t2, "sov_alta": s > t2}[nome]

    fette = ["tutte", "puntuale", "tabella", "it", "en", "sov_bassa", "sov_media", "sov_alta"]
    insiemi = {"tutte": lambda rec: True}
    if ammesse_valide is not None:
        insiemi = {"valide": lambda rec: rec["valida"], "tutte": lambda rec: True}
    risultati = {"meta": {"dump": args.dump, "versione": VERSIONE, "checkpoint": meta.get("checkpoint"),
                          "t_sov": [float(t1), float(t2)]}}
    n_boot = args.n_boot
    for inom, sel in insiemi.items():
        risultati[inom] = {}
        for fnome in fette:
            S = [x for x in pq if sel(x) and fetta(x, fnome)]
            if not S:
                continue
            doc = np.array([hash(x["doc"]) for x in S])
            uno = np.ones(len(S))
            t = {"n": len(S), "n_doc": len(set(x["doc"] for x in S))}
            for n in ("1K", "2K", "4K", "12K"):
                t[f"P@{n}"] = _ic_rapporto(np.array([x["P"][n] >= 0.5 for x in S], float), uno, doc, n_boot)
                t[f"P90@{n}"] = _ic_rapporto(np.array([x["P"][n] >= 0.9 for x in S], float), uno, doc, n_boot)
            for pn in POOL_NOMI:
                t[f"U50[{pn}]"] = _ic_rapporto(np.array([x[pn]["U"] >= 0.5 for x in S], float), uno, doc, n_boot)
                t[f"R50@2K[{pn}]"] = _ic_rapporto(np.array([x[pn]["R"]["2K"] >= 0.5 for x in S], float), uno, doc, n_boot)
                t[f"U90[{pn}]"] = _ic_rapporto(np.array([x[pn]["U"] >= 0.9 for x in S], float), uno, doc, n_boot)
                t[f"R90@2K[{pn}]"] = _ic_rapporto(np.array([x[pn]["R"]["2K"] >= 0.9 for x in S], float), uno, doc, n_boot)
            for k in PROF_K:
                t[f"prof{k}_R50"] = _ic_rapporto(np.array([x["prof"][str(k)]["R2K"] >= 0.5 for x in S], float), uno, doc, n_boot)
                t[f"prof{k}_R90"] = _ic_rapporto(np.array([x["prof"][str(k)]["R2K"] >= 0.9 for x in S], float), uno, doc, n_boot)
            for sn in ("50", "90"):
                miss = np.array([x[f"classe{sn}"] != "ok" for x in S], float)
                t[f"n_miss{sn}"] = int(miss.sum())
                for c in "abcd":
                    isc = np.array([x[f"classe{sn}"] == c for x in S], float)
                    t[f"quota_{c}{sn}_dei_miss"] = _ic_rapporto(isc, miss, doc, n_boot)
                    t[f"n_{c}{sn}"] = int(isc.sum())
            risultati[inom][fnome] = t
    (out / "risultati.json").write_text(json.dumps(risultati, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n== {args.dump} ({meta.get('checkpoint')}) ==  oracolo avido: {n_avido}; "
          f"violazioni R<P: { {k: len(v) for k, v in violazioni.items() if v} or 'nessuna' }")
    for inom in risultati:
        if inom == "meta":
            continue
        t = risultati[inom].get("tutte")
        if not t:
            continue
        print(f"\n-- insieme {inom}: n={t['n']} (documenti {t['n_doc']}) --")
        print("  produzione recall@1K/2K/4K/12K :", "  ".join(_fmt(t[f"P@{n}"]) for n in ("1K", "2K", "4K", "12K")))
        print("  produzione >=90%  @1K/2K/4K/12K :", "  ".join(_fmt(t[f"P90@{n}"]) for n in ("1K", "2K", "4K", "12K")))
        for pn in POOL_NOMI:
            print(f"  pool {pn:8s} U>=50%: {_fmt(t[f'U50[{pn}]'])}   R(2K)>=50%: {_fmt(t[f'R50@2K[{pn}]'])}"
                  f"   U>=90%: {_fmt(t[f'U90[{pn}]'])}   R(2K)>=90%: {_fmt(t[f'R90@2K[{pn}]'])}")
        print("  [descrittivo] oracolo a profondita' K della lista RRF, R(2K)>=50% / >=90%:  " + "   ".join(
            f"K={k}: {_fmt(t[f'prof{k}_R50'])} / {_fmt(t[f'prof{k}_R90'])}" for k in PROF_K))
        for sn, nome in (("50", "soglia 50%"), ("90", "soglia 90%")):
            q = "  ".join(f"({c}) {t[f'n_{c}{sn}']:3d} {_fmt(t[f'quota_{c}{sn}_dei_miss'])}" for c in "abcd")
            print(f"  miss a 2K, {nome}: {t[f'n_miss{sn}']} -> {q}")
    print("\nscritto", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
