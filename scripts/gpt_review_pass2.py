"""Second Phase-2 review pass: Sol reviews EVERY kept question blindly against the audit rubric.

The Phase-2 pass asked Sol for correctness and standalone quality; the blind audit uncovered
residual header and scope defects. Here Sol applies the audit rubric (severity
nessuna/lieve/grave) to each kept final item.

Subcommands:
  prepare                 writes ``fase2/secondo_in.jsonl`` (kept final items, without state)
  run --set audit|all [--limit N] [--max-parallel 16] [--dry-run]
                          blind Sol evaluation, one task per item; budgets, cache, circuit breaker,
                          and call registry match the main pipeline
  compare                 calibration: compares Sol against Claude blind-audit judgments on the
                          134 audited kept items

Does NOT commit and does NOT alter previously produced Phase-2 files: only writes
``fase2/secondo_in.jsonl`` and ``fase2/secondo_out.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import repair as R  # noqa: E402
from cr.data import repair_run as RR  # noqa: E402

OUT = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24"
PHASE2_DIR = OUT / "fase2"
INPUT_PATH = PHASE2_DIR / "secondo_in.jsonl"
RESULTS_PATH = PHASE2_DIR / "secondo_out.jsonl"
SEVERITIES = {"nessuna", "lieve", "grave"}

# Prompt text is kept verbatim in Italian so SHA-256 cache keys remain valid against cache.jsonl.
RUBRIC = (
    "Una domanda e' buona se: (1) corretta: il passo marcato fra ⟦ e ⟧ contiene davvero la risposta "
    "(si / parziale se risponde solo in parte o serve testo fuori dal passo / no); (2) autonoma: la domanda, da sola, "
    "SENZA il campo meta, contiene abbastanza (azienda, documento, edizione, ambito come bilancio consolidato o "
    "d'esercizio o paese, anno, tabella, unita') perche' un lettore che cerca in un corpus di molti documenti "
    "aziendali, anche di edizioni diverse dello stesso documento, arrivi a un solo passo; 'secondo la tabella "
    "tecnica' o 'nel bilancio' senza altro non basta; (3) intestazione (solo righe di tabella): le righe mostrate "
    "permettono di capire a quale colonna, grandezza, anno o unita' appartiene il valore marcato; difetti: riga di "
    "dati al posto dell'intestazione, solo titolo o didascalia senza le etichette delle colonne, intestazione "
    "parziale (mancano anni, unita', colonne); (4) non e' una domanda su indice, sommario o numero di pagina, ne' "
    "un frammento di grafico senza attribuzione dei valori."
)


def prompt(x: dict) -> str:
    """Build the blind Sol review prompt (kept cache-compatible with ``cache.jsonl``)."""
    return (
        R.INSTRUCTIONS
        + "Revisioni in cieco una domanda sintetica di un dataset di retrieval su documenti aziendali.\n"
        + RUBRIC
        + "\nDai: corretta (si|parziale|no), autonoma (si|no), intestazione_ok (si|parziale|no|non_applicabile per "
        'i passi di testo), gravita: "nessuna"; "lieve" se il difetto e\' marginale e l\'item resta utilizzabile '
        '"per valutare un retriever"; "grave" se l\'item e\' sbagliato o fuorviante (risposta errata, domanda ambigua '
        "fra piu' passi o edizioni, nessun modo di capire la colonna, passo non pertinente). Sii esigente ma "
        'onesto. Rispondi con UNA riga JSON: {"corretta": "...", "autonoma": "...", "intestazione_ok": "...", '
        '"gravita": "...", "difetti": ["intestazione"|"ambito"|"non_autonoma"|"frammento"|"risposta_errata"|'
        '"indice"|"altro"], "nota": "una frase"}.\n'
        f"<meta>{x['meta']}</meta>\n<tipo>{x['tipo']}</tipo>\n<domanda>{x['domanda']}</domanda>\n"
        f"<intestazione>{x['intestazione'] or '(nessuna)'}</intestazione>\n<passo>{x['risposta']}</passo>\n"
        f"<contesto>{x['contesto']}</contesto>"
    )


def is_valid(tid: str, output: str) -> bool:
    d = R.extract_json(output)
    return bool(d) and d.get("gravita") in SEVERITIES and d.get("corretta") in {"si", "parziale", "no"}


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


def _first_existing(base: Path, *names: str) -> Path:
    for n in names:
        p = base / n
        if p.exists():
            return p
    return base / names[0]


def cmd_prepare(_a: argparse.Namespace) -> int:
    key_path = _first_existing(OUT, "key.json", "chiave.json")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    items = {r["gid"]: r for r in read_jsonl(OUT / "items.jsonl")}
    gid_by_qid = {
        c["qid"]: g for g, c in key.items() if not c.get("control", c.get("controllo"))
    }
    audit_path = _first_existing(PHASE2_DIR, "audit_key.json", "audit_chiave.json")
    ak_raw = json.loads(audit_path.read_text(encoding="utf-8"))
    ak = ak_raw.get("key", ak_raw.get("chiave", {}))
    audit_qid = {
        v["qid"]: aid
        for aid, v in ak.items()
        if v.get("outcome", v.get("esito")) in ("kept", "tenuta")
    }
    phase2_path = _first_existing(PHASE2_DIR, "dev-p2r1-phase2.jsonl", "dev-p2r1-fase2.jsonl")
    rows = []
    for r in read_jsonl(phase2_path):
        g = gid_by_qid.get(r["qid"])
        if g is None:
            continue
        it = items[g]
        repair_meta = r.get("repair") or r.get("riparazione") or {}
        rows.append(
            {
                "id": r["qid"],
                "gid": g,
                "tipo": it.get("type", it.get("tipo")),
                "lingua": it.get("language", it.get("lingua")),
                "meta": it["meta"],
                "domanda": r["question"],
                "intestazione": r.get("header_text"),
                "risposta": r["answer_text"],
                "contesto": it.get("ctx_marked", it.get("ctx_marcato")),
                "audit": audit_qid.get(r["qid"]),
                "origine": repair_meta.get("types") or repair_meta.get("tipi") or [],
            }
        )
    INPUT_PATH.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8"
    )
    n_audited = sum(1 for x in rows if x["audit"])
    print(f"{len(rows)} kept items -> {INPUT_PATH} ({n_audited} audited)")
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    rows = read_jsonl(INPUT_PATH)
    if a.set == "audit":
        rows = [x for x in rows if x["audit"]]
    if a.limit:
        rows = rows[: a.limit]
    model, thinking = R.MODEL_SOL, "medium"
    tasks = [
        {
            "id": f"{x['id']}_A",
            "prompt": prompt(x),
            "model": model,
            "thinking": thinking,
            "tools": ["none"],
            "timeout": 300,
            "retries": 0,
        }
        for x in rows
    ]
    work_dir = OUT / "lavoro"
    budget = RR.Budget.from_file(work_dir / "budget.json")
    est = sum(len(c["prompt"]) // 3 for c in tasks)
    print(f"pass2/{a.set}: {len(tasks)} Sol tasks, ~{est} estimated tokens; budget: {budget}")
    if a.dry_run or not tasks:
        return 0
    res = RR.run_tasks(
        tasks,
        work_dir,
        budget,
        max_parallel=a.max_parallel,
        chunk_size=a.chunk_size,
        validator=is_valid,
        tier="r1",
    )
    existing = {r["id"]: r for r in read_jsonl(RESULTS_PATH)}
    n_ok = 0
    for x in rows:
        tid = f"{x['id']}_A"
        r = res["results"].get(tid)
        if not r or r["status"] != "ok":
            continue
        if not is_valid(tid, r["output"]):
            continue
        d = R.extract_json(r["output"])
        existing[x["id"]] = {
            "id": x["id"],
            "gid": x["gid"],
            **{
                k: d.get(k)
                for k in ("corretta", "autonoma", "intestazione_ok", "gravita", "difetti", "nota")
            },
        }
        n_ok += 1
    RESULTS_PATH.write_text(
        "\n".join(json.dumps(v, ensure_ascii=False) for v in existing.values()) + "\n",
        encoding="utf-8",
    )
    print(
        f"valid judgments {n_ok}/{len(tasks)}; total in {RESULTS_PATH.name}: {len(existing)}; "
        f"stopped: {res['stopped']}"
    )
    return 0 if not res["stopped"] else 3


def cmd_compare(_a: argparse.Namespace) -> int:
    claude = {}
    tmp = Path(os.environ["CLAUDE_JOB_DIR"]) / "tmp" / "audit2"
    for k in (1, 2, 3):
        data = json.loads((tmp / f"out_{k}.json").read_text(encoding="utf-8"))
        for r in data.get("results", data.get("risultati", [])):
            claude[r["id"]] = r
    sol = {r["id"]: r for r in read_jsonl(RESULTS_PATH)}
    counts: Counter = Counter()
    missing = 0
    for x in read_jsonl(INPUT_PATH):
        if not x["audit"]:
            continue
        s = sol.get(x["id"])
        if not s:
            missing += 1
            continue
        cl = claude[x["audit"]]["gravita"]
        counts[(cl, s["gravita"])] += 1
    print("(Claude auditor, Sol) -> n:")
    for k, v in sorted(counts.items()):
        print("  ", k, v)
    g_cl = sum(v for (cl, _), v in counts.items() if cl == "grave")
    g_ok = sum(v for (cl, so), v in counts.items() if cl == "grave" and so == "grave")
    g_any = sum(v for (cl, so), v in counts.items() if cl == "grave" and so != "nessuna")
    sol_g = sum(v for (_, so), v in counts.items() if so == "grave")
    sol_any = sum(v for (_, so), v in counts.items() if so != "nessuna")
    tot = sum(counts.values())
    cl_any = sum(v for (cl, _), v in counts.items() if cl != "nessuna")
    print(f"\ncompared items {tot} (missing {missing})")
    print(f"severe for Claude: {g_cl}; Sol marks severe: {g_ok}, at least mild: {g_any}")
    print(f"Sol marks severe {sol_g}/{tot}; at least mild {sol_any}/{tot} (Claude at least mild: {cl_any})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").set_defaults(f=cmd_prepare)
    r = sub.add_parser("run")
    r.add_argument("--set", choices=["audit", "all"], required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--max-parallel", type=int, default=16)
    r.add_argument("--chunk-size", type=int, default=60)
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(f=cmd_run)
    sub.add_parser("compare").set_defaults(f=cmd_compare)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
