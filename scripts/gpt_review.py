"""GPT-based quality review and repair for dev p2 questions (plan: ``data/jobs/piano-workflow-gpt.md``).

Subcommands:
  prepare   Phase 0, CPU-only and free: contexts, literal candidates, D1-D3 checks,
            10 synthetic negative controls, Phase 1 subsets.
  plan      (dry-run) task counts and estimated tokens for a subset, without calling any model.
  run       execute a step (triage ...) under quota budgets, disk cache, and circuit breaker
            (``cr.data.repair_run``).
  decide    no model calls: map triage outcomes to ``actions.jsonl`` (signals, discards,
            headers, rewrites, judge reasons).
  repair    R1 tasks (Luna) for actions requiring a rewrite; deterministic checks; ``rewrites.jsonl``.
  verify    T1/T2/T3b on passing rewrites; ``verify.jsonl``.
  judge     Sol blind judge on final forms: actions, clean sample, and negative controls; ``judge.jsonl``.
  check     trivial-tier advisor: Terra blindly repeats T1, T2, and T4 on touched items plus a sample
            of the rest and compares against triage; writes ``check_l1.jsonl`` and agreement rates.
            ``decide`` absorbs disagreements (signal ``advisor_disagrees_<T>``, judge reason
            ``advisor_disagrees``).

Model tiers: ``--tier NAME`` (``repair.TIERS``: ``r1`` = baseline tier, ``r1t`` = non-trivial
tasks routed to Terra). With ``r1``, result files live directly in ``OUT``; with any other tier
they live in ``OUT/<NAME>/`` (triage, actions, rewrites, verify, judge, check_l1), never overwriting
``r1``. Inputs (``items.jsonl``, ``key.json``, ``labels.json``, ``phase1.json``) and ``lavoro/``
(budget, cache, call registry) remain shared across tiers so quota caps apply globally; each
registry row carries the ``tier`` field.

Tranches and folders (Phase 2, ``scripts/gpt_review_phase2.py``): ``--tranche I:DIM`` (for
``run``, ``plan``, ``check``, ``decide``, ``repair``, ``verify``, ``judge``) selects slice
``[I*DIM, (I+1)*DIM)`` ordered by ``gid``; ``--dir NAME`` places result files into
``OUT/phase2/NAME/`` (or ``OUT/fase2/NAME/`` if ``OUT/fase2`` already exists), taking precedence
over ``--tier``. Without those two flags behavior is unchanged.

Outputs live in ``data/synth/dev-p2r1-2026-11-24/`` (gitignored). Original files are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import repair as R  # noqa: E402
from cr.data import repair_phases as RF  # noqa: E402
from cr.data import repair_run as RR  # noqa: E402

DEV = ROOT / "data" / "synth" / "dev-p2-2026-11-24.jsonl"
MD = ROOT / "data" / "synth" / "dev-p2-2026-11-24.controllo_manuale.md"
ADVISOR = ROOT / "data" / "synth" / "dev-p2-2026-11-24.controllo_advisor.json"
MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTS = ROOT / "data" / "splits" / "documents.csv"
EXTRACTED = ROOT / "data" / "extracted"
OUT = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24"
SEED = 20261124

# Advisor blind defects (2026-11-24) with r0019 corrected (13 items); r0588 is cross-doc duplicate.
# Defect keys stay in the closed Italian vocabulary expected by ``cr.data.repair_assemble``.
KNOWN_DEFECTS: dict[str, list[str]] = {
    "r1339": ["intestazione"],
    "r0699": ["intestazione"],
    "r0070": ["intestazione"],
    "r0431": ["intestazione"],
    "r0324": ["intestazione"],
    "r0236": ["intestazione", "indice"],
    "r0989": ["intestazione", "ambito"],
    "r0266": ["ambito", "non_autonoma"],
    "r0366": ["ambito", "non_autonoma"],
    "r0724": ["ambito", "non_autonoma"],
    "r1114": ["non_autonoma"],
    # r0019: not a distorted name; "Angela Visconti" appears in the biography heading (offset 151219),
    # while later passages write "Angelica". The question follows the document.
    "r0019": [],
    "r0229": ["frammento"],
    "r0945": ["frammento"],
    "r0588": ["duplicato_semantico"],
}


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


def write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _existing_or(primary: Path, legacy: Path) -> Path:
    if primary.exists():
        return primary
    if legacy.exists():
        return legacy
    return primary


def quantiles(v: list[float]) -> dict:
    if not v:
        return {}
    s = sorted(v)
    q = lambda f: s[min(len(s) - 1, int(f * len(s)))]  # noqa: E731
    return {
        "min": s[0],
        "p25": q(0.25),
        "median": q(0.5),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": s[-1],
    }


# ---------------------------------------------------------------------------------------- prepare


def choose_controls(
    records: list[dict], excluded: set[str], rng: random.Random, per_type: int = 5
):
    """Select ``(question_rec, wrong_answer_rec)`` pairs in the same doc >= 3000 chars apart.

    Prefer distinct documents across pairs so negative controls test diverse layouts.
    """
    by_doc_type: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for r in records:
        by_doc_type[(r["doc_id"], r["type"] == "tabella")].append(r)
    pairs, used_docs = [], set()
    for is_table in (False, True):
        candidates = [
            r for r in records if (r["type"] == "tabella") == is_table and r["qid"] not in excluded
        ]
        rng.shuffle(candidates)
        taken = 0
        for r in candidates:
            if taken >= per_type:
                break
            if r["doc_id"] in used_docs:
                continue
            s0 = r["answer_char_spans"][0][0]
            others = [
                o
                for o in by_doc_type[(r["doc_id"], is_table)]
                if abs(o["answer_char_spans"][0][0] - s0) >= 3000
                and R.norm(o["answer_text"]) != R.norm(r["answer_text"])
            ]
            if others:
                pairs.append((r, rng.choice(others)))
                used_docs.add(r["doc_id"])
                taken += 1
    return pairs


# header x2 (r1339, r0324), index (r0236), not standalone (r1114), scope x4 (r0266, r0366, r0724, r0989)
PHASE1A_DEFECTS = ["r1339", "r0324", "r0236", "r1114", "r0266", "r0366", "r0724", "r0989"]


def choose_phase1a(items: list[dict], key: dict, labels: dict) -> list[str]:
    """13 items for the smoke pass: 8 with known defects + 5 clean (3 factual, 2 table)."""
    by_label = {
        c.get("label", c.get("etichetta")): g
        for g, c in key.items()
        if c.get("label", c.get("etichetta"))
    }
    chosen = [by_label[r] for r in PHASE1A_DEFECTS]
    clean = [
        g for g in sorted(labels) if not labels[g].get("defects", labels[g].get("difetti"))
    ]
    qtype = {it["gid"]: it.get("type", it.get("tipo")) for it in items}
    chosen += [g for g in clean if qtype[g] == "puntuale"][:3] + [
        g for g in clean if qtype[g] == "tabella"
    ][:2]
    return chosen


def cmd_prepare(args: argparse.Namespace) -> int:
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("prepare (CPU+RAM)")
    OUT.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(DEV)
    meta = {m["doc_id"]: m for m in read_jsonl(MANIFEST)}
    split = {r["doc_id"]: r["split"] for r in csv.DictReader(DOCUMENTS.open(encoding="utf-8"))}
    entries = R.parse_labeled_md(MD.read_text(encoding="utf-8"))
    matched = R.match_labeled(entries, records)
    if len(matched) != len(entries):
        print(
            f"ERROR: matched {len(matched)}/{len(entries)} labeled items",
            file=sys.stderr,
        )
        return 2
    verdicts_raw = json.loads(ADVISOR.read_text(encoding="utf-8"))
    verdicts = verdicts_raw.get("verdicts", verdicts_raw.get("verdetti", {}))
    rng = random.Random(args.seed)
    controls = choose_controls(records, {r["qid"] for r in matched.values()}, rng)

    # Build items, caching DocContext per document.
    docs: dict[str, R.DocContext] = {}
    item_entries: list[dict] = []  # elements: {"item", "label", "control"}
    qid_to_label = {r["qid"]: rid for rid, r in matched.items()}

    def ctx(doc_id: str) -> R.DocContext:
        if doc_id not in docs:
            docs[doc_id] = R.DocContext(doc_id, EXTRACTED / doc_id)
        return docs[doc_id]

    for r in records:
        it = R.build_item(r, ctx(r["doc_id"]), meta[r["doc_id"]])
        item_entries.append(
            {"item": it, "label": qid_to_label.get(r["qid"]), "control": None}
        )
    for q_rec, a_rec in controls:
        fin = {
            **q_rec,
            "answer_char_spans": a_rec["answer_char_spans"],
            "answer_text": a_rec["answer_text"],
            "header_text": a_rec.get("header_text"),
            "finestra": a_rec.get("finestra", a_rec.get("window")),
            "pagine": a_rec.get("pagine", a_rec.get("pages")),
        }
        it = R.build_item(fin, ctx(q_rec["doc_id"]), meta[q_rec["doc_id"]])
        item_entries.append(
            {
                "item": it,
                "label": None,
                "control": {"question_qid": q_rec["qid"], "answer_qid": a_rec["qid"]},
            }
        )
    print(f"built items: {len(item_entries)} ({len(controls)} negative controls)")

    # D2: answers (>= 30 chars, >= 8 tokens) appearing verbatim in another document.
    item_fps: list[list[str]] = []
    for entry in item_entries:
        ans = entry["item"]["answer"]
        fps = R.fingerprints(R.dup_tokens(ans)) if len(ans) >= 30 else []
        item_fps.append(fps)
    all_fps = frozenset(f for fps in item_fps for f in fps)
    paths = sorted(str(p / "text.txt") for p in EXTRACTED.iterdir() if (p / "text.txt").exists())
    n_proc = max(1, min(os.cpu_count() or 1, 16))
    print(f"D2: {len(all_fps)} fingerprints across {len(paths)} documents, {n_proc} processes")
    present: dict[str, set[str]] = defaultdict(set)
    with Pool(n_proc, initializer=R._init_scan, initargs=(all_fps,)) as pool:
        for doc_id, hit in pool.imap_unordered(R.scan_document, paths, chunksize=4):
            for f in hit:
                present[f].add(doc_id)
    for entry, fps in zip(item_entries, item_fps, strict=True):
        it = entry["item"]
        others = set.intersection(*[present[f] for f in fps]) - {it["doc_id"]} if fps else set()
        it["d2"] = [{"doc": d, "split": split.get(d)} for d in sorted(others)[:6]]
        it["d2_n"] = len(others)

    # Shuffled gids: no signal about defect or control status leaks into gid ordering.
    order = list(range(len(item_entries)))
    rng.shuffle(order)
    items, key, labels = [], {}, {}
    for pos, i in enumerate(order, 1):
        entry = item_entries[i]
        gid = f"i{pos:04d}"
        entry["item"]["gid"] = gid
        items.append(entry["item"])
        key[gid] = {
            "qid": entry["item"]["qid"],
            "label": entry["label"],
            "control": entry["control"],
        }
        if entry["label"]:
            labels[gid] = {
                "id": entry["label"],
                "verdict": verdicts[entry["label"]],
                "defects": KNOWN_DEFECTS.get(entry["label"], []),
            }
    (OUT / "items.jsonl").write_text(
        "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8"
    )
    write_json(OUT / "key.json", key)
    write_json(OUT / "labels.json", labels)
    phase1 = {
        "seed": args.seed,
        "labeled": sorted(g for g, c in key.items() if c["label"]),
        "controls": sorted(g for g, c in key.items() if c["control"]),
    }
    phase1["phase1a"] = choose_phase1a(items, key, labels)
    write_json(OUT / "phase1.json", phase1)
    write_json(OUT / "phase0_report.json", phase0_report(items, key, labels))
    print(f"wrote {OUT}")
    return 0


def phase0_report(items: list[dict], key: dict, labels: dict) -> dict:
    real = [
        it for it in items if not (key[it["gid"]].get("control") or key[it["gid"]].get("controllo"))
    ]
    tables = [it for it in real if it.get("type", it.get("tipo")) == "tabella"]
    with_cand = [it for it in tables if it.get("cand_headers", it.get("cand_intestazione"))]
    agreed = [
        it
        for it in with_cand
        if it.get("current_header_ids", it.get("header_attuale_ids"))
        == it.get("header_heuristic", it.get("euristica_intestazione"))
    ]
    detectors = {}
    for gid, lb in labels.items():
        it = next(x for x in items if x["gid"] == gid)
        detectors[lb["id"]] = {
            "defects": lb.get("defects", lb.get("difetti", [])),
            "d1": [x.get("word", x.get("parola")) for x in it["d1"]],
            "d1_pairs": [
                x.get("pair", x.get("coppia", "")) + " -> " + x.get("nearest", x.get("vicina", ""))
                for x in it.get("d1_pairs", it.get("d1_coppie", []))
            ],
            "d2_n": it["d2_n"],
            "d3": it["d3"],
            "heuristic": it.get("header_heuristic", it.get("euristica_intestazione")),
            "current": it.get("current_header_ids", it.get("header_attuale_ids")),
        }
    leak = Counter(d["split"] for it in real for d in it["d2"][:1] if it["d2_n"])
    return {
        "n_items": len(items),
        "n_real": len(real),
        "type": dict(Counter(it.get("type", it.get("tipo")) for it in real)),
        "span_ok": sum(it["span_ok"] for it in real),
        "tables": {
            "n": len(tables),
            "row_found_in_blocks": sum(it.get("table_found", it.get("tabella_trovata", False)) for it in tables),
            "with_candidates": len(with_cand),
            "heuristic_matches_current": len(agreed),
            "current_without_header": sum(
                1 for it in tables if not it.get("header_span", it.get("span_intestazione"))
            ),
            "heuristic_empty": sum(
                1
                for it in with_cand
                if not it.get("header_heuristic", it.get("euristica_intestazione"))
            ),
            "n_candidates": quantiles(
                [len(it.get("cand_headers", it.get("cand_intestazione", []))) for it in with_cand]
            ),
        },
        "d1_items_with_missing_name": sum(1 for it in real if it["d1"]),
        "d1_examples": [(it["qid"], it["d1"]) for it in real if it["d1"]][:12],
        "d1_pair_items": sum(
            1 for it in real if it.get("d1_pairs", it.get("d1_coppie"))
        ),
        "d1_pair_examples": [
            (it["qid"], it.get("d1_pairs", it.get("d1_coppie")))
            for it in real
            if it.get("d1_pairs", it.get("d1_coppie"))
        ][:25],
        "d2_items_duplicated_elsewhere": sum(1 for it in real if it["d2_n"]),
        "d2_split_first_duplicate": dict(leak),
        "d3_index": sum(1 for it in real if it["d3"]),
        "lexical_overlap": quantiles(
            [it.get("overlap", it.get("sovrapposizione")) for it in real]
        ),
        "overlap_ge_0_5": sum(
            1 for it in real if it.get("overlap", it.get("sovrapposizione", 0)) >= 0.5
        ),
        "candidate_titles": quantiles(
            [len(it.get("titles", it.get("titoli", []))) for it in real]
        ),
        "chars": {
            k: quantiles([len(it[k]) for it in real])
            for k in ("ctx_blind", "ctx_extended", "answer")
            if all(k in it for it in real)
        },
        "detectors_on_50": detectors,
    }


# ---------------------------------------------------------------------------------- plan / run

BUDGET_PHASE1 = RR.Budget(calls=700, tokens=1_500_000, sol_calls=120, calls_per_hour=1500)


def load_items() -> dict[str, dict]:
    return {it["gid"]: it for it in read_jsonl(OUT / "items.jsonl")}


def _load_key() -> dict[str, dict]:
    p = KEY
    if p == OUT / "key.json":
        p = _existing_or(p, OUT / "chiave.json")
    return json.loads(p.read_text(encoding="utf-8"))


def _control_gids(key: dict, allowed: set[str] | None = None) -> set[str]:
    return {
        g
        for g, c in key.items()
        if (c.get("control") or c.get("controllo")) and (allowed is None or g in allowed)
    }


def select_set(name: str, items: dict[str, dict]) -> list[dict]:
    p = _existing_or(OUT / "phase1.json", OUT / "fase1.json")
    f1 = json.loads(p.read_text(encoding="utf-8"))
    if name in ("phase1a", "fase1a"):
        gids = f1.get("phase1a") or f1.get("fase1a", [])
    elif name in ("phase1", "fase1"):
        lbl = f1.get("labeled") if "labeled" in f1 else f1.get("etichettati", [])
        ctrl = f1.get("controls") if "controls" in f1 else f1.get("controlli", [])
        gids = list(lbl) + list(ctrl)
    elif name in ("all", "tutti"):
        gids = sorted(items)
    else:
        raise SystemExit(f"unknown set: {name}")
    return [items[g] for g in gids]


def parse_tranche(text: str) -> tuple[int, int]:
    """``"I:DIM"`` -> ``(I, DIM)``: ``I >= 0`` tranche index, ``DIM >= 1`` items per tranche."""
    try:
        i, dim = (int(x) for x in text.split(":"))
    except ValueError:
        raise SystemExit(
            f"--tranche expects I:DIM (two integers, e.g. 0:150), got {text!r}"
        ) from None
    if i < 0 or dim < 1:
        raise SystemExit(f"--tranche I:DIM requires I >= 0 and DIM >= 1, got {text!r}")
    return i, dim


def slice_tranche(elements: list, tranche: str | None) -> list:
    """Slice ``[I*DIM, (I+1)*DIM)`` of ``elements``; empty slice is treated as an error."""
    if not tranche:
        return elements
    i, dim = parse_tranche(tranche)
    chunk = elements[i * dim : (i + 1) * dim]
    if not chunk:
        n_tranches = -(-len(elements) // dim)
        raise SystemExit(
            f"empty tranche {i}:{dim}: set has {len(elements)} items, i.e. {n_tranches} tranches "
            f"(0 to {n_tranches - 1})"
        )
    return chunk


def selected_of(a: argparse.Namespace, items: dict[str, dict]) -> list[dict]:
    """Items from ``--set``; with ``--tranche I:DIM``, slice stably ordered by ``gid``."""
    selected = select_set(a.set, items)
    tranche = getattr(a, "tranche", None)
    return slice_tranche(sorted(selected, key=lambda it: it["gid"]), tranche) if tranche else selected


def valid_output(tid: str, out: str) -> bool:
    """Suffix after ``_`` (T1..T6, R1, J) indexes ``R.VOCABULARY``; unknown keys are invalid."""
    suffix = tid.split("_", 1)[-1]
    return suffix in R.VOCABULARY and R.valid_output(suffix, R.extract_json(out))


def step_tasks(step: str, selected: list[dict], tier: str = "r1") -> list[dict]:
    if step == "triage":
        return R.triage_tasks(selected, tier=tier)
    raise SystemExit(f"unknown step: {step}")


def estimate(tasks: list[dict]) -> dict:
    """Tasks and estimated tokens: total, by task type, and by model (Terra does not count as Sol)."""
    by_type: dict[str, list[int]] = defaultdict(list)
    by_model: dict[str, list[int]] = defaultdict(list)
    for c in tasks:
        t = RR.estimate_tokens(c["prompt"], c["model"])
        by_type[c["id"].split("_", 1)[1]].append(t)
        by_model[c["model"]].append(t)
    return {
        "tasks": len(tasks),
        "estimated_tokens": sum(sum(v) for v in by_type.values()),
        "sol_calls": sum(1 for c in tasks if "sol" in c["model"]),
        "by_type": {
            k: {"n": len(v), "mean_tokens": sum(v) // len(v)} for k, v in sorted(by_type.items())
        },
        "by_model": {
            k: {"tasks": len(v), "estimated_tokens": sum(v)} for k, v in sorted(by_model.items())
        },
    }


def cmd_plan(a: argparse.Namespace) -> int:
    items = load_items()
    tasks = step_tasks(a.step, selected_of(a, items), tier_of(a))
    print(json.dumps(estimate(tasks), ensure_ascii=False, indent=2))
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    items = load_items()
    tasks = step_tasks(a.step, selected_of(a, items), tier_of(a))
    work_dir = OUT / "lavoro"
    budget_file = work_dir / "budget.json"
    if not a.dry_run:
        work_dir.mkdir(parents=True, exist_ok=True)
        if not budget_file.exists():
            BUDGET_PHASE1.save(budget_file)
    budget = RR.Budget.from_file(budget_file) if budget_file.exists() else BUDGET_PHASE1
    print(
        f"{a.step}/{a.set}: {json.dumps(estimate(tasks), ensure_ascii=False)}\nbudget: {budget}"
    )
    if a.dry_run:
        return 0
    res = RR.run_tasks(
        tasks,
        work_dir,
        budget,
        max_parallel=a.max_parallel,
        chunk_size=a.chunk_size,
        validator=valid_output,
        tier=tier_of(a),
    )
    by_item: dict[str, dict] = defaultdict(dict)
    for tid, r in res["results"].items():
        gid, name = tid.split("_", 1)
        by_item[gid][name] = {
            "status": r["status"],
            "source": r["source"],
            "output": R.extract_json(r["output"]),
        }
        if by_item[gid][name]["output"] is None:
            by_item[gid][name]["text"] = r["output"][:300]
    out_file = path_of(a.step, a)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("a", encoding="utf-8") as f:
        for gid, d in sorted(by_item.items()):
            f.write(json.dumps({"gid": gid, "set": a.set, **d}, ensure_ascii=False) + "\n")
    print(
        f"executed {res['executed']}, from cache {res['cached']}, stopped: {res['stopped']}\n"
        + registry_totals(work_dir, tier_of(a))
    )
    return 0 if not res["stopped"] else 3


# --------------------------------------------------------------- decide / repair / verify / judge

ACTIONS = OUT / "actions.jsonl"
REWRITES = OUT / "rewrites.jsonl"
VERIFY = OUT / "verify.jsonl"
JUDGE = OUT / "judge.jsonl"
KEY = OUT / "key.json"
TRIAGE_NAMES = ("T1", "T2", "T3a", "T3b", "T4", "T6")
RESULT_FILES = {
    "triage": "triage.jsonl",
    "actions": "actions.jsonl",
    "rewrites": "rewrites.jsonl",
    "verify": "verify.jsonl",
    "judge": "judge.jsonl",
    "check": "check_l1.jsonl",
}
_LEGACY_RESULT_FILES = {
    "actions": "azioni.jsonl",
    "rewrites": "riscritture.jsonl",
    "verify": "verifica.jsonl",
    "judge": "giudice.jsonl",
    "check": "controllo_l1.jsonl",
}


def tier_of(a: argparse.Namespace) -> str:
    return getattr(a, "tier", None) or "r1"


def valid_folder_name(folder: str) -> str:
    if not folder or folder in (".", "..") or any(c in folder for c in "/\\:"):
        raise SystemExit(f"invalid --dir: {folder!r} (must be a plain folder name)")
    return folder


def _phase2_root() -> Path:
    if (OUT / "fase2").exists() and not (OUT / "phase2").exists():
        return OUT / "fase2"
    return OUT / "phase2"


def path_for(name: str, tier: str = "r1", folder: str | None = None) -> Path:
    """Result file ``name`` (key of ``RESULT_FILES``) for a model tier or Phase-2 tranche folder.

    With ``folder`` (Phase 2), files live in ``OUT/phase2/<folder>/`` (or ``OUT/fase2/<folder>/``
    if ``OUT/fase2`` exists) regardless of ``tier`` (unknown tiers still error); path is resolved
    dynamically from ``OUT``.

    With ``r1``, returns the root result file in ``OUT`` (reading ``ACTIONS``, ``REWRITES``, ...
    on every call); other tiers map to ``OUT/<tier>/``. Shared inputs and ``lavoro/`` stay in ``OUT``.
    """
    if folder is not None:
        if tier not in R.TIERS:
            raise SystemExit(f"unknown tier: {tier!r} (allowed: {', '.join(R.TIERS)})")
        return _phase2_root() / valid_folder_name(folder) / RESULT_FILES[name]
    if tier == "r1":
        known = {
            "actions": ACTIONS,
            "rewrites": REWRITES,
            "verify": VERIFY,
            "judge": JUDGE,
        }
        return known.get(name) or OUT / RESULT_FILES[name]
    if tier not in R.TIERS:
        raise SystemExit(f"unknown tier: {tier!r} (allowed: {', '.join(R.TIERS)})")
    return OUT / tier / RESULT_FILES[name]


def read_path_for(name: str, tier: str = "r1", folder: str | None = None) -> Path:
    """Resolve ``path_for`` for reading, falling back to legacy Italian filenames on disk."""
    p = path_for(name, tier, folder)
    legacy_name = _LEGACY_RESULT_FILES.get(name)
    if p.exists() or not legacy_name:
        return p
    if folder is not None:
        return _existing_or(p, p.parent / legacy_name)
    if tier == "r1" and name in ("actions", "rewrites", "verify", "judge"):
        default_en = OUT / RESULT_FILES[name]
        if p == default_en:
            return _existing_or(p, OUT / legacy_name)
        return p
    return _existing_or(p, p.parent / legacy_name)


def folder_of(a: argparse.Namespace) -> str | None:
    return getattr(a, "dir", None)


def path_of(name: str, a: argparse.Namespace) -> Path:
    return path_for(name, tier_of(a), folder_of(a))


def read_path_of(name: str, a: argparse.Namespace) -> Path:
    return read_path_for(name, tier_of(a), folder_of(a))


def actions_of(a: argparse.Namespace) -> Path:
    """``--actions`` if given, otherwise the tier/folder actions file (with legacy fallback on read)."""
    if a.actions:
        return a.actions
    return path_of("actions", a)


def tier_kw(tier: str) -> dict:
    """Omit ``tier`` for ``r1`` so default calls match unmodified signatures."""
    return {} if tier == "r1" else {"tier": tier}


def registry_totals(work_dir: Path, tier: str) -> str:
    """Summary line for the shared registry and, when ``tier != 'r1'``, the tier slice."""
    registry = RR.Registry(RR._registry_path(work_dir))
    text = f"totals: {registry.totals()}"
    if tier != "r1":
        text += f"\ntier {tier} totals: {registry.totals(tier=tier)}"
    return text


def read_if_exists(p: Path) -> list[dict]:
    return read_jsonl(p) if p.exists() else []


def merge_jsonl(path: Path, rows: list[dict]) -> None:
    """Rewrite ``path`` deduplicated by ``gid``: newer rows overwrite older ones."""
    by_gid = {r["gid"]: r for r in read_if_exists(path)}
    by_gid.update({r["gid"]: r for r in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in sorted(by_gid.items())),
        encoding="utf-8",
    )


def load_triage(
    tier: str = "r1", required: bool = True, folder: str | None = None
) -> tuple[dict[str, dict[str, dict | None]], Counter]:
    """``gid -> {T1..T6: valid_output_or_None}`` from the latest row per ``gid``.

    Out-of-vocabulary outputs become ``None``; the second value counts discarded outputs per task
    name. Missing file raises unless ``required=False`` (for dry runs).
    """
    p = read_path_for("triage", tier, folder)
    if not p.exists():
        if required:
            raise SystemExit(
                f"missing {p}: run `run triage --set ... --tier {tier}"
                + (f" --dir {folder}` first" if folder else "` first")
            )
        return {}, Counter()
    latest: dict[str, dict] = {}
    for r in read_jsonl(p):
        latest[r["gid"]] = r
    dropped: Counter = Counter()
    outcomes: dict[str, dict[str, dict | None]] = {}
    for gid, row in latest.items():
        outcomes[gid] = {}
        for name in TRIAGE_NAMES:
            entry = row.get(name) or {}
            u = entry.get("output") if "output" in entry else entry.get("uscita")
            valid = R.valid_output(name, u)
            if name in row and not valid:
                dropped[name] += 1
            outcomes[gid][name] = u if valid else None
    return outcomes, dropped


_DOC_TEXTS: dict[str, str] = {}


def doc_text(doc_id: str) -> str:
    if doc_id not in _DOC_TEXTS:
        _DOC_TEXTS[doc_id] = (EXTRACTED / doc_id / "text.txt").read_text(encoding="utf-8")
    return _DOC_TEXTS[doc_id]


def load_actions(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise SystemExit(f"missing {path}: run `decide` first")
    return {r["gid"]: r for r in read_jsonl(path)}


def compute_actions(
    selected: list[dict], triage: dict, check: dict[str, dict] | None = None
) -> tuple[list[dict], int, Counter]:
    """Compute decisions for triaged items: ``(actions, items_without_triage, T1_statuses)``."""
    actions, missing, statuses = [], 0, Counter()
    for it in selected:
        outcomes = triage.get(it["gid"])
        if outcomes is None:
            missing += 1
            continue
        p1 = RF.compute_p1(doc_text(it["doc_id"]), it, outcomes.get("T1"))
        statuses[p1["status"]] += 1
        actions.append(RF.decide_triage(it, outcomes, p1, (check or {}).get(it["gid"])))
    return actions, missing, statuses


def load_check(
    path: Path | None, tier: str = "r1", folder: str | None = None
) -> tuple[dict[str, dict], Path | None]:
    """Load latest ``check_l1.jsonl`` rows by ``gid`` and return ``(rows_by_gid, path_used)``."""
    if path is None:
        path = read_path_for("check", tier, folder)
        if not path.exists():
            return {}, None
    elif not path.exists():
        raise SystemExit(f"missing check file: {path}")
    return {r["gid"]: r for r in read_jsonl(path)}, path


def cmd_decide(a: argparse.Namespace) -> int:
    items = load_items()
    selected = selected_of(a, items)
    tier = tier_of(a)
    triage, dropped = load_triage(tier, folder=folder_of(a))
    check, check_file = load_check(a.check, tier, folder_of(a))
    actions, missing, statuses = compute_actions(selected, triage, check)
    out_file = actions_of(a)
    if not a.dry_run:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in actions), encoding="utf-8"
        )
    signals = Counter(s for x in actions for s in x["signals"])
    reasons = Counter(m for x in actions for m in x["judge"])
    key = _load_key()
    gids = {it["gid"] for it in selected}
    controls = _control_gids(key, gids)
    for_judge = RF.select_for_judge({x["gid"]: x for x in actions}, controls, a.clean_sample)
    by_reason = Counter(for_judge.values())
    print(
        f"decide/{a.set}: {len(actions)} triaged items ({missing} without triage, skipped); "
        f"{'NOT written' if a.dry_run else 'wrote'} {out_file}"
    )
    if check_file is not None:
        n_dis = sum(1 for x in actions if RF.advisor_disagreements(check.get(x["gid"])))
        print(f"advisor check: {check_file} ({len(check)} items); with disagreement: {n_dis}")
    print(f"T1 statuses: {dict(statuses)}; invalid outputs dropped by task: {dict(dropped)}")
    print(f"signals: {dict(sorted(signals.items()))}")
    print(f"judge reasons: {dict(sorted(reasons.items()))}")
    print(
        f"discarded (index): {sum(1 for x in actions if x['discard'])}; with new header: "
        f"{sum(1 for x in actions if x['header'])}; to rewrite: {sum(1 for x in actions if x['rewrite'])}"
    )
    print(
        f"to judge: {len(for_judge)} = action {by_reason['action']} + clean sample {by_reason['sample']} "
        f"(rate {a.clean_sample}) + controls {by_reason['control']}"
    )
    return 0


def launch(name: str, tasks: list[dict], a: argparse.Namespace) -> dict | None:
    """Print estimate; stop under ``--dry-run`` or empty queue; else execute via ``run_tasks``."""
    work_dir = OUT / "lavoro"
    budget_file = work_dir / "budget.json"
    budget = RR.Budget.from_file(budget_file) if budget_file.exists() else BUDGET_PHASE1
    print(f"{name}/{a.set}: {json.dumps(estimate(tasks), ensure_ascii=False)}\nbudget: {budget}")
    if a.dry_run or not tasks:
        return None
    work_dir.mkdir(parents=True, exist_ok=True)
    if not budget_file.exists():
        BUDGET_PHASE1.save(budget_file)
    res = RR.run_tasks(
        tasks,
        work_dir,
        budget,
        max_parallel=a.max_parallel,
        chunk_size=a.chunk_size,
        validator=valid_output,
        tier=tier_of(a),
    )
    print(
        f"executed {res['executed']}, from cache {res['cached']}, stopped: {res['stopped']}\n"
        + registry_totals(work_dir, tier_of(a))
    )
    return res


def status_of(res: dict, tid: str) -> str | None:
    """Task status; ``None`` if not dispatched, ``skipped`` if halted mid-chunk."""
    r = res["results"].get(tid)
    return r["status"] if r else None


def valid_result(res: dict, tid: str) -> dict | None:
    """Parsed JSON output if status is ``ok`` and valid under its suffix vocabulary."""
    r = res["results"].get(tid)
    if not r or r["status"] != "ok":
        return None
    u = R.extract_json(r["output"])
    return u if R.valid_output(tid.split("_", 1)[1], u) else None


def selected_with_actions(a: argparse.Namespace) -> tuple[dict, dict, set[str]]:
    items = load_items()
    gids = {it["gid"] for it in selected_of(a, items)}
    act_p = a.actions or read_path_for("actions", tier_of(a), folder_of(a))
    return items, load_actions(act_p), gids


def _get_rewrite(az: dict) -> dict | None:
    return az.get("rewrite") or az.get("riscrivere")


def _get_header(az: dict) -> dict | None:
    return az.get("header") or az.get("intestazione")


def cmd_repair(a: argparse.Namespace) -> int:
    items, actions, gids = selected_with_actions(a)
    kw = tier_kw(tier_of(a))
    sel = [(g, az) for g, az in sorted(actions.items()) if g in gids and _get_rewrite(az)]
    res = launch("repair", [RF.task_r1(items[g], az, **kw) for g, az in sel], a)
    if res is None:
        return 0
    rows, failed = [], Counter()
    for g, az in sel:
        tid = f"{g}r_R1"
        st = status_of(res, tid)
        if st in (None, "skipped"):
            continue
        u = valid_result(res, tid)
        if u is None:
            rows.append(
                {
                    "gid": g,
                    "new": None,
                    "ok": False,
                    "checks": {"output": "invalid" if st == "ok" else st},
                }
            )
            failed["output"] += 1
            continue
        new_q = " ".join(u["domanda"].split())
        ok, checks = RF.check_rewrite(items[g], new_q, az)
        rows.append({"gid": g, "new": new_q, "ok": ok, "checks": checks})
        failed.update(list(checks))
    merge_jsonl(path_of("rewrites", a), rows)
    print(
        f"rewrites written {len(rows)}/{len(sel)}: ok {sum(r['ok'] for r in rows)}; "
        f"failed checks: {dict(sorted(failed.items()))}"
    )
    return 0 if not res["stopped"] else 3


def cmd_verify(a: argparse.Namespace) -> int:
    items, actions, gids = selected_with_actions(a)
    tier = tier_of(a)
    kw = tier_kw(tier)
    rewrites = {r["gid"]: r for r in read_if_exists(read_path_of("rewrites", a))}
    sel = [
        g
        for g in sorted(rewrites)
        if g in gids and rewrites[g]["ok"] and _get_rewrite(actions.get(g) or {})
    ]
    triage, _ = load_triage(tier, folder=folder_of(a))
    tasks, scope = [], {}
    for g in sel:
        rw = _get_rewrite(actions[g]) or {}
        reasons = rw.get("reasons", rw.get("motivi")) or []
        scope[g] = "scope" in reasons or "ambito" in reasons
        t3a = triage.get(g, {}).get("T3a")
        t3a_text = json.dumps(t3a, ensure_ascii=False) if scope[g] and t3a else None
        new_q = rewrites[g].get("new", rewrites[g].get("nuova"))
        tasks += RF.verify_tasks(items[g], new_q, t3a_text, **kw)
    res = launch("verify", tasks, a)
    if res is None:
        return 0
    rows = []
    task_ids = {c["id"] for c in tasks}
    for g in sel:
        expected = [t for t in (f"{g}v_T1", f"{g}v_T2", f"{g}v_T3b") if t in task_ids]
        if any(status_of(res, t) in (None, "skipped") for t in expected):
            continue
        t1v, t2v, t3bv = (valid_result(res, f"{g}v_{n}") for n in ("T1", "T2", "T3b"))
        p1v = RF.compute_p1(doc_text(items[g]["doc_id"]), items[g], t1v)
        ok, checks = RF.verify_ok(actions[g], p1v, t2v, t3bv)
        new_q = rewrites[g].get("new", rewrites[g].get("nuova"))
        rows.append(
            {
                "gid": g,
                "new": new_q,
                "T1v": p1v["status"],
                "T2v": t2v["autonoma"] if t2v else None,
                "T3bv": t3bv["nomina"] if t3bv else None,
                "ok": ok,
                "checks": checks,
            }
        )
    merge_jsonl(path_of("verify", a), rows)
    bad = Counter(c for r in rows for c in r["checks"])
    print(
        f"verifications written {len(rows)}/{len(sel)}: ok {sum(r['ok'] for r in rows)}; "
        f"failed checks: {dict(sorted(bad.items()))}"
    )
    return 0 if not res["stopped"] else 3


def cmd_judge(a: argparse.Namespace) -> int:
    items, actions, gids = selected_with_actions(a)
    key = _load_key()
    controls = _control_gids(key, gids)
    why = RF.select_for_judge(
        {g: az for g, az in actions.items() if g in gids}, controls, a.clean_sample
    )
    tier = tier_of(a)
    kw = tier_kw(tier)
    rewrites = {r["gid"]: r for r in read_if_exists(read_path_of("rewrites", a))}
    verifies = {r["gid"]: r for r in read_if_exists(read_path_of("verify", a))}
    tasks, proposals = [], {}
    for g in why:
        az = actions.get(g) or {}
        new_q = RF.proposed_question(az, rewrites.get(g), verifies.get(g))
        hdr = _get_header(az)
        header = RF.header_text_from_ids(items[g], hdr["ids"]) if hdr else None
        proposals[g] = {"question": bool(new_q), "header": bool(header)}
        tasks.append(RF.task_judge(items[g], az, new_q, header, **kw))
    by_why = Counter(why.values())
    print(
        f"judge/{a.set}: {len(why)} items = action {by_why['action']} + clean sample "
        f"{by_why['sample']} (rate {a.clean_sample}) + controls {by_why['control']}; "
        f"with proposed question {sum(p['question'] for p in proposals.values())}, "
        f"with proposed header {sum(p['header'] for p in proposals.values())}"
    )
    res = launch("judge", tasks, a)
    if res is None:
        return 0
    rows, n_invalid = [], 0
    for g in why:
        st = status_of(res, f"{g}g_J")
        if st in (None, "skipped"):
            continue
        has_prop = proposals[g]["question"] or proposals[g]["header"]
        jud = RF.parse_judgment(valid_result(res, f"{g}g_J"), has_prop)
        if jud is None:
            n_invalid += 1
            jud = {
                "corretta": None,
                "autonoma": None,
                "scelta": None,
                "motivo": None,
                "error": "invalid_output",
            }
        rows.append({"gid": g, **jud, "why": why[g], "proposal": proposals[g]})
    merge_jsonl(path_of("judge", a), rows)
    print(f"judgments written {len(rows)}/{len(why)} (invalid outputs: {n_invalid})")
    for reason in ("action", "sample", "control"):
        r = [x for x in rows if x["why"] == reason and not x.get("error")]
        print(
            f"  {reason}: {len(r)} -> corretta {dict(Counter(x['corretta'] for x in r))}, autonoma "
            f"{dict(Counter(x['autonoma'] for x in r))}, scelta {dict(Counter(x['scelta'] for x in r))}"
        )
    ctrl_rows = [x for x in rows if x["why"] == "control" and not x.get("error")]
    print(
        f"negative controls discarded: {sum(x['scelta'] == 'scarta' for x in ctrl_rows)}/{len(ctrl_rows)} "
        f"(expected >= 9/10, 0 edited)"
    )
    samp_rows = [x for x in rows if x["why"] == "sample" and not x.get("error")]
    print(
        f"clean sample ok (corretta=si, autonoma=si, scelta=originale): "
        f"{sum(x['corretta'] == 'si' and x['autonoma'] == 'si' and x['scelta'] == 'originale' for x in samp_rows)}/{len(samp_rows)}"
    )
    return 0 if not res["stopped"] else 3


# --------------------------------------------------------------------------- check (advisor)


def cmd_check(a: argparse.Namespace) -> int:
    """Trivial-tier advisor: Terra repeats T1, T2, T4 blindly and compares against tier triage."""
    if not 0 <= a.rate <= 1:
        raise SystemExit(f"--rate must be between 0 and 1, got {a.rate}")
    tier = tier_of(a)
    items = load_items()
    gids = [it["gid"] for it in selected_of(a, items)]
    p_actions = a.actions or read_path_for("actions", tier, folder_of(a))
    actions: dict[str, dict] = {}
    if p_actions.exists():
        actions = {r["gid"]: r for r in read_jsonl(p_actions)}
    elif a.dry_run or a.rate >= 1.0:
        print(
            f"WARNING: missing {p_actions}: no items marked touched, applying rate to all "
            f"(rate {a.rate})"
        )
    else:
        raise SystemExit(f"missing {p_actions}: run `decide` first (or use --rate 1.0)")
    triage, _ = load_triage(tier, required=not a.dry_run, folder=folder_of(a))
    if not triage and not a.dry_run:
        raise SystemExit(f"triage for {tier} is empty: nothing to compare")
    why = RF.select_for_advisor(actions, gids, a.rate)
    without_triage = []
    if triage:
        without_triage = [g for g in why if g not in triage]
        why = {g: v for g, v in why.items() if g in triage}
    elif a.dry_run:
        print(f"WARNING: triage for {tier} not run yet: estimating over full set")
    tasks: list[dict] = []
    for g in why:
        tasks += RF.advisor_tasks(items[g], with_t4=RF.needs_advisor_t4(items[g]))
    by_why = Counter(why.values())
    n_skip_t4 = sum(1 for g in why if not RF.needs_advisor_t4(items[g]))
    print(
        f"check/{a.set} (tier {tier}, rate {a.rate}): {len(why)} items = touched "
        f"{by_why['touched']} + sample {by_why['sample']}; missing triage (skipped): {len(without_triage)}; "
        f"T4 skipped via d3 on {n_skip_t4}; advisor model: {R.ADVISOR[0]} thinking {R.ADVISOR[1]}"
    )
    res = launch("check", tasks, a)
    if res is None:
        return 0
    rows = []
    for g, reason in why.items():
        with_t4 = RF.needs_advisor_t4(items[g])
        expected = [f"{g}c_{t}" for t in RF.ADVISOR_TASKS if t != "T4" or with_t4]
        if any(status_of(res, t) in (None, "skipped") for t in expected):
            continue
        advisor = {t: valid_result(res, f"{g}c_{t}") for t in RF.ADVISOR_TASKS}
        text = doc_text(items[g]["doc_id"])
        rows.append(RF.compare_advisor(text, items[g], triage[g], advisor, with_t4, reason))
    out_p = path_of("check", a)
    merge_jsonl(out_p, rows)
    rates = RF.agreement_rates(rows)
    print(f"advisor check written for {len(rows)}/{len(why)} items: {out_p}")
    for t, v in rates["by_task"].items():
        acc = "n/a" if v["rate"] is None else f"{v['rate']:.1%}"
        print(
            f"  {t}: agreement {acc} ({v['agrees']}/{v['n']}), disagreements {v['disagrees']}, "
            f"incomparable {v['incomparable']}"
        )
    print(f"items with at least one disagreement: {rates['with_disagreement']}/{rates['n_items']}")
    return 0 if not res["stopped"] else 3


# --------------------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare", help="Phase 0: items, candidates, checks, Phase 1 subsets")
    pr.add_argument("--seed", type=int, default=SEED)
    pr.set_defaults(f=cmd_prepare)
    tier_help = (
        "model tier variant (repair.TIERS); non-r1 tiers write to OUT/<NAME>/ while shared inputs "
        "and lavoro/ stay in OUT"
    )
    tranche_help = "only slice I (0-based) of DIM items ordered by gid: [I*DIM, (I+1)*DIM)"
    dir_help = (
        "write result files (triage, actions, rewrites, verify, judge, check_l1) into "
        "OUT/phase2/NAME/ (or OUT/fase2/NAME/ if fase2 exists); overrides --tier"
    )
    for name, fn, help_text in (
        ("plan", cmd_plan, "task counts and estimated tokens, without calling any model"),
        ("run", cmd_run, "execute a step under budgets, disk cache, and circuit breaker"),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("step", choices=["triage"])
        sp.add_argument("--set", choices=["phase1a", "phase1", "all"], required=True)
        sp.add_argument("--tier", choices=list(R.TIERS), default="r1", help=tier_help)
        sp.add_argument("--tranche", default=None, metavar="I:DIM", help=tranche_help)
        if name == "run":
            sp.add_argument("--dir", default=None, metavar="NAME", help=dir_help)
            sp.add_argument("--max-parallel", type=int, default=8)
            sp.add_argument(
                "--chunk-size", type=int, default=60, help="tasks per chunk (without splitting item DAGs)"
            )
            sp.add_argument("--dry-run", action="store_true")
        sp.set_defaults(f=fn)
    for name, fn, help_text in (
        ("decide", cmd_decide, "no models: map triage to actions.jsonl"),
        ("repair", cmd_repair, "R1 (Luna): minimal rewrite and deterministic checks"),
        ("verify", cmd_verify, "T1/T2/T3b (Luna) on passing rewrites"),
        ("judge", cmd_judge, "Sol judge: actions, clean sample, negative controls"),
        ("check", cmd_check, "blind advisor (Terra) on T1/T2/T4 vs triage"),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--set", choices=["phase1a", "phase1", "all"], required=True)
        sp.add_argument("--tier", choices=list(R.TIERS), default="r1", help=tier_help)
        sp.add_argument("--tranche", default=None, metavar="I:DIM", help=tranche_help)
        sp.add_argument("--dir", default=None, metavar="NAME", help=dir_help)
        sp.add_argument(
            "--actions",
            type=Path,
            default=None,
            help="actions file (`decide` writes it, others read it; default: tier actions.jsonl)",
        )
        sp.add_argument("--dry-run", action="store_true")
        if name == "decide":
            sp.add_argument(
                "--check",
                type=Path,
                default=None,
                help="advisor check_l1.jsonl: disagreements add advisor_disagrees signals/reasons",
            )
        if name == "check":
            sp.add_argument(
                "--rate",
                type=float,
                default=1.0,
                help="fraction of untouched items sampled for checking (1.0 = entire set)",
            )
        if name in ("decide", "judge"):
            sp.add_argument(
                "--clean-sample",
                type=float,
                default=0.10,
                help="fraction of untouched items sent to judge (false negatives)",
            )
        if name != "decide":
            sp.add_argument("--max-parallel", type=int, default=16)
            sp.add_argument(
                "--chunk-size", type=int, default=60, help="tasks per chunk (without splitting item DAGs)"
            )
        sp.set_defaults(f=fn)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
