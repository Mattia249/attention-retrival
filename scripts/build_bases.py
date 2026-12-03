#!/usr/bin/env python3
"""Build document bases for the synthetic v2 dataset (synth-v2).

A base is the pool of documents searched by the retriever: a question is valid only if it has
a unique answer within its base. Reads ``data/splits/documents.csv``,
``data/splits/esclusi_estrazione.json``, ``data/extracted/<doc_id>/``, and (for year metadata)
``data/raw/corpus/manifest.jsonl``. For each split (``train``, ``dev``, ``test``) it produces
three base regimes, reported separately:

- ``tipica`` (typical): 3 to 6 documents, at most one per type, distinct issuers, mixed
  languages (``it``/``en``). Sampled with a fixed seed; sampling prioritizes documents below
  minimum coverage so every document appears in at least ``--min-coverage`` typical bases.
- ``difficile`` (hard): 4 to 10 documents with multiple documents of the same type. Each base
  includes a near-twin pair (same type, same language, same issuer/family) whenever the split
  contains one, reinforced with additional documents of the same type.
- ``grande`` (large): a single base per split containing all usable documents in that split.

Rules:
- Only documents with role ``principale`` are used. ``controllo_facile`` (CUAD contracts) are
  strictly excluded to avoid contaminating an external benchmark.
- Only documents with ``text.txt`` present and not listed in ``esclusi_estrazione.json`` are used.
- Every base belongs to a single split: bases never mix splits.
- Group checks verify that no group appears in more than one real split (``train``, ``dev``,
  ``test``); any error aborts the script.
- Metadata (type, issuer, group, language, year) are used ONLY to construct bases and are stored
  as base metadata. No retrieval component (indexer, retriever, model, prompt, evaluation)
  may consume them as input or signal.

Outputs: ``<out-dir>/basi.json`` and ``<out-dir>/basi.riepilogo.json`` (stdlib only, CPU only).
Sampling is deterministic given ``--seed``: each ``(seed, split, regime)`` uses its own RNG
so changing ``--n-hard`` never alters typical bases.

Usage:
    .venv/Scripts/python.exe -X utf8 scripts/build_bases.py --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL_SPLITS = ("train", "dev", "test")
REGIMES = ("tipica", "difficile", "grande")
TYPICAL_MIN, TYPICAL_MAX = 3, 6
HARD_MIN, HARD_MAX = 4, 10
DEFAULT_N_TYPICAL = {"train": 300, "dev": 40, "test": 40}
DEFAULT_N_HARD = {"train": 150, "dev": 25, "test": 25}
VERSION = 1

WARNING_NOTICE = (
    "Metadata (type, issuer, group, language, year) are used ONLY to build bases. "
    "No system component (indexer, retriever, model, prompt, evaluation) may use them "
    "as an input or signal: a base is simply a set of doc_ids."
)

# Distinct split groups belonging to the same real-world issuer (subsidiaries, research centers,
# brands). Each group maps to a canonical family used for issuer uniqueness and near-twin pairs,
# derived from normalized name collisions (Aeroporto di Bologna, Confindustria, Fineco/FinecoBank,
# Intesa Sanpaolo, Siemens/Siemens Energy, Unilever/Unilever Nigeria, Conad).
FAMILIES = {
    "g-aeroportodibologna": "aeroporto-bologna",
    "g-aeroportogmarconidibolognaadb": "aeroporto-bologna",
    "g-aeroportoguglielmomarconidibologna": "aeroporto-bologna",
    "g-confindustria": "confindustria",
    "g-confindustriacentrostudi": "confindustria",
    "g-confindustriavenetoest": "confindustria",
    "g-fineco": "fineco",
    "g-finecobank": "fineco",
    "g-intesasanpaolo": "intesa-sanpaolo",
    "g-intesasanpaoloinnovationcenter": "intesa-sanpaolo",
    "g-intesasanpaoloresearch": "intesa-sanpaolo",
    "g-siemens": "siemens",
    "g-siemensenergy": "siemens",
    "g-unilever": "unilever",
    "g-unilevernigeria": "unilever",
    "g-conad": "conad",
    "g-conadcentronord": "conad",
}


def _error(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)


def _parse_split_map(text: str, default: dict[str, int], name: str) -> dict[str, int]:
    """Parse ``'train=300,dev=40,test=40'``; omitted splits keep their defaults."""
    mapping = dict(default)
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, value = part.partition("=")
        key = key.strip()
        if key not in REAL_SPLITS or not value.strip().isdigit():
            raise SystemExit(f"{name}: invalid format '{part}' (expected split=int)")
        mapping[key] = int(value)
    return mapping


def year_status(a: dict, b: dict) -> str:
    if a["anno"] is None or b["anno"] is None:
        return "anno_ignoto"
    return "anni_diversi" if a["anno"] != b["anno"] else "stesso_anno"


def load_documents(root: Path) -> tuple[list[dict], list[dict], dict]:
    """Return ``(all_rows, usable_docs_sorted_by_doc_id, dropped_counts)``."""
    rows = list(
        csv.DictReader((root / "data/splits/documents.csv").open(encoding="utf-8", newline=""))
    )
    excluded = json.loads(
        (root / "data/splits/esclusi_estrazione.json").read_text(encoding="utf-8")
    )["esclusi"]

    years: dict[str, int | None] = {}
    manifest = root / "data/raw/corpus/manifest.jsonl"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                years[m["doc_id"]] = m.get("anno") if "anno" in m else m.get("year")

    dropped: Counter = Counter()
    usable = []
    for r in rows:
        if r["ruolo"] != "principale":
            dropped[f"ruolo={r['ruolo']}"] += 1
            continue
        if r["doc_id"] in excluded:
            dropped["esclusi_estrazione"] += 1
            continue
        if not (root / "data/extracted" / r["doc_id"] / "text.txt").is_file():
            dropped["senza_text_txt"] += 1
            continue
        if r["split"] not in REAL_SPLITS:
            dropped[f"split={r['split']}"] += 1
            continue
        if r["tipo"] == "contratto":
            raise SystemExit(
                f"document {r['doc_id']} has type 'contratto' among main docs: check failed"
            )
        usable.append(
            {
                "doc_id": r["doc_id"],
                "split": r["split"],
                "tipo": r["tipo"],
                "lingua": r["lingua"],
                "emittente": r["emittente"],
                "gruppo": r["gruppo"],
                "famiglia": FAMILIES.get(r["gruppo"], r["gruppo"]),
                "anno": years.get(r["doc_id"]),
            }
        )
    usable.sort(key=lambda d: d["doc_id"])
    return rows, usable, dict(dropped)


def check_groups(rows: list[dict], usable: list[dict]) -> tuple[list[str], list[str]]:
    """Return ``(errors, warnings)``. Error if any group appears in multiple real splits."""
    errors, warnings = [], []
    by_group: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["split"] in REAL_SPLITS:
            by_group[r["gruppo"]].add(r["split"])
    for g in sorted(by_group):
        if len(by_group[g]) > 1:
            errors.append(f"group {g} appears in multiple splits: {sorted(by_group[g])}")

    by_group_u: dict[str, set[str]] = defaultdict(set)
    by_family: dict[str, set[str]] = defaultdict(set)
    for d in usable:
        by_group_u[d["gruppo"]].add(d["split"])
        by_family[d["famiglia"]].add(d["split"])
    for g in sorted(by_group_u):
        if len(by_group_u[g]) > 1:
            errors.append(f"usable group {g} appears in multiple splits: {sorted(by_group_u[g])}")
    for f in sorted(by_family):
        if len(by_family[f]) > 1:
            warnings.append(
                f"usable issuer family {f} appears in multiple splits: {sorted(by_family[f])}"
            )
    return errors, warnings


def near_twin_pairs(docs: list[dict]) -> list[tuple[dict, dict, str]]:
    """Same-split document pairs sharing type, language, and issuer family."""
    out = []
    for i, a in enumerate(docs):
        for b in docs[i + 1 :]:
            if a["tipo"] == b["tipo"] and a["lingua"] == b["lingua"] and a["famiglia"] == b["famiglia"]:
                out.append((a, b, year_status(a, b)))
    return out


def _pick_typical(
    by_type: dict, types: list[str], cov: dict, min_cov: int, rng: random.Random
) -> list[dict]:
    n = rng.randint(TYPICAL_MIN, TYPICAL_MAX)

    def sort_key(t: str):
        docs_t = by_type[t]
        below = any(cov[d["doc_id"]] < min_cov for d in docs_t)
        min_c = min(cov[d["doc_id"]] for d in docs_t)
        return (0 if below else 1, min_c, rng.random())

    picked: list[dict] = []
    families: set[str] = set()
    for t in sorted(types, key=sort_key):
        if len(picked) == n:
            break
        candidates = [d for d in by_type[t] if d["famiglia"] not in families]
        if not candidates:
            continue
        d = min(candidates, key=lambda x: (cov[x["doc_id"]], rng.random()))
        picked.append(d)
        families.add(d["famiglia"])
    return picked


def _ensure_mixed_languages(picked: list[dict], by_type: dict, cov: dict) -> list[dict]:
    """If the base is monolingual, swap one doc with another language of the same type."""
    if len({d["lingua"] for d in picked}) > 1:
        return picked
    for i, d in enumerate(picked):
        other_families = {x["famiglia"] for j, x in enumerate(picked) if j != i}
        alternatives = [
            x
            for x in by_type[d["tipo"]]
            if x["lingua"] != d["lingua"] and x["famiglia"] not in other_families
        ]
        if alternatives:
            replacement = min(alternatives, key=lambda x: (cov[x["doc_id"]], x["doc_id"]))
            return picked[:i] + [replacement] + picked[i + 1 :]
    return picked


def _is_mixed(base: list[dict]) -> bool:
    return len({x["lingua"] for x in base}) > 1


def repair_coverage(bases: list[list[dict]], docs: list[dict], min_cov: int) -> int:
    """Bring each doc to at least ``min_cov`` typical bases without changing base count.

    For any doc below ``min_cov``, tries in order:
    1) adding it to a base missing its type and having fewer than ``TYPICAL_MAX`` docs;
    2) replacing a same-type doc in an existing base that has surplus coverage.
    Both steps preserve one-doc-per-type, distinct issuer families, and mixed languages when
    the base was already mixed. Returns the number of edits made.
    """
    cov: Counter = Counter(d["doc_id"] for b in bases for d in b)
    edits = 0
    for d in sorted(docs, key=lambda x: x["doc_id"]):
        doc_id = d["doc_id"]
        while cov[doc_id] < min_cov:
            done = False
            for b in bases:
                if len(b) >= TYPICAL_MAX or any(x["tipo"] == d["tipo"] for x in b):
                    continue
                if any(x["famiglia"] == d["famiglia"] for x in b):
                    continue
                b.append(d)
                b.sort(key=lambda x: x["doc_id"])
                done = True
                break
            if not done:
                for b in bases:
                    for j, x in enumerate(b):
                        if x["tipo"] != d["tipo"] or cov[x["doc_id"]] <= min_cov:
                            continue
                        others = b[:j] + b[j + 1 :]
                        if any(y["famiglia"] == d["famiglia"] for y in others):
                            continue
                        updated = sorted(others + [d], key=lambda y: y["doc_id"])
                        if _is_mixed(b) and not _is_mixed(updated):
                            continue
                        b[:] = updated
                        cov[x["doc_id"]] -= 1
                        done = True
                        break
                    if done:
                        break
            if not done:
                break
            cov[doc_id] += 1
            edits += 1
    return edits


def build_typical_bases(
    docs: list[dict], n_bases: int, min_cov: int, rng: random.Random
) -> tuple[list[list[dict]], int]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_type[d["tipo"]].append(d)
    types = sorted(by_type)
    cov = {d["doc_id"]: 0 for d in docs}
    bases = []
    for _ in range(n_bases):
        picked: list[dict] = []
        for _attempt in range(200):
            picked = _pick_typical(by_type, types, cov, min_cov, rng)
            if len(picked) >= TYPICAL_MIN:
                break
        if len(picked) < TYPICAL_MIN:
            raise SystemExit("unable to build a typical base with 3 documents: check input data")
        picked = _ensure_mixed_languages(picked, by_type, cov)
        for d in picked:
            cov[d["doc_id"]] += 1
        bases.append(sorted(picked, key=lambda d: d["doc_id"]))
    repairs = repair_coverage(bases, docs, min_cov)
    return bases, repairs


def build_hard_bases(
    docs: list[dict], pairs: list, n_bases: int, rng: random.Random
) -> list[list[dict]]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_type[d["tipo"]].append(d)
    multi_types = sorted(t for t in by_type if len(by_type[t]) >= 2)
    cov = {d["doc_id"]: 0 for d in docs}
    pair_cov = [0] * len(pairs)
    bases = []
    for _ in range(n_bases):
        n = rng.randint(HARD_MIN, HARD_MAX)
        if pairs:
            i = min(
                range(len(pairs)),
                key=lambda k: (pair_cov[k], 0 if pairs[k][2] != "stesso_anno" else 1, rng.random()),
            )
            pair_cov[i] += 1
            a, b, _status = pairs[i]
            picked = [a, b]
        else:
            t = rng.choice(multi_types)
            picked = rng.sample(by_type[t], 2)
        base_type = picked[0]["tipo"]
        present = {d["doc_id"] for d in picked}

        # Reinforce with extra docs of the same type to make the base harder
        extra = rng.randint(1, 2)
        for _ in range(extra):
            if len(picked) >= n:
                break
            pool = [d for d in by_type[base_type] if d["doc_id"] not in present]
            if not pool:
                break
            d = min(pool, key=lambda x: (cov[x["doc_id"]], rng.random()))
            picked.append(d)
            present.add(d["doc_id"])

        # Fill remaining slots with least-covered docs
        while len(picked) < n:
            pool = [d for d in docs if d["doc_id"] not in present]
            if not pool:
                break
            d = min(pool, key=lambda x: (cov[x["doc_id"]], rng.random()))
            picked.append(d)
            present.add(d["doc_id"])

        for d in picked:
            cov[d["doc_id"]] += 1
        bases.append(sorted(picked, key=lambda d: d["doc_id"]))
    return bases


def _make_base(
    base_id: str, regime: str, split: str, docs: list[dict], pair_count: int
) -> dict:
    # Preserve on-disk basi.json record keys for downstream compatibility
    types = Counter(d["tipo"] for d in docs)
    langs = Counter(d["lingua"] for d in docs)
    return {
        "id": base_id,
        "regime": regime,
        "split": split,
        "doc_ids": [d["doc_id"] for d in docs],
        "n_doc": len(docs),
        "tipi": dict(sorted(types.items())),
        "lingue": dict(sorted(langs.items())),
        "emittenti": sorted({d["emittente"] for d in docs}),
        "max_per_tipo": max(types.values()),
        "lingua_mista": len(langs) > 1,
        "coppie_quasi_gemelle": pair_count,
    }


def _verify_base(
    base: dict, split_docs: dict[str, dict], has_pairs: bool, errors: list[str]
) -> None:
    ids = base["doc_ids"]
    base_id = base["id"]
    if len(ids) != len(set(ids)):
        errors.append(f"{base_id}: duplicate doc_ids")
    if not set(ids) <= set(split_docs):
        errors.append(f"{base_id}: documents outside split {base['split']}")
    if any(split_docs[i]["split"] != base["split"] for i in ids if i in split_docs):
        errors.append(f"{base_id}: document from another split")
    regime = base["regime"]
    if regime == "tipica":
        if not TYPICAL_MIN <= base["n_doc"] <= TYPICAL_MAX:
            errors.append(f"{base_id}: {base['n_doc']} docs, expected {TYPICAL_MIN}-{TYPICAL_MAX}")
        if base["max_per_tipo"] != 1:
            errors.append(f"{base_id}: more than one document per type")
        families = [split_docs[i]["famiglia"] for i in ids]
        if len(families) != len(set(families)):
            errors.append(f"{base_id}: non-distinct issuer families")
    elif regime == "difficile":
        if not HARD_MIN <= base["n_doc"] <= HARD_MAX:
            errors.append(f"{base_id}: {base['n_doc']} docs, expected {HARD_MIN}-{HARD_MAX}")
        if base["max_per_tipo"] < 2:
            errors.append(f"{base_id}: no repeated document type")
        if has_pairs and base["coppie_quasi_gemelle"] < 1:
            errors.append(f"{base_id}: no near-twin pair despite split having pairs")
    elif regime == "grande":
        if set(ids) != set(split_docs):
            errors.append(f"{base_id}: missing documents from split")


def _stats(values: list) -> dict:
    if not values:
        return {"min": None, "mediana": None, "max": None}
    med = statistics.median(values)
    if float(med).is_integer():
        med = int(med)
    return {"min": min(values), "mediana": med, "max": max(values)}


def _coverage(doc_ids: list[str], bases: list[dict]) -> dict[str, int]:
    c: Counter = Counter()
    for b in bases:
        c.update(b["doc_ids"])
    return {d: c.get(d, 0) for d in doc_ids}


def summarize_split(
    split: str, docs: list[dict], bases: list[dict], pairs: list, min_cov: int, n_typical: int
) -> dict:
    ids = [d["doc_id"] for d in docs]
    regimes = {}
    for regime in REGIMES:
        bs = [b for b in bases if b["regime"] == regime]
        regimes[regime] = {
            "basi": len(bs),
            "n_doc_per_base": _stats([b["n_doc"] for b in bs]),
            "max_docs_stesso_tipo_per_base": _stats([b["max_per_tipo"] for b in bs]),
            "basi_con_lingue_miste": sum(1 for b in bs if b["lingua_mista"]),
            "basi_con_coppia_quasi_gemella": sum(1 for b in bs if b["coppie_quasi_gemelle"] > 0),
        }

    coverage = {}
    for regime in REGIMES:
        bs = [b for b in bases if b["regime"] == regime]
        c = _coverage(ids, bs)
        coverage[regime] = {
            "per_documento": _stats(list(c.values())),
            "mai_coperti": sorted(k for k, v in c.items() if v == 0),
        }
    c_typ = _coverage(ids, [b for b in bases if b["regime"] == "tipica"])
    coverage["tipica"]["sotto_minimo"] = sorted(k for k, v in c_typ.items() if v < min_cov)
    c_all = _coverage(ids, bases)
    coverage["tutte_le_basi"] = {
        "per_documento": _stats(list(c_all.values())),
        "mai_coperti": sorted(k for k, v in c_all.items() if v == 0),
    }

    by_type = Counter(d["tipo"] for d in docs)
    feasibility = []
    for doc_type in sorted(by_type):
        k = by_type[doc_type]
        limit = k * min_cov
        feasibility.append(
            {
                "tipo": doc_type,
                "documenti": k,
                "limite_inferiore_basi_tipiche": limit,
                "n_tipica": n_typical,
                "fattibile": limit <= n_typical,
            }
        )

    statuses = Counter(s for _, _, s in pairs)
    return {
        "documenti_usabili": len(docs),
        "documenti_per_tipo": dict(sorted(by_type.items())),
        "documenti_per_lingua": dict(sorted(Counter(d["lingua"] for d in docs).items())),
        "coppie_quasi_gemelle": {
            "totale": len(pairs),
            "anni_diversi": statuses.get("anni_diversi", 0),
            "stesso_anno": statuses.get("stesso_anno", 0),
            "anno_ignoto": statuses.get("anno_ignoto", 0),
        },
        "basi": regimes,
        "copertura": coverage,
        "fattibilita_copertura_tipica": feasibility,
    }


def _print_base(base: dict, docs_by_id: dict[str, dict]) -> None:
    print(f"  {base['id']}  ({base['n_doc']} doc, types={base['tipi']}, langs={base['lingue']})")
    for i in base["doc_ids"]:
        d = docs_by_id[i]
        print(f"      {i}  {d['tipo']:<28} {d['lingua']}  {d['emittente']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build document bases for the synth-v2 dataset.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-typical", default="train=300,dev=40,test=40", help="typical bases per split")
    p.add_argument("--n-hard", default="train=150,dev=25,test=25", help="hard bases per split")
    p.add_argument("--min-coverage", type=int, default=3)
    p.add_argument("--out-dir", default="data/synth-v2")
    args = p.parse_args(argv)

    if args.min_coverage < 0:
        _error("--min-coverage cannot be negative")
        return 1
    n_typical = _parse_split_map(args.n_typical, DEFAULT_N_TYPICAL, "--n-typical")
    n_hard = _parse_split_map(args.n_hard, DEFAULT_N_HARD, "--n-hard")

    rows, usable, dropped = load_documents(ROOT)
    errors, warnings = check_groups(rows, usable)
    if errors:
        for e in errors:
            _error(e)
        return 1
    for w in warnings:
        print(f"WARNING: {w}")

    print(f"Usable documents (principale, with text.txt, non-excluded): {len(usable)}")
    print(f"Dropped: {dropped}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    all_bases: list[dict] = []
    summary: dict = {}
    docs_by_split: dict[str, dict] = {}
    verify_errors: list[str] = []
    for split in REAL_SPLITS:
        docs = [d for d in usable if d["split"] == split]
        docs_by_id = {d["doc_id"]: d for d in docs}
        docs_by_split[split] = docs_by_id
        pairs = near_twin_pairs(docs)
        has_pairs = bool(pairs)

        # Keep legacy regime tags in the seed string so sampling stays byte-identical
        rng_t = random.Random(f"{args.seed}|{split}|tipica")
        rng_d = random.Random(f"{args.seed}|{split}|difficile")
        typ, repairs = build_typical_bases(docs, n_typical[split], args.min_coverage, rng_t)
        hard = build_hard_bases(docs, pairs, n_hard[split], rng_d)
        large = [sorted(docs, key=lambda d: d["doc_id"])]

        split_bases: list[dict] = []
        for regime, group_list in (("tipica", typ), ("difficile", hard), ("grande", large)):
            for i, group_docs in enumerate(group_list):
                base_ids = {d["doc_id"] for d in group_docs}
                n_pairs = sum(
                    1 for a, b, _ in pairs if a["doc_id"] in base_ids and b["doc_id"] in base_ids
                )
                b = _make_base(f"{split}-{regime}-{i:04d}", regime, split, group_docs, n_pairs)
                _verify_base(b, docs_by_id, has_pairs, verify_errors)
                split_bases.append(b)
        all_bases.extend(split_bases)

        summary[split] = summarize_split(
            split, docs, split_bases, pairs, args.min_coverage, n_typical[split]
        )
        summary[split]["parametri"] = {
            "n_tipica": n_typical[split],
            "n_difficile": n_hard[split],
            "n_grande": 1,
            "riparazioni_copertura_tipica": repairs,
        }

    if verify_errors:
        for e in verify_errors:
            _error(e)
        return 1

    bases_json = {
        "versione": VERSION,
        "seme": args.seed,
        "avvertenza": WARNING_NOTICE,
        "parametri": {
            "min_copertura": args.min_coverage,
            "n_tipica": n_typical,
            "n_difficile": n_hard,
        },
        "per_split": {split: [b for b in all_bases if b["split"] == split] for split in REAL_SPLITS},
    }
    summary_json = {
        "versione": VERSION,
        "seme": args.seed,
        "avvertenza": WARNING_NOTICE,
        "scarti_documenti": dropped,
        "gruppi_controllo": {"errori": errors, "avvisi": warnings},
        "per_split": summary,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "basi.json").write_text(
        json.dumps(bases_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "basi.riepilogo.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print()
    print(f"Wrote: {out_dir / 'basi.json'}")
    print(f"Wrote: {out_dir / 'basi.riepilogo.json'}")
    print()
    for split in REAL_SPLITS:
        r = summary[split]
        print(f"== {split}: {r['documenti_usabili']} usable documents")
        print(f"   types: {r['documenti_per_tipo']}")
        print(f"   languages: {r['documenti_per_lingua']}")
        for regime in REGIMES:
            print(f"   {regime} bases: {r['basi'][regime]['basi']}")
        cov = r["copertura"]["tipica"]["per_documento"]
        print(f"   typical coverage per doc: min {cov['min']} / median {cov['mediana']} / max {cov['max']}")
        print(f"   typical coverage repairs: {r['parametri']['riparazioni_copertura_tipica']}")
        print(
            f"   below min typical coverage: {len(r['copertura']['tipica']['sotto_minimo'])} "
            f"{r['copertura']['tipica']['sotto_minimo']}"
        )
        print(
            f"   never covered by typical: {len(r['copertura']['tipica']['mai_coperti'])}; "
            f"by hard: {len(r['copertura']['difficile']['mai_coperti'])}"
        )
        cg = r["coppie_quasi_gemelle"]
        print(
            f"   near-twin pairs: {cg['totale']} (different years {cg['anni_diversi']}, "
            f"same year {cg['stesso_anno']}, unknown year {cg['anno_ignoto']})"
        )
        for f in r["fattibilita_copertura_tipica"]:
            if not f["fattibile"]:
                print(
                    f"   INFEASIBLE coverage for type {f['tipo']}: "
                    f"{f['limite_inferiore_basi_tipiche']} > {f['n_tipica']}"
                )
        print(
            f"   typical with mixed languages: "
            f"{r['basi']['tipica']['basi_con_lingue_miste']}/{r['basi']['tipica']['basi']}"
        )
        print(
            f"   hard with >= 1 near-twin pair: "
            f"{r['basi']['difficile']['basi_con_coppia_quasi_gemella']}/{r['basi']['difficile']['basi']}"
        )
        print(f"   max docs of same type per hard base: {r['basi']['difficile']['max_docs_stesso_tipo_per_base']}")
        print()

    print("Dev examples, typical bases (first 5):")
    dev_docs = docs_by_split["dev"]
    for b in [b for b in all_bases if b["split"] == "dev" and b["regime"] == "tipica"][:5]:
        _print_base(b, dev_docs)
    print("Dev examples, hard bases (first 3):")
    for b in [b for b in all_bases if b["split"] == "dev" and b["regime"] == "difficile"][:3]:
        _print_base(b, dev_docs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
