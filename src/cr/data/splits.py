"""Stratified, group-based 80/10/10 document splits.

Phase: M0-S2-T3.
Contract: docs/02-data-formats.md §Document Splits.

A group is the unit of splitting: all documents from the same issuer (and any
linked near-duplicates) land in the same split. Otherwise an annual report and its
translation, or next year's edition, would leak dev into training. Roles separate
documents eligible for splitting from distractor/excluded sets:

- ``principale``: hard types in ``it``/``en``; split across train/dev/test;
- ``controllo_facile``: CUAD contracts (linear text, repetitive templates); remain
  in ``train`` as distractors and never enter dev, test, or synthetic generation;
- ``fuori_ambito``: other languages; ``split = escluso``.

Note: preserves the on-disk ``documents.csv`` column names and role/split tokens
for compatibility with existing ``data/splits/documents.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

IN_SCOPE_LANGS = ("it", "en")
CONTROL_TYPE = "contratto"
RATIOS = {"train": 0.8, "dev": 0.1, "test": 0.1}
# Groups larger than this go to train only: dev and test should span many issuers
# rather than two massive annual reports (issuer diversity measures generalization).
MAX_EVAL_GROUP = 3
COLUMNS = (
    "doc_id",
    "split",
    "ruolo",
    "tipo",
    "lingua",
    "emittente",
    "gruppo",
    "pagine",
    "path",
)

_SUFFIXES = re.compile(
    r"\b(s\s*p\s*a|spa|group|gruppo|holding|holdings|plc|ag|sa|nv|inc|ltd|llc|corp|corporation|"
    r"company|the|co|se|srl|scpa|siiq|bank|banca)\b"
)
_ALIAS = {"bancobilbaovizcayaargentaria": "bbva", "bilbao": "bbva"}


def normalize_issuer(name: str | None) -> str:
    """Stable key: ``Intesa Sanpaolo S.p.A.`` and ``intesa-sanpaolo`` match."""
    t = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    t = t.replace(".", "").replace("&", " and ")
    t = _SUFFIXES.sub(" ", re.sub(r"[^a-z0-9 ]+", " ", t))
    key = re.sub(r"[^a-z0-9]+", "", t)
    return _ALIAS.get(key, key) or "sconosciuta"


def document_role(rec: dict) -> str:
    lang = rec.get("lingua_rilevata") or rec.get("lingua") or rec.get("lang")
    if lang not in IN_SCOPE_LANGS:
        return "fuori_ambito"
    doc_type = rec.get("tipo") or rec.get("type")
    return "controllo_facile" if doc_type == CONTROL_TYPE else "principale"


def build_groups(
    docs: list[dict], pairs: list[tuple[int, int, float]] | None = None
) -> dict[str, str]:
    """``doc_id`` -> group. Merges by issuer (except contracts) and near-duplicate pairs."""
    parent = list(range(len(docs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    by_issuer: dict[str, int] = {}
    for i, d in enumerate(docs):
        if d.get("tipo") == CONTROL_TYPE:
            continue  # each contract is its own issuer: only near-duplicates merge them
        key = normalize_issuer(d.get("emittente"))
        if key in by_issuer:
            union(i, by_issuer[key])
        else:
            by_issuer[key] = i
    for i, j, _ in pairs or []:
        union(i, j)

    names: dict[int, str] = {}
    for i in range(len(docs)):
        r = find(i)
        if r not in names:
            base = docs[r]
            names[r] = (
                f"g-{normalize_issuer(base.get('emittente'))}"
                if base.get("tipo") != CONTROL_TYPE
                else f"g-{base['doc_id']}"
            )
    return {d["doc_id"]: names[find(i)] for i, d in enumerate(docs)}


def _stable_order(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def assign_splits(
    docs: list[dict],
    groups: dict[str, str],
    *,
    seed: int = 0,
    exclude: frozenset[str] = frozenset(),
    max_eval_group: int = MAX_EVAL_GROUP,
    pinned_issuers: dict[str, str] | None = None,
    fixed_groups: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assign ``train/dev/test`` to main document groups, balanced by type and language.

    ``fixed_groups`` (group -> split) freezes prior assignments when adding documents
    (see ``frozen_groups``): overrides ``pinned_issuers`` and rebalances around them.

    ``pinned_issuers`` pins entire issuers (normalized key -> split) to keep specific
    benchmark issuers in dev or test (e.g. Cerved, BBVA) before greedy assignment.

    Deterministic greedy: largest groups first (those exceeding ``max_eval_group``
    documents go to train); each group goes to the split furthest below its 80/10/10
    stratum targets (type, language).
    """
    main_docs = [
        d for d in docs if document_role(d) == "principale" and d["doc_id"] not in exclude
    ]
    stratum = lambda d: (d["tipo"], d.get("lingua_rilevata") or d.get("lingua"))  # noqa: E731
    totals: dict[tuple, int] = defaultdict(int)
    for d in main_docs:
        totals[stratum(d)] += 1

    per_group: dict[str, list[dict]] = defaultdict(list)
    for d in main_docs:
        per_group[groups[d["doc_id"]]].append(d)

    current = {s: defaultdict(int) for s in RATIOS}
    result: dict[str, str] = {}
    order = sorted(per_group, key=lambda g: (-len(per_group[g]), _stable_order(g, seed)))
    pinned = {f"g-{normalize_issuer(k)}": v for k, v in (pinned_issuers or {}).items()}
    pinned.update(fixed_groups or {})
    for g in [g for g in order if g in pinned]:
        for d in per_group[g]:
            result[d["doc_id"]] = pinned[g]
            current[pinned[g]][stratum(d)] += 1
    for g in [g for g in order if g not in pinned]:
        counts: dict[tuple, int] = defaultdict(int)
        for d in per_group[g]:
            counts[stratum(d)] += 1
        best_split, best_score = None, None
        for s, ratio in RATIOS.items():
            if s != "train" and len(per_group[g]) > max_eval_group:
                continue
            p = 0.0
            for st, n in counts.items():
                target = ratio * totals[st]
                p += n * (target - current[s][st]) / max(target, 1e-9)
            # Stable tie-break avoids order-dependent dev/test assignments
            key = (p, _stable_order(g + s, seed))
            if best_score is None or key > best_score:
                best_split, best_score = s, key
        for st, n in counts.items():
            current[best_split][st] += n
        for d in per_group[g]:
            result[d["doc_id"]] = best_split
    return result


def write_splits(
    docs,
    out_csv,
    *,
    seed: int = 0,
    groups: dict[str, str] | None = None,
    duplicates: frozenset[str] = frozenset(),
    pinned_issuers: dict[str, str] | None = None,
    fixed_groups: dict[str, str] | None = None,
    excluded: dict[str, str] | None = None,
) -> dict:
    """Write disjoint, group-level, deterministic splits to ``out_csv``.

    ``duplicates`` are copies (role ``duplicato``, split ``escluso``): only one copy per
    text is retained. Returns summary counts by role and split.
    """
    docs = list(docs)
    groups = groups or build_groups(docs)
    excluded = excluded or {}
    main_splits = assign_splits(
        docs,
        groups,
        seed=seed,
        exclude=duplicates | frozenset(excluded),
        pinned_issuers=pinned_issuers,
        fixed_groups=fixed_groups,
    )

    rows = []
    for d in docs:
        role = (
            "duplicato"
            if d["doc_id"] in duplicates
            else excluded.get(d["doc_id"]) or document_role(d)
        )
        split = {
            "principale": main_splits.get(d["doc_id"], "train"),
            "controllo_facile": "train",
        }.get(role, "escluso")
        rows.append(
            {
                "doc_id": d["doc_id"],
                "split": split,
                "ruolo": role,
                "tipo": d.get("tipo", ""),
                "lingua": d.get("lingua_rilevata") or d.get("lingua", ""),
                "emittente": d.get("emittente", ""),
                "gruppo": groups[d["doc_id"]],
                "pagine": d.get("pagine", ""),
                "path": d.get("path", ""),
            }
        )
    rows.sort(key=lambda r: r["doc_id"])

    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        summary[r["ruolo"]][r["split"]] += 1
    return {k: dict(v) for k, v in summary.items()}


def read_splits(csv_path) -> dict[str, dict]:
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def verify_disjoint(csv_path) -> list[str]:
    """Return split issues: a group in multiple sets, or a control/excluded doc in dev/test."""
    rows = read_splits(csv_path).values()
    issues: list[str] = []
    by_group: dict[str, set] = defaultdict(set)
    for r in rows:
        if r["ruolo"] == "principale" and r["split"] != "escluso":
            by_group[r["gruppo"]].add(r["split"])
        elif r["split"] in ("dev", "test"):
            issues.append(f"{r['doc_id']}: role {r['ruolo']} in {r['split']}")
    issues += [
        f"group {g} appears in multiple splits: {sorted(s)}"
        for g, s in by_group.items()
        if len(s) > 1
    ]
    return issues


def frozen_groups(
    docs: list[dict],
    pairs: list[tuple[int, int, float]],
    old_splits: dict[str, dict],
    duplicates: frozenset[str] = frozenset(),
    *,
    max_eval_group: int = MAX_EVAL_GROUP,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Compute groups and constraints when adding docs without moving existing ones.

    ``old_splits`` is the previous ``documents.csv`` (``read_splits``). Returns
    ``(groups, fixed_groups, excluded)``:

    - ``fixed_groups``: group -> split for groups already holding assigned main docs;
    - ``excluded``: doc_id -> role for NEW documents that cannot be admitted: ``ponte``
      (would bridge groups assigned to different splits) and ``oltre_tetto`` (dev/test
      group already full: one issuer cannot occupy more than ``max_eval_group`` eval docs).

    Previously assigned documents never change role or split.
    """
    excluded: dict[str, str] = {}
    while True:
        out_set = set(excluded)
        valid_pairs = [
            (i, j, s)
            for i, j, s in pairs
            if docs[i]["doc_id"] not in out_set and docs[j]["doc_id"] not in out_set
        ]
        groups = build_groups(docs, valid_pairs)
        old_split_by_group: dict[str, set[str]] = defaultdict(set)
        new_in_group: dict[str, list[str]] = defaultdict(list)
        for d in docs:
            i = d["doc_id"]
            if document_role(d) != "principale" or i in duplicates or i in excluded:
                continue
            v = old_splits.get(i)
            if v is None:
                new_in_group[groups[i]].append(i)
            elif v["ruolo"] == "principale" and v["split"] in RATIOS:
                old_split_by_group[groups[i]].add(v["split"])
        conflicts = [g for g, s in old_split_by_group.items() if len(s) > 1]
        to_exclude = [i for g in conflicts for i in new_in_group[g]]
        if not conflicts:
            break
        if not to_exclude:
            raise ValueError(
                f"groups already assigned to different splits with no new docs: {conflicts}"
            )
        excluded.update({i: "ponte" for i in to_exclude})

    fixed_groups = {g: next(iter(s)) for g, s in old_split_by_group.items()}
    n_old: dict[str, int] = defaultdict(int)
    for i, v in old_splits.items():
        if v["ruolo"] == "principale" and v["split"] in RATIOS and i in groups:
            n_old[groups[i]] += 1
    for g, split in fixed_groups.items():
        if split == "train":
            continue
        slots = max(0, max_eval_group - n_old[g])
        for i in sorted(new_in_group[g])[slots:]:
            excluded[i] = "oltre_tetto"
    return groups, fixed_groups, excluded


def verify_frozen(old_splits: dict[str, dict], new_splits: dict[str, dict]) -> list[str]:
    """Report any previously assigned document that changed split or role."""
    issues = []
    for i, v in old_splits.items():
        n = new_splits.get(i)
        if n is None:
            issues.append(f"{i}: missing from new split")
        elif (n["split"], n["ruolo"]) != (v["split"], v["ruolo"]):
            issues.append(f"{i}: {v['ruolo']}/{v['split']} -> {n['ruolo']}/{n['split']}")
    return issues


def copies_to_exclude(
    docs: list[dict],
    pairs: list[tuple[int, int, float]],
    old_splits: dict[str, dict] | None = None,
) -> frozenset[str]:
    """doc_ids to drop because they duplicate other docs (high Jaccard).

    Always retains already-assigned docs: if a new copy matches a dev doc, the new one
    is dropped so dev does not lose its question source. Between two new docs, drops the
    second by ``doc_id``. Already-excluded duplicates stay excluded.
    """
    old_splits = old_splits or {}
    out = {i for i, v in old_splits.items() if v["ruolo"] == "duplicato"}
    for i, j, _ in pairs:
        a, b = docs[i]["doc_id"], docs[j]["doc_id"]
        if a in old_splits and b in old_splits:
            continue  # two already-assigned docs are left untouched
        out.add(b if (a in old_splits or b not in old_splits) else a)
    return frozenset(out)
