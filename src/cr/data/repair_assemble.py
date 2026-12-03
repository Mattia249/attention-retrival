"""Phase-1 question repair assembly and evaluation (plan §4, §6).

Pure functions operating on pipeline artifacts (``azioni.jsonl``, ``riscritture.jsonl``,
``verifica.jsonl``, ``giudice.jsonl``, ``lavoro/registro.jsonl`` or their English equivalents).
Missing phase files leave pending items as ``pending`` rather than erroring.
"""

from __future__ import annotations

import copy
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from cr.data.repair import PROMPT_VERSION
from cr.data.repair_phases import advisor_disagreements, agreement_rates

VERSION = PROMPT_VERSION
EDIT_TYPES = ("rewrite", "header")
JUDGE_FIELDS = ("corretta", "autonoma", "scelta", "motivo")

DEFECTS = ("intestazione", "ambito", "non_autonoma", "indice", "frammento")
UNTRACKABLE = frozenset({"duplicato_semantico"})
TYPE_FOR_DEFECT = {
    "intestazione": "header",
    "header": "header",
    "ambito": "rewrite",
    "scope": "rewrite",
    "non_autonoma": "rewrite",
    "not_standalone": "rewrite",
}
DISCARD_ONLY = frozenset({"indice", "frammento", "index", "fragment"})
DEFECT_OUTCOMES = (
    "repaired",
    "partially_repaired",
    "edited_mismatch",
    "discarded",
    "rejected_by_judge",
    "untouched",
    "pending",
)
MANAGED_THRESHOLD = 11 / 14
CONTROLS_THRESHOLD = 0.9

PHASE_FILES = {
    "triage": ("triage.jsonl",),
    "actions": ("actions.jsonl", "azioni.jsonl"),
    "rewrites": ("rewrites.jsonl", "riscritture.jsonl"),
    "verify": ("verify.jsonl", "verifica.jsonl"),
    "judge": ("judge.jsonl", "giudice.jsonl"),
    "registry": ("lavoro/registry.jsonl", "lavoro/registro.jsonl"),
}
CHECK_FILES = ("check_l1.jsonl", "controllo_l1.jsonl")

LIMITATIONS = (
    "Labels come from the advisor model rather than humans and may contain errors; evaluation measures agreement.",
    "Small dev calibration sample (n=50 labeled + 10 negative controls): wide intervals (+/-8-12 pts).",
    "Known defect mix reflects the advisor sample rather than full-dataset prevalence.",
    "Triage (Luna) and Judge (Sol) share a model family: correlated errors are possible.",
    "`duplicato_semantico` is out of pipeline scope and counted separately.",
    "Calibration items are used for prompt tuning; after freezing r1 they are no longer held-out.",
)


# ------------------------------------------------------------------------------------- I/O


def read_jsonl(path: Path, warnings: list[str] | None = None) -> list[dict]:
    rows: list[dict] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            if warnings is not None:
                warnings.append(f"{path.name}: line {n} unreadable, skipped")
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def latest_by_gid(rows: Iterable[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        if r.get("gid") is not None:
            out[r["gid"]] = r
    return out


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


@dataclass
class Outcomes:
    """Loaded pipeline directory artifacts (``None`` = phase not yet executed)."""

    out: Path
    items: dict[str, dict]
    key: dict[str, dict]
    labels: dict[str, dict]
    phase1: dict
    actions: dict[str, dict] | None = None
    rewrites: dict[str, dict] | None = None
    verifications: dict[str, dict] | None = None
    judgments: dict[str, dict] | None = None
    registry: list[dict] | None = None
    triage: set[str] | None = None
    warnings: list[str] = field(default_factory=list)
    tier: str = "r1"
    check: dict[str, dict] | None = None

    def phase_rows(self, name: str) -> int | None:
        data = {
            "triage": self.triage,
            "actions": self.actions,
            "rewrites": self.rewrites,
            "verify": self.verifications,
            "judge": self.judgments,
            "registry": self.registry,
        }[name]
        return None if data is None else len(data)


def tier_dir(out: Path, tier: str = "r1") -> Path:
    if tier == "r1":
        return Path(out)
    if not tier or tier in (".", "..") or any(c in tier for c in "/\\"):
        raise ValueError(f"invalid tier name: {tier!r}")
    return Path(out) / tier


def _first_existing(base: Path, names: tuple[str, ...]) -> Path:
    for n in names:
        p = base / n
        if p.exists():
            return p
    return base / names[0]


def load_outcomes(out: Path, tier: str = "r1") -> Outcomes:
    out = Path(out)
    res_dir = tier_dir(out, tier)
    key_name = "key.json" if (out / "key.json").exists() else "chiave.json"
    p1_name = "phase1.json" if (out / "phase1.json").exists() else "fase1.json"
    lbl_name = "labels.json" if (out / "labels.json").exists() else "etichette.json"
    missing = [n for n in ("items.jsonl", key_name, p1_name) if not (out / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {', '.join(missing)} in {out}: run `scripts/gpt_review.py prepare` first"
        )
    warnings: list[str] = []

    def json_file(name: str, default):
        p = out / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def by_gid(names: tuple[str, ...]) -> dict[str, dict] | None:
        p = _first_existing(res_dir, names)
        return latest_by_gid(read_jsonl(p, warnings)) if p.exists() else None

    reg_p = _first_existing(out, PHASE_FILES["registry"])
    tri_p = _first_existing(res_dir, PHASE_FILES["triage"])
    triage = latest_by_gid(read_jsonl(tri_p, warnings)) if tri_p.exists() else None
    chk_p = _first_existing(res_dir, CHECK_FILES)
    check = latest_by_gid(read_jsonl(chk_p, warnings)) if chk_p.exists() else None
    return Outcomes(
        out=out,
        items=latest_by_gid(read_jsonl(out / "items.jsonl", warnings)),
        key=json_file(key_name, {}),
        labels=json_file(lbl_name, {}),
        phase1=json_file(p1_name, {}),
        actions=by_gid(PHASE_FILES["actions"]),
        rewrites=by_gid(PHASE_FILES["rewrites"]),
        verifications=by_gid(PHASE_FILES["verify"]),
        judgments=by_gid(PHASE_FILES["judge"]),
        registry=read_jsonl(reg_p, warnings) if reg_p.exists() else None,
        triage=set(triage) if triage is not None else None,
        warnings=warnings,
        tier=tier,
        check=check,
    )


SETS = ("phase1a", "phase1", "all", "fase1a", "fase1", "tutti")


def set_gids(name: str, outcomes: Outcomes) -> list[str]:
    f = outcomes.phase1
    if name in ("phase1a", "fase1a"):
        return list(f.get("phase1a") or f.get("fase1a", []))
    if name in ("phase1", "fase1"):
        lbl = f.get("labeled") if "labeled" in f else f.get("etichettati", [])
        ctrl = f.get("controls") if "controls" in f else f.get("controlli", [])
        return list(lbl) + list(ctrl)
    if name in ("all", "tutti"):
        return sorted(outcomes.key)
    raise ValueError(f"unknown set: {name}")


def doc_text_loader(extracted: Path) -> Callable[[str], str]:
    @lru_cache(maxsize=8)
    def read(doc_id: str) -> str:
        return (Path(extracted) / doc_id / "text.txt").read_text(encoding="utf-8")

    return read


# ---------------------------------------------------------------------------------------- Final state


def _st(status: str, reason: str = "", types: Sequence[str] = ()) -> dict:
    return {"status": status, "reason": reason, "types": list(types)}


def _valid_text(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def final_state(
    action: dict | None, rewrite: dict | None, verify: dict | None, judge: dict | None
) -> dict:
    """Compute final item decision: ``{"status": unchanged|edited|discarded|pending, "reason": str, "types": [...]}``."""
    if action is None:
        return _st("pending", "missing_action")
    discard = action.get("discard", action.get("scarta"))
    if discard:
        return _st("discarded", str(discard))
    header = action.get("header") or action.get("intestazione") or None
    rw = action.get("rewrite") or action.get("riscrivere") or None
    proposal = bool(header or rw)
    needs_j = proposal or bool(action.get("judge", action.get("giudice")))

    if not judge:
        if not needs_j:
            return _st("unchanged", "no_edit")
        missing = []
        if rw and not rewrite:
            missing.append("rewrite")
        elif rw and rewrite.get("ok") and not verify:
            missing.append("verify")
        missing.append("judge")
        return _st("pending", "missing: " + ", ".join(missing))

    choice = judge.get("scelta")
    if choice == "scarta":
        return _st("discarded", judge.get("motivo") or "judge_discard")

    if choice == "nuova" and proposal:
        types: list[str] = []
        if rw:
            if not rewrite:
                return _st("pending", "missing: rewrite")
            if rewrite.get("ok") and not verify:
                return _st("pending", "missing: verify")
            new_q = rewrite.get("new", rewrite.get("nuova"))
            ver_q = verify.get("new", verify.get("nuova", new_q))
            if rewrite.get("ok") and verify.get("ok") and ver_q == new_q and _valid_text(new_q):
                types.append("rewrite")
        if header:
            types.append("header")
        if not types:
            return _st("discarded", "rewrite_unverified")
        partial = bool(rw) and "rewrite" not in types
        return _st("edited", "judge_new_rewrite_unverified" if partial else "judge_new", types)

    if choice in ("originale", "nuova"):
        if judge.get("corretta") != "si" or judge.get("autonoma") != "si":
            return _st("discarded", "judge_not_clean")
        if choice == "nuova":
            return _st("unchanged", "no_proposal")
        return _st("unchanged", "edit_rejected" if proposal else "judge_confirmed")

    return _st("pending", "invalid_judge")


def states_by_gid(
    gids: Iterable[str],
    actions: Mapping[str, dict] | None,
    rewrites: Mapping[str, dict] | None,
    verifications: Mapping[str, dict] | None,
    judgments: Mapping[str, dict] | None,
) -> dict[str, dict]:
    az, ri, ve, gi = actions or {}, rewrites or {}, verifications or {}, judgments or {}
    return {g: final_state(az.get(g), ri.get(g), ve.get(g), gi.get(g)) for g in gids}


# -------------------------------------------------------------------------------------- Final record


def clean_judgment(judge: dict | None) -> dict | None:
    if not judge:
        return None
    return {k: judge.get(k) for k in JUDGE_FIELDS}


def final_record(
    original_rec: dict,
    item: dict | None,
    state: dict,
    rewrite: dict | None,
    action: dict | None,
    judge: dict | None,
    text: str | None = None,
) -> dict:
    """Produce final record from ``original_rec``, preserving answer span and text."""
    status = state.get("status", state.get("stato"))
    if status not in ("unchanged", "invariata", "edited", "modificata"):
        raise ValueError(f"final_record on invalid state '{status}'")
    rec = copy.deepcopy(original_rec)
    spans = original_rec["answer_char_spans"]
    if item is not None and list(item["span"]) != list(spans[0]):
        raise ValueError(
            f"{original_rec['qid']}: item span {item['span']} mismatches record {spans[0]}"
        )
    raw_types = list(state.get("types", state.get("tipi", [])))
    types = raw_types if status in ("edited", "modificata") else []
    rep = {
        "version": VERSION,
        "types": types,
        "original_question": None,
        "original_header": None,
        "original_header_span": None,
        "judge": clean_judgment(judge),
    }
    if "rewrite" in types or "riscrittura" in types:
        new_q = (rewrite or {}).get("new") or (rewrite or {}).get("nuova")
        if not _valid_text(new_q):
            raise ValueError(f"{original_rec['qid']}: rewrite without new question")
        rep["original_question"] = original_rec["question"]
        rec["question"] = new_q.strip()
    if "header" in types or "intestazione" in types:
        hdr = (action or {}).get("header") or (action or {}).get("intestazione") or {}
        span = hdr.get("span")
        if text is None:
            raise ValueError(f"{original_rec['qid']}: header edit requires document text")
        if not (isinstance(span, list) and len(span) == 2 and 0 <= span[0] < span[1] <= len(text)):
            raise ValueError(f"{original_rec['qid']}: invalid header span: {span}")
        rep["original_header"] = original_rec.get("header_text")
        rep["original_header_span"] = list(spans[1]) if len(spans) > 1 else None
        rec["answer_char_spans"] = [list(spans[0]), [int(span[0]), int(span[1])]]
        rec["header_text"] = text[span[0] : span[1]]
    rec["repair"] = rep
    return rec


def _view(rec: Mapping) -> dict:
    return {
        "question": rec["question"],
        "header_text": rec.get("header_text"),
        "answer_char_spans": copy.deepcopy(rec["answer_char_spans"]),
    }


def edit_row(gid: str, original: dict, final: dict, state: dict, judge: dict | None) -> dict:
    return {
        "gid": gid,
        "qid": original["qid"],
        "doc_id": original["doc_id"],
        "types": list(state.get("types", state.get("tipi", []))),
        "reason": state.get("reason", state.get("motivo")),
        "before": _view(original),
        "after": _view(final),
        "judge": clean_judgment(judge),
    }


class Assembled(NamedTuple):
    final: list[dict]
    discarded: list[dict]
    edits: list[dict]
    pending: list[str]


def is_control(key: Mapping[str, dict], gid: str) -> bool:
    entry = key.get(gid) or {}
    return bool(entry.get("control", entry.get("controllo")))


def assemble(
    gids: Iterable[str],
    originals: Mapping[str, dict],
    items: Mapping[str, dict],
    key: Mapping[str, dict],
    actions: Mapping[str, dict] | None,
    rewrites: Mapping[str, dict] | None,
    verifications: Mapping[str, dict] | None,
    judgments: Mapping[str, dict] | None,
    text_fn: Callable[[str], str],
) -> Assembled:
    """Assemble repaired dev dataset, excluding synthetic negative controls."""
    az, ri, ve, gi = actions or {}, rewrites or {}, verifications or {}, judgments or {}
    final: list[dict] = []
    discarded: list[dict] = []
    edits: list[dict] = []
    pending: list[str] = []
    for g in gids:
        if is_control(key, g):
            continue
        qid = key[g]["qid"]
        if qid not in originals:
            raise KeyError(f"{g}: original record {qid} not found")
        orig = originals[qid]
        st = final_state(az.get(g), ri.get(g), ve.get(g), gi.get(g))
        if st["status"] == "pending":
            pending.append(g)
        elif st["status"] == "discarded":
            discarded.append({**orig, "discard_reason": st["reason"]})
        else:
            needs_hdr = "header" in st["types"] or "intestazione" in st["types"]
            text = text_fn(orig["doc_id"]) if needs_hdr else None
            fin = final_record(orig, items.get(g), st, ri.get(g), az.get(g), gi.get(g), text)
            final.append(fin)
            if st["status"] == "edited":
                edits.append(edit_row(g, orig, fin, st, gi.get(g)))
    return Assembled(final, discarded, edits, pending)


# ------------------------------------------------------------------------------------------ Eval


def relevant_defects(defects: Iterable[str]) -> list[str]:
    return [d for d in defects if d not in UNTRACKABLE]


def defect_outcome(defects: Sequence[str], st: dict) -> str:
    s = st.get("status", st.get("stato"))
    if s in ("pending", "discarded"):
        return s
    if s == "unchanged":
        return (
            "rejected_by_judge"
            if st.get("reason", st.get("motivo")) == "edit_rejected"
            else "untouched"
        )
    required = {TYPE_FOR_DEFECT[d] for d in defects if d in TYPE_FOR_DEFECT}
    types = set(st.get("types", st.get("tipi", [])))
    discard_only = any(d not in TYPE_FOR_DEFECT for d in defects)
    if required and required <= types and not discard_only:
        return "repaired"
    if required & types:
        return "partially_repaired"
    return "edited_mismatch"


def goal_verdict(met: bool, still_possible: bool, n_pending: int) -> str:
    if met:
        return "met"
    if n_pending and still_possible:
        return f"inconclusive ({n_pending} pending)"
    return "not met"


CALL_ID_RE = re.compile(r"^(?P<gid>[A-Za-z]+\d+)(?P<suf>[rvgc]?)_(?P<t>.+)$")
PHASE_BY_SUFFIX = {
    "": "triage",
    "r": "rewrite",
    "v": "verify",
    "g": "judge",
    "c": "advisor",
}


def classify_call(call_id: str) -> tuple[str | None, str, str]:
    m = CALL_ID_RE.match(call_id or "")
    if not m:
        return None, "other", call_id or ""
    return m["gid"], PHASE_BY_SUFFIX[m["suf"]], m["t"]


def _sum_costs(rows: Sequence[dict]) -> dict:
    durs = [r["dur"] for r in rows if isinstance(r.get("dur"), int | float)]
    return {
        "calls": len(rows),
        "failed": sum(1 for r in rows if r.get("status", r.get("stato")) != "ok"),
        "invalid": sum(
            1
            for r in rows
            if r.get("status", r.get("stato")) != "ok" or not r.get("valid", r.get("valida", True))
        ),
        "tokens": sum(r.get("tokens", r.get("token")) or 0 for r in rows),
        "in": sum(r.get("in") or 0 for r in rows),
        "out": sum(r.get("out") or 0 for r in rows),
        "reasoning": sum(r.get("reasoning", r.get("ragionamento")) or 0 for r in rows),
        "cache": sum(r.get("cache") or 0 for r in rows),
        "median_duration": round(statistics.median(durs), 2) if durs else None,
    }


def model_family(model: str | None) -> str:
    m = re.search(r"\b(luna|terra|sol)\b", (model or "").lower())
    return m.group(1).capitalize() if m else (model or "?")


def row_tier(row: Mapping) -> str:
    return row.get("tier") or row.get("livelli") or "r1"


def costs_from_registry(
    rows: Sequence[dict] | None,
    gids: Collection[str] | None = None,
    tier: str | None = None,
) -> dict | None:
    if rows is None:
        return None
    in_set, outside = [], 0
    for r in rows:
        gid, _, _ = classify_call(r.get("id", ""))
        if gids is not None and gid not in gids:
            outside += 1
        else:
            in_set.append(r)
    inside = [r for r in in_set if tier is None or row_tier(r) == tier]
    by_model: dict[str, list[dict]] = defaultdict(list)
    by_family: dict[str, list[dict]] = defaultdict(list)
    by_phase: dict[str, list[dict]] = defaultdict(list)
    by_task: dict[str, list[dict]] = defaultdict(list)
    by_tier: dict[str, list[dict]] = defaultdict(list)
    for r in inside:
        _, phase, t = classify_call(r.get("id", ""))
        mod = r.get("model", r.get("modello")) or "?"
        by_model[mod].append(r)
        by_family[model_family(mod)].append(r)
        by_phase[phase].append(r)
        by_task[f"{phase}/{t}"].append(r)
    for r in in_set:
        by_tier[row_tier(r)].append(r)
    return {
        "tier": tier,
        "registry_rows": len(rows),
        "outside_set_rows": outside,
        "other_tier_rows": len(in_set) - len(inside),
        "total": _sum_costs(inside),
        "by_model": {k: _sum_costs(v) for k, v in sorted(by_model.items())},
        "by_family": {k: _sum_costs(v) for k, v in sorted(by_family.items())},
        "by_phase": {k: _sum_costs(v) for k, v in sorted(by_phase.items())},
        "by_task": {k: _sum_costs(v) for k, v in sorted(by_task.items())},
        "by_tier": {k: _sum_costs(v) for k, v in sorted(by_tier.items())},
    }


def signal_matrix(
    groups: Mapping[str, Sequence[str]], actions: Mapping[str, dict] | None
) -> dict | None:
    if actions is None:
        return None
    rows: dict[str, dict] = {}
    seen: set[str] = set()
    no_action = 0
    for g, grp in groups.items():
        az = actions.get(g)
        if az is None:
            no_action += 1
            continue
        sigs = {str(s) for s in (az.get("signals", az.get("segnali")) or [])}
        seen |= sigs
        for name in grp:
            r = rows.setdefault(name, {"n": 0, "no_signal": 0, "by_signal": Counter()})
            r["n"] += 1
            r["no_signal"] += 0 if sigs else 1
            r["by_signal"].update(sigs)
    return {
        "signals": sorted(seen),
        "no_action": no_action,
        "rows": {
            k: {**v, "by_signal": dict(sorted(v["by_signal"].items()))}
            for k, v in sorted(rows.items())
        },
    }


def _count_states(states: Iterable[dict]) -> dict[str, int]:
    c = Counter(s["status"] for s in states)
    return {k: c.get(k, 0) for k in ("unchanged", "edited", "discarded", "pending")}


def _diff_entry(
    g: str,
    st: dict,
    outcomes: Outcomes,
    originals: Mapping[str, dict],
    text_fn: Callable[[str], str],
) -> dict:
    qid = outcomes.key[g]["qid"]
    orig = originals.get(qid)
    it = outcomes.items.get(g, {})
    entry: dict = {
        "gid": g,
        "id": outcomes.key[g].get("label", outcomes.key[g].get("etichetta")),
        "type": it.get("type", it.get("tipo")),
        "status": st["status"],
        "reason": st["reason"],
        "types": list(st["types"]),
        "judge": clean_judgment((outcomes.judgments or {}).get(g)),
    }
    if orig is None:
        entry["error"] = f"original record {qid} not found"
        return entry
    entry["answer"] = orig.get("answer_text")
    entry["question_before"] = orig["question"]
    entry["header_before"] = orig.get("header_text")
    if st["status"] == "edited":
        try:
            needs_hdr = "header" in st["types"] or "intestazione" in st["types"]
            text = text_fn(orig["doc_id"]) if needs_hdr else None
            fin = final_record(
                orig,
                outcomes.items.get(g),
                st,
                (outcomes.rewrites or {}).get(g),
                (outcomes.actions or {}).get(g),
                (outcomes.judgments or {}).get(g),
                text,
            )
        except (ValueError, OSError) as e:
            entry["error"] = f"assembly failed: {e}"
            return entry
        entry["question_after"] = fin["question"]
        entry["header_after"] = fin.get("header_text")
    return entry


def _control_entry(g: str, st: dict, outcomes: Outcomes, text_fn: Callable[[str], str]) -> dict:
    it = outcomes.items.get(g, {})
    q_orig = it.get("question", it.get("domanda"))
    h_orig = it.get("current_header", it.get("header_attuale"))
    entry: dict = {
        "gid": g,
        "id": None,
        "type": it.get("type", it.get("tipo")),
        "status": st["status"],
        "reason": st["reason"],
        "types": list(st["types"]),
        "question": q_orig,
        "question_before": q_orig,
        "header_before": h_orig,
        "answer": it.get("answer", it.get("risposta")),
        "judge": clean_judgment((outcomes.judgments or {}).get(g)),
    }
    if st["status"] != "edited":
        return entry
    if "rewrite" in st["types"] or "riscrittura" in st["types"]:
        rw = (outcomes.rewrites or {}).get(g) or {}
        entry["question_after"] = rw.get("new", rw.get("nuova"))
    else:
        entry["question_after"] = q_orig
    entry["header_after"] = entry["header_before"]
    if "header" in st["types"] or "intestazione" in st["types"]:
        az = (outcomes.actions or {}).get(g) or {}
        hdr = az.get("header") or az.get("intestazione") or {}
        span = hdr.get("span")
        try:
            text = text_fn(it["doc_id"])
            if not (
                isinstance(span, list) and len(span) == 2 and 0 <= span[0] < span[1] <= len(text)
            ):
                raise ValueError(f"invalid header span: {span}")
            entry["header_after"] = text[span[0] : span[1]]
        except (ValueError, OSError, KeyError) as e:
            entry["error"] = f"header unrecoverable: {e}"
    return entry


def advisor_summary(outcomes: Outcomes, gids: Sequence[str]) -> dict | None:
    if outcomes.check is None:
        return None
    rep = agreement_rates(outcomes.check.values(), gids)
    entries = []
    for g in gids:
        row = outcomes.check.get(g)
        disagreements = advisor_disagreements(row)
        if disagreements:
            entries.append(
                {
                    "gid": g,
                    "id": (outcomes.key.get(g) or {}).get("label")
                    or (outcomes.key.get(g) or {}).get("etichetta"),
                    "disagreements": {
                        t: f"{row[t]['base']} -> {row[t]['advisor']}" for t in disagreements
                    },
                }
            )
    return {**rep, "disagreement_list": entries}


def evaluate(
    outcomes: Outcomes,
    gids: Sequence[str],
    originals: Mapping[str, dict],
    text_fn: Callable[[str], str],
    set_name: str = "phase1",
    when: str | None = None,
) -> dict:
    key, labels = outcomes.key, outcomes.labels
    gids = list(gids)
    states = states_by_gid(
        gids, outcomes.actions, outcomes.rewrites, outcomes.verifications, outcomes.judgments
    )
    controls = [g for g in gids if is_control(key, g)]
    labeled = [
        g
        for g in gids
        if (key[g].get("label") or key[g].get("etichetta")) and g not in controls
    ]
    warnings: list[str] = list(outcomes.warnings)

    def info(g: str) -> dict:
        return labels.get(g) or {
            "id": key[g].get("label", key[g].get("etichetta")),
            "defects": [],
            "verdict": {},
        }

    def _defects_of(g: str) -> list[str]:
        inf = info(g)
        return relevant_defects(inf.get("defects", inf.get("difetti", [])))

    known = [g for g in labeled if _defects_of(g)]
    clean = [g for g in labeled if g not in known]
    if len(known) + len(clean) != len(labeled):
        warnings.append("inconsistency: known + clean != labeled")

    details, counts = [], Counter()
    for g in known:
        d = _defects_of(g)
        outcome = defect_outcome(d, states[g])
        counts[outcome] += 1
        it = outcomes.items.get(g, {})
        details.append(
            {
                "gid": g,
                "id": info(g)["id"],
                "type": it.get("type", it.get("tipo")),
                "defects": d,
                "outcome": outcome,
                "status": states[g]["status"],
                "reason": states[g]["reason"],
                "types": states[g]["types"],
                "signals": None
                if outcomes.actions is None
                else (outcomes.actions.get(g) or {}).get("signals")
                or (outcomes.actions.get(g) or {}).get("segnali"),
            }
        )
    n_known = len(known)
    managed = counts["repaired"] + counts["discarded"]
    pending_known = counts["pending"]
    required = math.ceil(n_known * MANAGED_THRESHOLD - 1e-9)
    known_defects = {
        "n": n_known,
        "outcomes": {k: counts.get(k, 0) for k in DEFECT_OUTCOMES},
        "managed": managed,
        "required": required,
        "verdict": "n/a (no known defects in set)"
        if not n_known
        else goal_verdict(managed >= required, managed + pending_known >= required, pending_known),
        "details": details,
    }

    touched, pending_clean = [], 0
    for g in clean:
        st = states[g]
        pending_clean += st["status"] == "pending"
        if st["status"] in ("edited", "discarded"):
            touched.append(g)
    untrackable = [
        g
        for g in clean
        if set(info(g).get("defects", info(g).get("difetti", []))) & UNTRACKABLE
    ]
    real_touched = [g for g in touched if g not in untrackable]
    real_pending = sum(
        1 for g in clean if g not in untrackable and states[g]["status"] == "pending"
    )
    clean_rep = {
        "n": len(clean),
        "n_untrackable": len(untrackable),
        "untrackable": [info(g)["id"] for g in untrackable],
        "states": _count_states(states[g] for g in clean),
        "touched": len(touched),
        "touched_excl_untrackable": len(real_touched),
        "touched_list": [
            {**_diff_entry(g, states[g], outcomes, originals, text_fn), "untrackable": g in untrackable}
            for g in touched
        ],
        "verdict": goal_verdict(not real_touched and not real_pending, not real_touched, real_pending),
    }
    if not clean:
        clean_rep["verdict"] = "n/a (no clean items in set)"

    st_controls = _count_states(states[g] for g in controls)
    n_c = len(controls)
    req_c = math.ceil(n_c * CONTROLS_THRESHOLD - 1e-9)
    ok_c = n_c > 0 and st_controls["discarded"] >= req_c and not st_controls["edited"]
    poss_c = (
        n_c > 0
        and not st_controls["edited"]
        and st_controls["discarded"] + st_controls["pending"] >= req_c
    )
    verdict_c = (
        "inconclusive (no controls in set)"
        if n_c == 0
        else goal_verdict(ok_c and not st_controls["pending"], poss_c, st_controls["pending"])
    )
    controls_rep = {
        "n": n_c,
        "discarded": st_controls["discarded"],
        "edited": st_controls["edited"],
        "unchanged": st_controls["unchanged"],
        "pending": st_controls["pending"],
        "required_discarded": req_c,
        "verdict": verdict_c,
        "entries": [_control_entry(g, states[g], outcomes, text_fn) for g in controls],
    }

    st_lab = _count_states(states[g] for g in labeled)
    n_lab = len(labeled)
    decided = n_lab - st_lab["pending"]
    retention = {
        **st_lab,
        "total": n_lab,
        "value": round((st_lab["unchanged"] + st_lab["edited"]) / n_lab, 4) if n_lab else None,
        "value_decided": round((st_lab["unchanged"] + st_lab["edited"]) / decided, 4)
        if decided
        else None,
    }

    groups: dict[str, list[str]] = {}
    for g in known:
        groups[g] = _defects_of(g)
    for g in clean:
        groups[g] = ["duplicato_semantico (untrackable)" if g in untrackable else "clean"]
    for g in controls:
        groups[g] = ["negative_control"]
    signals = signal_matrix(groups, outcomes.actions)

    diff = [
        _diff_entry(g, states[g], outcomes, originals, text_fn)
        for g in labeled
        if states[g]["status"] in ("edited", "discarded")
    ]
    for g in labeled:
        gi = (outcomes.judgments or {}).get(g)
        if (
            states[g]["status"] == "edited"
            and gi
            and (gi.get("corretta") != "si" or gi.get("autonoma") != "si")
        ):
            warnings.append(
                f"{g}: edited with non-clean judgment (corretta={gi.get('corretta')}, autonoma={gi.get('autonoma')})"
            )
    for v in diff:
        if v.get("error"):
            warnings.append(f"{v['gid']}: {v['error']}")

    phases = {}
    for name, files in PHASE_FILES.items():
        n = outcomes.phase_rows(name)
        phases[name] = {
            "file": files[0],
            "present": n is not None,
            "rows": n,
            "unit": "items" if name == "triage" else "rows",
        }
    phases["actions"]["items_with_action"] = sum(1 for g in gids if g in (outcomes.actions or {}))

    return {
        "set": set_name,
        "version": VERSION,
        "tier": outcomes.tier,
        "generated": when,
        "n_items": len(gids),
        "n_labeled": n_lab,
        "n_controls": n_c,
        "phases": phases,
        "states": {"labeled": st_lab, "controls": st_controls},
        "known_defects": known_defects,
        "clean": clean_rep,
        "controls": controls_rep,
        "retention": retention,
        "costs": costs_from_registry(outcomes.registry, set(gids), outcomes.tier),
        "advisor": advisor_summary(outcomes, gids),
        "signals": signals,
        "diff": diff,
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
    }


# ---------------------------------------------------------------------------------------- Markdown report


def _cell(v, n: int = 140) -> str:
    s = "" if v is None else str(v)
    s = s.replace("\r", "").replace("\n", " ⏎ ").replace("|", "\\|")
    return s if len(s) <= n else s[: n - 1] + "…"


def _table(header: Sequence[str], rows: Iterable[Sequence], n: int = 140) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_cell(c, n) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _judgment_text(g: dict | None) -> str:
    if not g:
        return "(no judgment)"
    return f"scelta={g.get('scelta')} corretta={g.get('corretta')} autonoma={g.get('autonoma')} — {_cell(g.get('motivo'), 300)}"


def _diff_block(v: dict, defects: str | None = None, with_answer: bool = False) -> str:
    lines = [
        f"**{v['gid']}**"
        + (f" ({v['id']})" if v.get("id") else "")
        + f" — {v['status']}"
        + (f" [{', '.join(v['types'])}]" if v.get("types") else "")
        + f" · reason: {_cell(v['reason'], 200)}"
        + (f" · known defects: {defects}" if defects else "")
        + (f" · type: {v['type']}" if v.get("type") else "")
    ]
    if v.get("error"):
        lines.append(f"- ERROR: {v['error']}")
        return "\n".join(lines)
    after_q, after_h = v.get("question_after"), v.get("header_after")
    lines.append(f"- Question before: {_cell(v.get('question_before'), 400)}")
    if v["status"] == "edited":
        lines.append(
            "- Question after: "
            + ("(unchanged)" if after_q == v.get("question_before") else _cell(after_q, 400))
        )
    lines.append(f"- Header before: {_cell(v.get('header_before'), 300) or '(none)'}")
    if v["status"] == "edited":
        lines.append(
            "- Header after: "
            + ("(unchanged)" if after_h == v.get("header_before") else _cell(after_h, 300))
        )
    if with_answer or v["status"] == "discarded":
        lines.append(f"- Answer: {_cell(v.get('answer'), 300)}")
    lines.append(f"- Judge: {_judgment_text(v.get('judge'))}")
    return "\n".join(lines)


def _cost_row(name: str, c: dict) -> list:
    return [
        name, c["calls"], c["invalid"], c["tokens"], c["in"], c["out"], c["reasoning"],
        "" if c["median_duration"] is None else f"{c['median_duration']:.1f} s",
    ]  # fmt: skip


def report_md(rep: dict) -> str:
    """Render readable markdown evaluation report."""
    L: list[str] = []
    L.append(f"# Repair evaluation `{rep['version']}` — set `{rep['set']}`")
    L.append("")
    L.append(
        f"{rep['n_items']} items ({rep['n_labeled']} labeled, {rep['n_controls']} negative controls)."
        + (f" Generated: {rep['generated']}." if rep.get("generated") else "")
        + (f" Model tier: `{rep['tier']}`." if rep.get("tier") not in (None, "r1") else "")
    )

    L += ["", "## Phase Status", ""]
    rows = []
    for name, f in rep["phases"].items():
        status = (
            "pending (missing file)"
            if not f["present"]
            else f"complete, {f['rows']} {f.get('unit', 'rows')}"
        )
        extra = f" ({f['items_with_action']} items in set)" if f.get("items_with_action") else ""
        rows.append([name, f["file"], status + extra])
    L.append(_table(["phase", "file", "status"], rows))
    if not rep["phases"]["actions"]["present"]:
        L += ["", "**No decisions available (actions file missing): all items pending.**"]

    d, p, c, r = rep["known_defects"], rep["clean"], rep["controls"], rep["retention"]
    L += ["", "## Targets", ""]
    L.append(
        _table(
            ["target", "measure", "verdict"],
            [
                [f"known defects repaired/discarded (>= {d['required']} of {d['n']})", f"{d['managed']}/{d['n']}", d["verdict"]],
                ["clean items preserved (0 touched)", f"{p['touched_excl_untrackable']} touched of {p['n'] - p['n_untrackable']}", p["verdict"]],
                [f"negative controls (>= {c['required_discarded']}/{c['n']} discarded, 0 edited)", f"{c['discarded']} discarded, {c['edited']} edited, {c['unchanged']} unchanged", c["verdict"]],
                ["retention (unchanged + edited over labeled)", "n/a" if r["value"] is None else f"{r['unchanged'] + r['edited']}/{r['total']} = {r['value']:.0%}", "info only"],
            ],
        )
    )

    L += ["", "## Final States", ""]
    rows = [
        [name, s["unchanged"], s["edited"], s["discarded"], s["pending"]]
        for name, s in (("labeled", rep["states"]["labeled"]), ("controls", rep["states"]["controls"]))
    ]
    L.append(_table(["group", "unchanged", "edited", "discarded", "pending"], rows))

    L += ["", "## Known Defects", ""]
    L.append(f"Items with >=1 known defect: {d['n']}. Managed (repaired + discarded): {d['managed']}/{d['n']}.")
    L.append("")
    L.append(_table(["outcome", "items"], [[k, v] for k, v in d["outcomes"].items()]))
    L.append("")
    L.append(
        _table(
            ["item", "label", "type", "defects", "outcome", "status", "types", "reason", "signals"],
            [
                [
                    x["gid"], x["id"], x["type"], ", ".join(x["defects"]), x["outcome"],
                    x["status"], ", ".join(x["types"]), x["reason"],
                    "pending" if x["signals"] is None else ", ".join(x["signals"]),
                ]
                for x in d["details"]
            ],
            n=60,
        )
    )

    L += ["", "## Clean Items", ""]
    L.append(
        f"{p['n']} items ({p['n_untrackable']} untrackable). Touched: {p['touched']} "
        f"({p['touched_excl_untrackable']} excl. untrackable). Pending: {p['states']['pending']}."
    )
    for v in p["touched_list"]:
        L += ["", _diff_block(v)]
    if not p["touched_list"]:
        L += ["", "No clean items touched."]

    L += ["", "## Negative Controls", ""]
    if c["n"]:
        L.append(
            f"{c['n']} controls: {c['discarded']} discarded, {c['edited']} edited, {c['unchanged']} unchanged, {c['pending']} pending."
        )
        L.append("")
        L.append(
            _table(["item", "status", "reason", "question"], [[x["gid"], x["status"], x["reason"], x["question"]] for x in c["entries"]], n=110)
        )
    else:
        L.append("No controls in set.")

    L += ["", "## Edited / Discarded Items", ""]
    known_by_gid = {x["gid"]: ", ".join(x["defects"]) for x in d["details"]}
    if rep["diff"]:
        for v in rep["diff"]:
            L += [_diff_block(v, known_by_gid.get(v["gid"])), ""]
    else:
        L += ["None.", ""]

    L += ["## Costs", ""]
    costs = rep["costs"]
    if costs is None:
        L.append("Pending: registry missing.")
    else:
        t = costs["total"]
        L.append(
            f"{t['calls']} calls ({costs['outside_set_rows']} outside set, {costs['registry_rows']} total); "
            f"{t['invalid']} invalid ({t['failed']} failed); {t['tokens']} tokens; median {t['median_duration']} s."
        )
        for title, key in (("By model", "by_model"), ("By phase", "by_phase"), ("By task", "by_task")):
            L += ["", f"**{title}**", ""]
            L.append(_table(["entry", "calls", "invalid", "tokens", "in", "out", "reasoning", "median"], [_cost_row(k, v) for k, v in costs[key].items()]))

    L += ["", "## Triage Signals", ""]
    m = rep["signals"]
    if m is None:
        L.append("Pending: actions missing.")
    elif not m["rows"]:
        L.append("No actions for items in set.")
    else:
        L.append(
            _table(
                ["group", "n", "no signal", *m["signals"]],
                [[k, v["n"], v["no_signal"], *[v["by_signal"].get(s, 0) for s in m["signals"]]] for k, v in m["rows"].items()],
                n=40,
            )
        )

    adv = rep.get("advisor")
    if adv is not None:
        L += ["", "## Advisor", ""]
        L.append(f"{adv['n_items']} checked ({adv['touched']} touched, {adv['sample']} sampled); {adv['with_disagreement']} disagreements.")
        L.append("")
        L.append(
            _table(
                ["task", "compared", "agree", "disagree", "incomparable", "rate"],
                [[t, v["n"], v["agrees"], v["disagrees"], v["incomparable"], "n/a" if v["rate"] is None else f"{v['rate']:.0%}"] for t, v in adv["by_task"].items()],
            )
        )

    if rep["warnings"]:
        L += ["", "## Warnings", ""] + [f"- {a}" for a in rep["warnings"]]
    L += ["", "## Limitations", ""] + [f"- {x}" for x in rep["limitations"]]
    return "\n".join(L) + "\n"


def terminal_summary(rep: dict) -> str:
    lines = [f"evaluation {rep['version']} on '{rep['set']}': {rep['n_items']} items"]
    for name, f in rep["phases"].items():
        lines.append(
            f"  {name}: " + ("pending" if not f["present"] else f"done ({f['rows']} {f.get('unit', 'rows')})")
        )
    e, k = rep["states"]["labeled"], rep["states"]["controls"]
    lines.append(f"labeled: {e['unchanged']} unchanged, {e['edited']} edited, {e['discarded']} discarded, {e['pending']} pending")
    lines.append(f"controls: {k['unchanged']} unchanged, {k['edited']} edited, {k['discarded']} discarded, {k['pending']} pending")
    d, p, c = rep["known_defects"], rep["clean"], rep["controls"]
    lines.append(f"known defects managed: {d['managed']}/{d['n']} -> {d['verdict']}")
    lines.append(f"clean touched: {p['touched_excl_untrackable']}/{p['n'] - p['n_untrackable']} -> {p['verdict']}")
    lines.append(f"controls discarded: {c['discarded']}/{c['n']} -> {c['verdict']}")
    return "\n".join(lines)
