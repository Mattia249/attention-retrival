"""Nameless version of dev sets: strips the issuer name from each question.

Dev questions almost always name the document's issuer ("...in Cementir Holding's 2023 Report?"),
whereas real queries typically do not. This script produces a copy of the dev sets where that
name is removed, or replaced with "la società" / "the company" when it serves as a sentence-initial
subject or complement of a head noun like "document" followed by punctuation, to measure the
system in the realistic regime.

Each output row preserves all original fields, plus:
  qid                  prefix + original qid (NEW: question cache is keyed by qid)
  question             question with issuer name stripped
  original_question    original question
  original_qid         original qid
  nameless_edits       removed/replaced fragments (empty list if issuer name was absent)
  nameless_suspect     True if edited question is too short (< 25), lacks trailing '?',
                       or has a dangling grammatical token (preposition/article before punctuation)
  nameless_ambiguous   True if the gold answer text appears in another dev document or in another
                       extracted document of the same type and language

Removal rules: variants of the issuer name from ``documents.csv`` (full string, name without
corporate forms, non-common words >= 4 letters, uppercase acronyms of 2-3 letters). Attribution
phrases ("di/del/della/dell'/dei/da/dal X", "of/by/for/at/from X", "in X's") and possessives
("X's") are removed whole. Remaining occurrences are removed unless the sentence needs a subject
(sentence start; head "documento/società/azienda/..." followed by punctuation), where the name is
replaced with "la società" / "the company".

Checks (``checks.json``, printed):
  (1) LEAKAGE: top-1/top-3 accuracy of the BM25 document prior with and without name, on the index
      of all extracted documents and restricted to the 51 dev docs; remaining strong identifiers
      in nameless questions (title words, document type) and most frequent capitalized phrases;
      issuer name still present.
  (2) AMBIGUITY: ``ambiguous.json`` listing qids whose gold text appears in another document,
      broken down into "same group" (sibling docs of the same issuer, already ambiguous with the
      name) and "other group" (ambiguity introduced by name removal); self-document gold check.
  (3) Edit counts: modified, unchanged, suspect, ambiguous, clean.

Outputs in ``--out-dir``: ``<base>-nameless.jsonl``, ``<base>-nameless-clean.jsonl`` (excludes
ambiguous and suspect), ``ambiguous.json``, ``checks.json``. ``<base>`` is ``dev-p2r1`` and
``dev-lunadev`` for the two known dev sets, otherwise the input filename stem.

Usage (CPU only, no model, no GPU, no commit):
  .venv/Scripts/python.exe -X utf8 scripts/dev_nameless.py \\
      --questions data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl \\
      --questions data/synth/dev-p3-luna-luna-dev8/dev-p3-luna-luna-dev8.jsonl \\
      [--out-dir data/synth/dev-nameless] [--qid-prefix nl-]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_system import DocBM25  # noqa: E402  (numpy only: no model, no GPU)

DOCUMENTS_CSV = ROOT / "data" / "splits" / "documents.csv"
EXTRACTED = ROOT / "data" / "extracted"
OUT_DEFAULT = ROOT / "data" / "synth" / "dev-nameless"
SEED = 20261126
SHORT_THRESHOLD = 25
SHORT_ANSWER_THRESHOLD = 40
NAME_ALIASES = {"dev-p2r1.v1": "dev-p2r1", "dev-p3-luna-luna-dev8": "dev-lunadev"}

PAGE_RE = re.compile(r"\[\[(?:page|pagina) \d+\]\]")
CORPORATE_FORMS = {
    "spa", "s.p.a", "inc", "group", "holding", "plc", "ltd", "corp", "corporation",
    "srl", "s.r.l", "sa", "ag", "nv", "n.v", "co", "llc", "gmbh",
}
COMMON_WORDS = set(
    """
    dati della delle degli dello dell nella nelle negli nei sono essere come quale quali quanto
    quanti quante quando dove anche questo questa questi queste tutto tutti tutte dopo prima nuovo
    nuova anno anni bilancio relazione rapporto annuale gruppo società azienda documento centro nord
    sud italia italiana italiano divisione settore mercato sistema servizi prodotti manuale scheda
    tecnica guida uso governo governance sostenibilità presentazione ricerca contratto politica
    risultati valore totale the and for from with that this which what when where how many much
    about into over under between during their these those there have has been were will would
    could should other annual report reports group holding company companies bank financial global
    international italian italy sustainability investor investors presentation research sector market
    markets trends section table page data results product products system services service manual
    user guide technical sheet datasheet governance policy board directors electronics
    semiconductors pharmaceuticals professional consolidated integrated statement statements shares
    value year years percentage total net sales revenue revenues
    """.split()
)
PREPOSITIONS = r"(?:di|del|della|dei|delle|degli|dello|dal|dalla|da|a|con|per|presso|of|by|from|for|at)"
SUBJECT_HEADS = {
    "documento", "document", "società", "azienda", "impresa", "gruppo", "emittente", "company",
    "issuer", "group",
}
FUNCTION_WORDS = set(
    """
    quale quali qual quanto quanti quante quando come cosa dove perché perche chi che in nel nella
    nei nelle negli secondo per di da il lo la gli le i un una uno sono dell della dei dal sul sulla
    tra fra con al alla a e o ed se questo questa questi queste what which when where how who why
    according the an is are does do did was were for from of to at by on and or if this that its it
    their her his please entro
    """.split()
)
DOC_TYPES = {
    "rapporto", "report", "annual", "relazione", "bilancio", "manuale", "manual", "scheda",
    "sostenibilità", "sostenibilita", "sustainability", "governance", "investor", "presentation",
    "contratto", "consolidato", "consolidated", "integrato", "integrated", "datasheet", "brochure",
}
# Dangling grammatical residue: isolated function word (preceded by space) at sentence end or
# before punctuation; "S.p.A.", "RC800-A?" and "stand-by?" are not function words.
DANGLING_HEADS = re.compile(
    r"(?i)(?:^|(?<=\s))(?:di|del|della|dei|nel|nella|nei|per|da|dal|dalla|con|presso|a|of|for|by|at"
    r"|from|the|in|an|il|lo|la|gli|le|un|una|sul|sulla|secondo)\s*(?:[,;:?!)]|\.|[-–—](?=\s|$)|$)"
)


# ----------------------------------------------------------------------------- text helpers


def _norm(s: str) -> str:
    """Comparison normalization: lowercase, unified apostrophes, collapsed spaces."""
    return re.sub(r"\s+", " ", s.replace("’", "'").lower()).strip()


def _read_documents() -> dict[str, dict]:
    with DOCUMENTS_CSV.open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def _doc_text(doc_id: str) -> str | None:
    p = EXTRACTED / doc_id / "text.txt"
    return p.read_text("utf-8", errors="ignore") if p.is_file() else None


def _doc_title(doc_id: str) -> str:
    """First 3 non-empty lines of text, skipping ``[[page N]]`` / ``[[pagina N]]`` markers."""
    p = EXTRACTED / doc_id / "text.txt"
    if not p.is_file():
        return ""
    lines: list[str] = []
    with p.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or PAGE_RE.fullmatch(s):
                continue
            lines.append(s)
            if len(lines) == 3:
                break
    return " ".join(lines)


def _clean_text(text: str, original: str) -> str:
    """Collapse duplicate spaces/punctuation, capitalize start if original started uppercase."""
    s = re.sub(r"(['‘’\"«“])\s*(['’‘\"»”])", "", text)  # quotes left empty after stripping name
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"\s+([,;:?!.])", r"\1", s)
    s = re.sub(r"([,;])(\s*[,;])+", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = s.strip(" ,;:").strip()
    if s[:1].islower() and original[:1].isupper():
        s = s[:1].upper() + s[1:]
    return s


# ----------------------------------------------------------------------------- name variants


def name_variants(issuer: str) -> list[tuple[str, str]]:
    """``(text, kind)`` variants of issuer name, longest first. Kinds: full, no_forms, word, acronym."""
    em = " ".join((issuer or "").split())
    if not em:
        return []
    core_tok = [t for t in em.split(" ") if t.lower().rstrip(".,") not in CORPORATE_FORMS]
    core = " ".join(core_tok) or em
    out: dict[str, str] = {}
    out.setdefault(em, "full")
    if core != em:
        out.setdefault(core, "no_forms")
    for w in re.findall(r"\w+", core):
        if len(w) >= 4 and w.lower() not in COMMON_WORDS:
            out.setdefault(w, "word")
        elif 2 <= len(w) <= 3 and w.isupper() and w.lower() not in COMMON_WORDS:
            out.setdefault(w, "acronym")
    # Initialism for names with >= 3 capitalized words ("Monte dei Paschi di Siena" -> MPS)
    caps = [t for t in core_tok if t[:1].isupper()]
    if len(caps) >= 3:
        out.setdefault("".join(t[0] for t in caps).upper(), "initials")
    return sorted(out.items(), key=lambda kv: -len(kv[0]))


def _pattern_piece(v: str) -> str:
    """Regex fragment for a variant: flexible spaces, ``Endress+Hauser`` with optional spaces around ``+``."""
    parts = []
    for p in re.split(r"(\s+|\+)", v):
        if not p:
            continue
        if p == "+":
            parts.append(r"\s*\+\s*")
        elif p.isspace():
            parts.append(r"\s+")
        else:
            parts.append(re.escape(p))
    return "".join(parts)


PREP_ART = {
    "nel", "nella", "nei", "nelle", "negli", "sul", "sulla", "presso", "di", "del", "della", "dei",
    "delle", "degli", "da", "dal", "dalla", "per", "of", "for", "by", "at", "from", "in", "the", "a",
    "an", "il", "la", "lo", "gli", "le", "un", "una",
}

# Generic "Gruppo X" / "Group X" prefix; possessive "'s", or bare typographic "’"
# (bare ASCII apostrophe may be a closing quote and is left alone).
GROUP_PREFIX = r"(?:(?:gruppo|group)\s+)?"
POSSESSIVE = r"(?:['’]s|’)"

# Corporate form immediately after full name ("Cementir Holding N.V.", "Diasorin S.p.A.")
FORM_SUFFIX = (
    r"(?:\s+(?:N\.V\.?|S\.p\.A\.?|S\.A\.?|SpA|S\.r\.l\.?|Inc\.?|Group|Holding|Plc|Ltd\.?|Corp\.?"
    r"|Corporation))*"
)


def _stage(alt: str, with_forms: bool = False) -> dict:
    """Regexes for one stage (full names or individual words): attribution, possessive, bare."""
    name = rf"{GROUP_PREFIX}(?P<core>{alt})" + (FORM_SUFFIX if with_forms else "")
    return {
        "in_poss": re.compile(rf"(?<!\w)(?P<pref>in\s+)(?P<nome>{name}){POSSESSIVE}(?!\w)", re.I),
        "prep": re.compile(
            rf"(?<!\w)(?:{PREPOSITIONS})\s+(?:(?:the|il|la|lo|gli|le|i)\s+)?(?P<nome>{name})"
            rf"(?:{POSSESSIVE})?(?!\w)",
            re.I,
        ),
        "dell": re.compile(rf"(?<!\w)dell['’]\s*(?P<nome>{name})(?:{POSSESSIVE})?(?!\w)", re.I),
        "poss": re.compile(rf"(?<!\w)(?P<nome>{name}){POSSESSIVE}(?!\w)", re.I),
        "bare": re.compile(rf"(?<!\w)(?P<nome>{name})(?!\w)", re.I),
    }


def _remove(rx: re.Pattern, text: str, edits: list[str]) -> str:
    """Remove phrase; if ``in`` prefix is present, keep ``in`` and remove only the name."""

    def rep(m: re.Match) -> str:
        if not m.group("core")[:1].isupper():
            return m.group(0)
        pref = m.groupdict().get("pref") or ""
        edits.append("removed '" + " ".join(m.group(0)[len(pref) :].split()) + "'")
        return pref if pref else " "

    return rx.sub(rep, text)


def _replace(rx: re.Pattern, text: str, lang: str, edits: list[str]) -> str:
    """Remaining occurrences: generic subject where sentence needs one, otherwise strip."""
    is_it = lang == "it"
    out: list[str] = []
    last = 0
    for m in rx.finditer(text):
        if not m.group("core")[:1].isupper():
            continue
        out.append(text[last : m.start()])
        before = "".join(out)
        name = " ".join(m.group("nome").split())
        nxt_ch = text[m.end() :].lstrip()[:1]
        at_start = before.rstrip() == "" or before.rstrip()[-1] in ".?!:"
        word_m = re.search(r"(\w+)\s*$", before)
        head = word_m.group(1).lower() if word_m else ""
        is_subject = at_start or (head in SUBJECT_HEADS and (not nxt_ch or nxt_ch in ",;:?!)"))
        next_word_m = re.match(r"\s*(\w+)", text[m.end() :])
        next_word = next_word_m.group(1).lower() if next_word_m else ""
        if is_subject:
            if at_start:
                repl = "La società" if is_it else "The company"
            else:
                repl = "la società" if is_it else "the company"
            out.append(repl)
            edits.append(f"replaced '{name}' with '{repl}'")
        elif word_m and head in PREP_ART and next_word in PREP_ART:
            # "nel <name> nel 2025": drop preceding preposition too so it doesn't double up
            out[:] = [before[: word_m.start(1)] + " "]
            edits.append(f"removed '{word_m.group(1)} {name}'")
        else:
            out.append(" ")
            edits.append(f"removed '{name}'")
        last = m.end()
    out.append(text[last:])
    return "".join(out)


class IssuerName:
    """Issuer name removal rules. A match only counts if its first letter is uppercase.

    Two stages: full name (and without corporate forms) first, then words and acronyms, so
    "Monte dei Paschi di Siena" is not split into "dei Paschi" and "di Siena".
    """

    def __init__(self, issuer: str) -> None:
        self.variants = name_variants(issuer)
        self.alt: str | None = None
        self.all_re: re.Pattern | None = None
        self.stages: list[dict] = []
        if not self.variants:
            return
        self.alt = "|".join(f"(?:{_pattern_piece(v)})" for v, _ in self.variants)
        self.all_re = re.compile(
            rf"(?<!\w)(?P<nome>{GROUP_PREFIX}(?P<core>{self.alt}))(?!\w)", re.I
        )
        for group, with_forms in (
            ([v for v, k in self.variants if k in ("full", "no_forms")], True),
            ([v for v, k in self.variants if k in ("word", "acronym", "initials")], False),
        ):
            if group:
                self.stages.append(_stage("|".join(f"(?:{_pattern_piece(v)})" for v in group), with_forms))

    def contains(self, text: str) -> bool:
        if self.all_re is None:
            return False
        return any(m.group("core")[:1].isupper() for m in self.all_re.finditer(text))

    def strip_name(self, question: str, lang: str) -> tuple[str, list[str]]:
        if not self.stages:
            return question, []
        edits: list[str] = []
        t = question
        for st in self.stages:
            t = _remove(st["in_poss"], t, edits)
            t = _remove(st["prep"], t, edits)
            t = _remove(st["dell"], t, edits)
            t = _remove(st["poss"], t, edits)
            t = _replace(st["bare"], t, lang, edits)
        if not edits:
            return question, []
        return _clean_text(t, question), edits


def _is_suspect(new_q: str, modified: bool) -> tuple[bool, bool]:
    """``(spec_criterion, dangling_grammar)`` for a modified question."""
    if not modified:
        return False, False
    criterion = len(new_q) < SHORT_THRESHOLD or not new_q.rstrip().endswith("?")
    return criterion, DANGLING_HEADS.search(new_q) is not None


# ----------------------------------------------------------------------------- ambiguity


def _check_ambiguity(recs: list[dict], dev_ids: set[str], meta: dict[str, dict]) -> list[dict]:
    """Per question: does gold text appear in its own document? In which other documents?

    Candidates: all 51 dev docs, plus extracted docs sharing the same ``(type, language)``.
    Each document is streamed and read once.
    """
    n = len(recs)
    by_key: dict[tuple, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(recs):
        if r["key"] is not None:
            by_key[r["key"]].append(i)
    same: list[list[str]] = [[] for _ in range(n)]
    other: list[list[str]] = [[] for _ in range(n)]
    own = [False] * n
    docs = sorted(d for d in set(meta) | dev_ids if (EXTRACTED / d / "text.txt").is_file())
    for d in docs:
        raw = _doc_text(d)
        if raw is None:
            continue
        text = _norm(PAGE_RE.sub(" ", raw))
        cand: set[int] = set()
        if d in dev_ids:
            cand.update(range(n))
        m_d = meta.get(d, {})
        if m_d:
            doc_type = m_d.get("type") or m_d.get("tipo")
            doc_lang = m_d.get("language") or m_d.get("lingua")
            cand.update(by_key.get((doc_type, doc_lang), []))
        g_d = m_d.get("group") or m_d.get("gruppo")
        for i in cand:
            r = recs[i]
            if not r["gold"]:
                continue
            if r["doc"] == d:
                if r["gold"] in text:
                    own[i] = True
                continue
            if r["gold"] in text:
                (same if (g_d is not None and g_d == r["group"]) else other)[i].append(d)
    outcomes = []
    for i, _r in enumerate(recs):
        outcomes.append(
            {
                "ambiguous": bool(same[i] or other[i]),
                "same_group_only": bool(same[i]) and not other[i],
                "with_other_group": bool(other[i]),
                "own_doc": own[i],
                "match_same_group": same[i],
                "match_other_group": other[i],
            }
        )
    return outcomes


# ----------------------------------------------------------------------------- BM25 prior


def _restrict_bm25(full: DocBM25, ids: list[str]) -> DocBM25:
    """BM25 index restricted to ``ids``: filtered postings, recomputed L/avg/idf."""
    keep = set(ids)
    r = DocBM25.__new__(DocBM25)
    r.L = {d: full.L[d] for d in ids}
    r.docs = sorted(r.L)
    r.pos = {d: i for i, d in enumerate(r.docs)}
    r.avg = sum(r.L.values()) / len(r.L)
    r.post = collections.defaultdict(dict)
    for w, p in full.post.items():
        sub = {d: f for d, f in p.items() if d in keep}
        if sub:
            r.post[w] = sub
    n = len(r.docs)
    r.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in r.post.items()}
    return r


def _prior_outcomes(bm: DocBM25, pairs: list[tuple[str, str]]) -> list[tuple[bool, bool, bool]]:
    """For each ``(gold_doc, question)``: ``(top1_ok, top3_ok, all_zero_scores)``."""
    out = []
    for gold, q in pairs:
        sc = bm.scores(q)
        order = np.argsort(-sc, kind="stable")[: min(3, len(sc))]
        top = [bm.docs[i] for i in order]
        out.append((bool(top and top[0] == gold), gold in top, bool(sc.max() <= 0)))
    return out


def _summarize_prior(outcomes: list[tuple[bool, bool, bool]]) -> dict:
    n = len(outcomes)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "top1": round(sum(e[0] for e in outcomes) / n, 4),
        "top3": round(sum(e[1] for e in outcomes) / n, 4),
        "all_zero_scores": sum(e[2] for e in outcomes),
    }


# ----------------------------------------------------------------------------- residuals


def _identifiers(question: str, title: str) -> tuple[list[str], list[str]]:
    """Capitalized words >= 4 letters in title; capitalized doc-type words."""
    title_words = {w.lower() for w in re.findall(r"\w+", title) if len(w) >= 4}
    from_title, of_type = [], []
    for w in re.findall(r"\w+", question):
        if not w[:1].isupper():
            continue
        lw = w.lower()
        if len(w) >= 4 and lw in title_words:
            from_title.append(w)
        if lw in DOC_TYPES:
            of_type.append(w)
    return sorted(set(from_title)), sorted(set(of_type))


def _cap_phrases(question: str) -> set[str]:
    """Phrases of 1-3 consecutive capitalized words (excluding leading function words)."""
    out: set[str] = set()
    run: list[str] = []
    for t in re.findall(r"\w+", question) + [""]:
        if t[:1].isupper() and t.lower() not in FUNCTION_WORDS:
            run.append(t)
            continue
        for k in (1, 2, 3):
            for i in range(len(run) - k + 1):
                s = " ".join(run[i : i + k])
                if len(s) >= 3:
                    out.add(s)
        run = []
    return out


def _leaves(obj, path: str = ""):
    """Yield all nested string values with their dotted path (excluding top-level text keys)."""
    excluded = {"question", "original_question", "answer_text", "qid", "original_qid", "doc_id"}
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if path == "" and k in excluded:
                continue
            yield from _leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v, path + "[]")


# ----------------------------------------------------------------------------- I/O


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _counts(entries: list[dict]) -> dict:
    n = len(entries)
    modified = sum(1 for v in entries if v["edits"])
    suspect_spec = sum(1 for v in entries if v["suspect_spec"])
    dangling = sum(1 for v in entries if v["dangling"])
    suspect = sum(1 for v in entries if v["new"]["nameless_suspect"])
    ambiguous = sum(1 for v in entries if v["amb"]["ambiguous"])
    clean = sum(
        1
        for v in entries
        if not v["new"]["nameless_ambiguous"] and not v["new"]["nameless_suspect"]
    )
    return {
        "questions": n,
        "modified": modified,
        "unchanged": n - modified,
        "suspect_spec_criterion": suspect_spec,
        "suspect_dangling_grammar": dangling,
        "suspect_total": suspect,
        "ambiguous": ambiguous,
        "ambiguous_same_group_only": sum(1 for v in entries if v["amb"]["same_group_only"]),
        "ambiguous_with_other_group": sum(1 for v in entries if v["amb"]["with_other_group"]),
        "clean": clean,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--questions",
        action="append",
        required=True,
        metavar="JSONL",
        help="dev set to strip issuer names from (repeatable)",
    )
    p.add_argument("--out-dir", default=str(OUT_DEFAULT), help="output directory (default: %(default)s)")
    p.add_argument("--qid-prefix", default="nl-", help="prefix for rewritten qids (default: %(default)s)")
    a = p.parse_args(argv)
    t0 = time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = _read_documents()
    dev_ids = {d for d, r in meta.items() if r.get("split") == "dev"}

    # 1. read dev sets and strip issuer names
    print("[1/5] stripping issuer names from questions", flush=True)
    in_files: list[tuple[str, list[dict]]] = []
    for f in a.questions:
        pth = Path(f) if Path(f).is_file() else ROOT / f
        if not pth.is_file():
            raise SystemExit(f"dev set not found: {f}")
        file_stem = pth.name.removesuffix(".jsonl")
        base = NAME_ALIASES.get(file_stem, file_stem.replace(".", "-"))
        rows = [json.loads(x) for x in pth.read_text(encoding="utf-8").splitlines() if x.strip()]
        in_files.append((base, rows))
    bases = [b for b, _ in in_files]
    if len(set(bases)) != len(bases):
        raise SystemExit(f"duplicate output base names: {bases}")

    names: dict[str, IssuerName] = {}

    def name_for(doc_id: str) -> IssuerName:
        if doc_id not in names:
            row = meta.get(doc_id, {})
            issuer = row.get("issuer") or row.get("emittente", "")
            names[doc_id] = IssuerName(issuer)
        return names[doc_id]

    entries: list[dict] = []
    for base, rows in in_files:
        for r in rows:
            lang = "en" if (r.get("language") or r.get("lingua")) == "en" else "it"
            q_new, edits = name_for(r["doc_id"]).strip_name(r["question"], lang)
            susp, dang = _is_suspect(q_new, bool(edits))
            nr = dict(r)
            nr["qid"] = a.qid_prefix + r["qid"]
            nr["original_qid"] = r["qid"]
            nr["original_question"] = r["question"]
            nr["question"] = q_new
            nr["nameless_edits"] = edits
            nr["nameless_suspect"] = bool(susp or dang)
            nr["nameless_ambiguous"] = False
            entries.append(
                {
                    "file": base,
                    "orig": r,
                    "new": nr,
                    "edits": edits,
                    "suspect_spec": susp,
                    "dangling": dang,
                    "amb": None,
                }
            )
    if len({v["new"]["qid"] for v in entries}) != len(entries):
        raise SystemExit("duplicate rewritten qids: prefix does not disambiguate qids")

    # 2. ambiguity (streaming over documents)
    print(f"[2/5] ambiguity ({len(entries)} questions, streaming documents)", flush=True)
    recs = []
    for v in entries:
        m = meta.get(v["orig"]["doc_id"], {})
        doc_type = m.get("type") or m.get("tipo")
        doc_lang = m.get("language") or m.get("lingua")
        recs.append(
            {
                "doc": v["orig"]["doc_id"],
                "gold": _norm(v["orig"].get("answer_text") or ""),
                "group": m.get("group") or m.get("gruppo"),
                "key": (doc_type, doc_lang) if m else None,
                "type": v["orig"].get("type"),
            }
        )
    outcomes = _check_ambiguity(recs, dev_ids, meta)
    for v, e in zip(entries, outcomes):
        v["amb"] = e
        v["new"]["nameless_ambiguous"] = e["ambiguous"]

    # 3. output files
    print("[3/5] writing nameless dev sets", flush=True)
    for base in bases:
        rows_b = [v["new"] for v in entries if v["file"] == base]
        _write_jsonl(out / f"{base}-nameless.jsonl", rows_b)
        clean = [x for x in rows_b if not x["nameless_ambiguous"] and not x["nameless_suspect"]]
        _write_jsonl(out / f"{base}-nameless-clean.jsonl", clean)
    ambiguous_json = {
        "counts": _counts(entries),
        "ambiguous": [
            {
                "qid": v["new"]["qid"],
                "original_qid": v["new"]["original_qid"],
                "file": v["file"],
                "doc_id": v["orig"]["doc_id"],
                "type": v["orig"].get("type"),
                "group": recs[i]["group"],
                "short_answer": len(v["orig"].get("answer_text") or "") < SHORT_ANSWER_THRESHOLD,
                "match_same_group": v["amb"]["match_same_group"],
                "match_other_group": v["amb"]["match_other_group"],
            }
            for i, v in enumerate(entries)
            if v["amb"]["ambiguous"]
        ],
    }
    (out / "ambiguous.json").write_text(
        json.dumps(ambiguous_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4. BM25 prior with and without name (full extracted index and restricted to 51 dev docs)
    print("[4/5] BM25 prior: indexing all extracted documents (once)", flush=True)
    full_bm = DocBM25(EXTRACTED)
    dev_avail = sorted(d for d in dev_ids if d in full_bm.pos)
    if len(dev_avail) != len(dev_ids):
        print(f"WARNING: dev docs missing extracted text: {sorted(dev_ids - set(dev_avail))}", flush=True)
    restricted = _restrict_bm25(full_bm, dev_avail)
    print(f"      full index: {len(full_bm.docs)} docs; restricted: {len(restricted.docs)}", flush=True)
    leakage: dict[str, dict] = {}
    for pool_name, bm in (("all_documents", full_bm), ("dev51", restricted)):
        leakage[pool_name] = {}
        for variant in ("with_name", "nameless"):
            texts = [v["orig"]["question"] if variant == "with_name" else v["new"]["question"] for v in entries]
            pairs = [(v["orig"]["doc_id"], t) for v, t in zip(entries, texts)]
            p_out = _prior_outcomes(bm, pairs)
            leakage[pool_name][variant] = {
                "total": _summarize_prior(p_out),
                **{b: _summarize_prior([e for e, v in zip(p_out, entries) if v["file"] == b]) for b in bases},
            }
        print(
            f"      {pool_name}: top-1 with name "
            f"{leakage[pool_name]['with_name']['total']['top1']} -> nameless "
            f"{leakage[pool_name]['nameless']['total']['top1']}",
            flush=True,
        )

    # 5. residuals, nested fields, examples, checks.json
    print("[5/5] residuals and checks", flush=True)
    titles: dict[str, str] = {}
    n_strong = n_title = n_type = n_strong_mod = 0
    ngrams: collections.Counter = collections.Counter()
    ngrams_title: collections.Counter = collections.Counter()
    issuer_residuals: list[dict] = []
    for v in entries:
        d = v["orig"]["doc_id"]
        if d not in titles:
            titles[d] = _doc_title(d)
        q_txt = v["new"]["question"]
        from_title, of_type = _identifiers(q_txt, titles[d])
        if from_title or of_type:
            n_strong += 1
            n_strong_mod += bool(v["edits"])
        n_title += bool(from_title)
        n_type += bool(of_type)
        phrases = _cap_phrases(q_txt)
        ngrams.update(phrases)
        tl = titles[d].lower()
        ngrams_title.update(s for s in phrases if s.lower() in tl)
        if name_for(d).contains(q_txt):
            issuer_residuals.append({"qid": v["new"]["qid"], "question": q_txt})
    top30 = [
        {"phrase": s, "questions": c, "in_own_doc_title": ngrams_title.get(s, 0)}
        for s, c in sorted(ngrams.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    ]

    nested_with_name: collections.Counter = collections.Counter()
    for v in entries:
        nm = name_for(v["orig"]["doc_id"])
        if nm.alt is None:
            continue
        for path, s in _leaves(v["orig"]):
            if nm.contains(s):
                nested_with_name[path] += 1

    examples_pool = [v for v in entries if v["edits"]]
    sample = random.Random(SEED).sample(examples_pool, min(10, len(examples_pool)))
    examples = [
        {
            "qid": v["new"]["qid"],
            "original_qid": v["new"]["original_qid"],
            "original": v["orig"]["question"],
            "nameless": v["new"]["question"],
            "edits": v["edits"],
        }
        for v in sample
    ]

    checks = {
        "params": {
            "questions": a.questions,
            "out_dir": str(out),
            "qid_prefix": a.qid_prefix,
            "example_seed": SEED,
            "short_threshold": SHORT_THRESHOLD,
            "short_answer_threshold": SHORT_ANSWER_THRESHOLD,
        },
        "edit_counts": {
            "total": _counts(entries),
            **{b: _counts([v for v in entries if v["file"] == b]) for b in bases},
        },
        "bm25_prior_leakage": leakage,
        "residuals": {
            "nameless_questions": len(entries),
            "with_strong_identifier": n_strong,
            "of_which_modified": n_strong_mod,
            "with_title_word": n_title,
            "with_doc_type_word": n_type,
            "top30_phrases": top30,
            "issuer_still_present": len(issuer_residuals),
            "issuer_still_present_examples": issuer_residuals[:20],
        },
        "ambiguity": {
            "answer_in_own_document": {
                "ok": sum(1 for r, e in zip(recs, outcomes) if r["gold"] and e["own_doc"]),
                "not_ok": sum(1 for r, e in zip(recs, outcomes) if r["gold"] and not e["own_doc"]),
                "not_ok_qids": [
                    v["new"]["qid"]
                    for v, r, e in zip(entries, recs, outcomes)
                    if r["gold"] and not e["own_doc"]
                ][:50],
                "without_answer_text": sum(1 for r in recs if not r["gold"]),
            },
            "ambiguous": ambiguous_json["counts"]["ambiguous"],
            "ambiguous_short_answer": sum(1 for x in ambiguous_json["ambiguous"] if x["short_answer"]),
            "ambiguous_by_type": dict(collections.Counter(x["type"] for x in ambiguous_json["ambiguous"])),
        },
        "nested_fields_with_original_name": dict(nested_with_name),
        "variants_per_document": {
            d: {
                "issuer": meta.get(d, {}).get("issuer") or meta.get(d, {}).get("emittente", ""),
                "variants": [[t, k] for t, k in name_for(d).variants],
            }
            for d in sorted({v["orig"]["doc_id"] for v in entries})
        },
        "common_words_stoplist": sorted(COMMON_WORDS),
        "examples": examples,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")

    # stdout summary
    c = checks["edit_counts"]
    print("\n=== (3) EDIT COUNTS ===")
    for k, val in c["total"].items():
        print(f"  {k}: {val}")
    print("\n=== (1) LEAKAGE: prior top-1 / top-3 ===")
    for pool_name in ("all_documents", "dev51"):
        for variant in ("with_name", "nameless"):
            r = leakage[pool_name][variant]["total"]
            print(
                f"  {pool_name:17s} {variant:10s} n={r['n']} top1={r['top1']} top3={r['top3']} "
                f"all_zero={r['all_zero_scores']}"
            )
    print("\n=== (1) RESIDUALS in nameless questions ===")
    print(
        f"  with strong identifier (title word or doc type): {n_strong} "
        f"(of which modified: {n_strong_mod})"
    )
    print(f"  with title word: {n_title}; with doc-type word: {n_type}")
    print(f"  issuer still present: {len(issuer_residuals)}")
    print("  top 30 residual phrases (questions; in own document title):")
    for x in top30:
        print(f"    {x['questions']:4d}  {x['in_own_doc_title']:4d}  {x['phrase']}")
    print("\n=== (2) AMBIGUITY ===")
    amb = checks["ambiguity"]["answer_in_own_document"]
    print(
        f"  gold in own document: ok={amb['ok']} not_ok={amb['not_ok']} "
        f"no_text={amb['without_answer_text']}"
    )
    print(
        f"  ambiguous: {c['total']['ambiguous']} (same group only: {c['total']['ambiguous_same_group_only']}, "
        f"with other group: {c['total']['ambiguous_with_other_group']}); "
        f"with short answer (<{SHORT_ANSWER_THRESHOLD}): {checks['ambiguity']['ambiguous_short_answer']}"
    )
    print(f"  clean: {c['total']['clean']}")
    print("\n=== EXAMPLES (fixed seed) ===")
    for e in examples:
        print(f"- [{e['qid']}]\n    orig: {e['original']}\n    nl:   {e['nameless']}")
    print(f"\nnested fields with name: {dict(nested_with_name)}")
    print(f"files written to {out} ({checks['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
