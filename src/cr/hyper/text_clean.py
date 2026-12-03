"""Lossless PDF text cleaning, code/acronym extraction, and cross-reference detection.

All text normalization preserves an exact monotonic mapping back to original character
offsets in ``text.txt`` so retrieved spans align byte-for-byte with ground-truth
benchmarks without corrupting hyphenated alphanumeric part numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PAGE_MARKER_RE = re.compile(r"\[\[(?:page|pagina)\s+(\d+)\]\]", re.IGNORECASE)

# Typographic normalization table (single-char 1:1 replacements keep offsets identical)
_CHAR_NORM = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00a0": " ",
}

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}

# Match soft-hyphen or line-break hyphen between two lowercase letters (true word wrap,
# NOT uppercase alphanumeric codes like "A02B-\n0323" or hyphenated compounds like "ISO-\n9001").
_DEHYPHEN_RE = re.compile(r"([a-zà-öø-ÿ]{2,})(?:\u00ad|-[ \t]*\r?\n[ \t]*)([a-zà-öø-ÿ]{2,})")

# Standards / norms / legal references (general IT + EN patterns)
_NORM_RE = re.compile(
    r"\b(?:"
    r"(?:ISO|IEC|EN|CEI|UNI|DIN|ASTM|IEEE|ANSI|NFPA|UL|CSA|VDE|BS)\s*[-/]?\s*\d{2,6}"
    r"(?:[-:.]\d+[A-Za-z0-9]*)*"
    r"|(?:ESRS|IFRS|IAS|GRI|SASB|TCFD|CSRD|SFDR|NIS2|GDPR|DORA)\s*[A-Z]?\d*(?:[-.]\d+)*"
    r"|(?:Art\.?|Articolo|Article|Reg\.?|D\.?\s*Lgs\.?|L\.?|Dir\.?)\s*\d+(?:[-/]\d+)*"
    r")\b",
    re.IGNORECASE,
)

# ISIN (2 uppercase letters + 9 alnum + 1 check digit), LEI (20 alnum), WKN / part numbers /
# error codes / hardware codes: must contain at least 1 letter AND 1 digit (or strict separators)
_ALNUM_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"[A-Z]{2}[A-Z0-9]{9}\d"  # ISIN
    r"|[A-Z0-9]{1,8}(?:[-_/#.][A-Z0-9]{1,10}){1,4}"  # structured code e.g. A02B-0323-J802#35, 7H-04
    r"|[A-Z]{1,6}\d{2,}[A-Z0-9#\-/]*"  # prefix+digits e.g. EXCGSM01, DMED111MID, BF09
    r"|\d{1,3}[A-Z]{1,4}[-_/#]?\d{1,5}[A-Z0-9]*"  # digit-led code e.g. 7H-04, 3F20
    r")(?![A-Za-z0-9])"
)

# Standalone ALL-CAPS acronyms or register names (2..8 uppercase chars, e.g. WDTE, PFN, CAGR)
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,8}(?:[0-9]{1,2})?)\b")

# Common words / Roman numerals / generic tokens that should NOT be treated as rare codes/acronyms
_STOP_ACRONYMS = frozenset(
    {
        "THE",
        "AND",
        "FOR",
        "WITH",
        "FROM",
        "THAT",
        "THIS",
        "ARE",
        "WAS",
        "NOT",
        "ALL",
        "ANY",
        "BUT",
        "CAN",
        "MAY",
        "NEW",
        "ONE",
        "TWO",
        "PER",
        "DEL",
        "DEI",
        "NEL",
        "SUL",
        "CON",
        "NON",
        "UNA",
        "UNO",
        "CHE",
        "GLI",
        "DAL",
        "EUR",
        "USD",
        "GBP",
        "CHF",
        "JPY",
        "CNY",
        "SPA",
        "SRL",
        "INC",
        "LTD",
        "LLC",
        "PLC",
        "AG",
        "SA",
        "NV",
        "BV",
        "GMBH",
        "II",
        "III",
        "IV",
        "VI",
        "VII",
        "VIII",
        "IX",
        "XI",
        "XII",
        "XIII",
        "XIV",
        "XV",
        "XVI",
        "XVII",
        "XVIII",
        "XIX",
        "XX",
        "NO",
        "YES",
        "OK",
        "OR",
        "IN",
        "ON",
        "AT",
        "TO",
        "OF",
        "BY",
        "AS",
        "IS",
        "IT",
        "EN",
        "DE",
        "FR",
        "ES",
        "EU",
        "US",
        "UK",
        "FY",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "H1",
        "H2",
        "YTD",
        "YOY",
        "QOQ",
        "MIN",
        "MAX",
        "AVG",
        "STD",
        "REF",
        "FIG",
        "TAB",
        "PAG",
        "SEC",
        "CAP",
        "ART",
        "PAR",
        "NOTE",
        "PAGE",
        "TOTAL",
        "GROUP",
        "TABLE",
        "CHART",
        "INDEX",
        "ANNEX",
        "PART",
        "DATA",
        "YEAR",
        "DATE",
        "NAME",
        "TYPE",
        "ITEM",
        "UNIT",
        "CODE",
        "RISK",
        "CASH",
        "DEBT",
        "COST",
        "LOSS",
        "GAIN",
        "RATE",
        "PLAN",
        "BOARD",
        "AUDIT",
        "SHARE",
        "VALUE",
        "ASSET",
        "SALES",
        "OTHER",
        "NOTES",
    }
)

# Pure date / numeric false positives for code regex (e.g. 2024-05-01, 31/12/2024, 12.34)
_DATE_OR_NUM_RE = re.compile(r"^(?:\d{1,4}[-/.]\d{1,2}(?:[-/.]\d{1,4})?|\d+(?:[.,]\d+)?%?)$")

# Acronym definition patterns:
# 1) "Full Expansion Text (ACRONYM)"
_ACR_DEF_PARENS_RE = re.compile(
    r"([A-ZÀ-ÖØ-Þa-zà-öø-ÿ][A-Za-zÀ-öø-ÿ0-9\-/,' ]{4,110}?)\s*\(([A-Z][A-Z0-9\-/]{1,9})\)"
)
# 2) "ACRONYM (Full Expansion Text)"
_ACR_DEF_REV_RE = re.compile(
    r"\b([A-Z][A-Z0-9\-/]{1,9})\s*\(([A-ZÀ-ÖØ-Þa-zà-öø-ÿ][A-Za-zÀ-öø-ÿ0-9\-/,' ]{5,110}?)\)"
)
# 3) Glossary line "ACRONYM: Full Expansion" or "ACRONYM - Full Expansion"
_ACR_DEF_GLOSS_RE = re.compile(
    r"(?:^|\n)[ \t]*([A-Z][A-Z0-9\-/]{1,9})[ \t]*[:\-–][ \t]+([A-ZÀ-ÖØ-Þ][^\n;]{5,110})"
)

# Cross-reference patterns (IT + EN)
_XREF_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "page",
        re.compile(
            r"\b(?:(?:vedi|vedere|cfr\.?|v\.|see|refer\s+to|on|at)\s+(?:pp?\.?)\s*"
            r"|(?:pag\.?|pagina|pagg\.?|page|pages)\s*)"
            r"(\d+(?:[-.]\d+)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "section",
        re.compile(
            r"\b(?:sezione|sez\.?|capitolo|cap\.?|paragrafo|par\.?|articolo|art\.?|"
            r"section|sec\.?|chapter|chap\.?|clause|paragraph|appendix|allegato)\s+"
            r"([A-Z0-9]+(?:\.[A-Z0-9]+){0,3})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "note",
        re.compile(
            r"\b(?:nota|note|rif\.?|riferimento|footnote|ref\.?)\s*"
            r"(?:n\.?\s*)?(\d{1,3}[a-z]?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "table",
        re.compile(
            r"\b(?:tabella|tab\.?|table|tbl\.?|prospetto)\s*"
            r"(?:n\.?\s*)?([A-Z0-9]+(?:[.-]\d+)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "figure",
        re.compile(
            r"\b(?:figura|fig\.?|grafico|schema|diagramma|figure|chart|graph|diagram)\s*"
            r"(?:n\.?\s*)?([A-Z0-9]+(?:[.-]\d+)?)\b",
            re.IGNORECASE,
        ),
    ),
]

# Exception / derogation / restatement / caveat cues (IT + EN)
_EXCEPTION_RE = re.compile(
    r"\b(?:"
    r"eccetto|salvo|ad\s+eccezione|fatto\s+salvo|in\s+deroga|deroga|esclus[oaie]|"
    r"tuttavia|nonostante|a\s+meno\s+che|qualora|limitatamente|"
    r"riespost[oaie]|rideterminat[oaie]|rettificat[oaie]|aggiornat[oaie]|rivist[oaie]|"
    r"except|unless|notwithstanding|derogation|excluding|excluded|provided\s+that|"
    r"subject\s+to|however|restated|restatement|revised|superseded|amended|override|waiver"
    r")\b",
    re.IGNORECASE,
)

_FOOTNOTE_START_RE = re.compile(
    r"^(?:\(\d{1,2}\)|\[\d{1,2}\]|\d{1,2}\)|\*{1,3}|†|‡|§|Nota\b|Note\b|Fonte:|Source:)",
    re.IGNORECASE,
)

# Proper noun phrase extractor (multi-word capitalized entities, company/product/location names)
_ENTITY_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-Þ][A-Za-zÀ-öø-ÿ0-9&'.-]{1,}"
    r"(?:\s+(?:(?:di|del|della|delle|degli|e|ed|of|and|for|the|&)\s+)?"
    r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-öø-ÿ0-9&'.-]{1,}){0,4})\b"
)

_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_PERIOD_RE = re.compile(
    r"\b([1-4]Q\d{2}|Q[1-4]\s*(?:19|20)?\d{2}|[12]H\s*(?:19|20)?\d{2}|"
    r"H[12]\s*(?:19|20)?\d{2}|FY\s*(?:19|20)?\d{2})\b",
    re.IGNORECASE,
)
_NUMBERED_CAT_RE = re.compile(
    r"\b((?:Scope|Category|Cat\.?|Tier|Stage|Level|Class)\s+\d{1,2})\b",
    re.IGNORECASE,
)
_CODE_RANGE_PART_RE = re.compile(r"^([A-Z]{2,6})(\d+)$")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class CleanedText:
    """De-hyphenated, normalized text paired with exact monotonic offset map to ``raw_text``."""

    clean: str
    raw: str
    # clean_to_raw[i] = original char index in `raw` corresponding to `clean[i]`
    clean_to_raw: tuple[int, ...]

    def to_raw_span(self, c_start: int, c_end: int) -> tuple[int, int]:
        """Map half-open ``[c_start, c_end)`` in ``clean`` back to ``raw`` char offsets."""
        n = len(self.clean_to_raw)
        if n == 0 or c_start >= c_end:
            return (0, 0)
        lo = max(0, min(n - 1, int(c_start)))
        hi = max(lo, min(n - 1, int(c_end) - 1))
        r_start = self.clean_to_raw[lo]
        r_end = self.clean_to_raw[hi] + 1
        return (r_start, min(len(self.raw), max(r_start, r_end)))


@dataclass(frozen=True)
class CrossRef:
    """Structured cross-reference detected inside a unit."""

    ref_kind: str  # "page" | "section" | "note" | "table" | "figure"
    target: str
    raw_match: str
    char_offset: int


def clean_text_with_offset_map(raw_text: str) -> CleanedText:
    """Repair PDF line-break hyphenation & typographic artifacts with lossless offset map.

    Guarantees:
      - ``len(result.clean) == len(result.clean_to_raw)``
      - Hyphenated alphanumeric codes (e.g. ``A02B-0323``) are untouched.
      - Lowercase PDF wraps (e.g. ``sola-\\nmente``, ``resi-\\ndue``) are rejoined cleanly.
    """
    if not raw_text:
        return CleanedText(clean="", raw="", clean_to_raw=())

    # Step 1: Identify char ranges to delete for lowercase line-break de-hyphenation
    skip_mask = bytearray(len(raw_text))
    for m in _DEHYPHEN_RE.finditer(raw_text):
        # Delete everything between group 1 end and group 2 start (the hyphen + newline + indent)
        del_s = m.end(1)
        del_e = m.start(2)
        for idx in range(del_s, del_e):
            skip_mask[idx] = 1

    out_chars: list[str] = []
    out_map: list[int] = []
    for idx, ch in enumerate(raw_text):
        if skip_mask[idx]:
            continue
        if ch == "\u00ad":
            # Soft hyphen inside a word: drop silently
            continue
        lig = _LIGATURES.get(ch)
        if lig is not None:
            for lc in lig:
                out_chars.append(lc)
                out_map.append(idx)
            continue
        norm_ch = _CHAR_NORM.get(ch, ch)
        out_chars.append(norm_ch)
        out_map.append(idx)

    return CleanedText(clean="".join(out_chars), raw=raw_text, clean_to_raw=tuple(out_map))


def clean_text_fast(raw_text: str) -> str:
    """Fast de-hyphenated & normalized text when char-offset mapping is not needed."""
    if not raw_text:
        return ""
    s = _DEHYPHEN_RE.sub(r"\1\2", raw_text).replace("\u00ad", "")
    for k, v in _LIGATURES.items():
        if k in s:
            s = s.replace(k, v)
    for k, v in _CHAR_NORM.items():
        if k in s:
            s = s.replace(k, v)
    return s


def canonicalize_code(code: str) -> str:
    """Normalize an alphanumeric code/norm to separator-free lowercase canonical form.

    Example: ``"A02B-0323-J802#35"`` -> ``"a02b0323j80235"``, ``"IEC 61508"`` -> ``"iec61508"``.
    """
    return re.sub(r"[^a-z0-9]+", "", code.lower())


def _expand_code_range_or_pair(tok: str) -> list[str]:
    """Split typographic ranges/slash pairs (e.g. ``DMG7000-DMG9000``, ``10M/12M``) into parts.

    Preserves single structured part numbers (e.g. ``A02B-0323-J802#35``, ``7H-04``, ``C1-P17``).
    """
    # Typographic en/em-dash always denotes a range, never an ASCII part-number hyphen
    if "\u2013" in tok or "\u2014" in tok:
        return [p for p in re.split(r"[\u2013\u2014]+", tok) if p]
    # Slash-paired alphanumeric codes (e.g. "10M/12M", "7H-04/7H-06")
    if "/" in tok:
        parts = [p for p in tok.split("/") if p]
        if len(parts) == 2 and all(
            any(c.isalpha() for c in p) and any(c.isdigit() for c in p) for p in parts
        ):
            return parts
    # Same-prefix hyphen range (e.g. "DMG7000-DMG9000", "DC3-DC5")
    if "-" in tok:
        parts = [p for p in tok.split("-") if p]
        if len(parts) == 2:
            m1 = _CODE_RANGE_PART_RE.match(parts[0].upper())
            m2 = _CODE_RANGE_PART_RE.match(parts[1].upper())
            if m1 and m2 and m1.group(1) == m2.group(1) and m1.group(2) != m2.group(2):
                return parts
    return [tok]


def extract_codes(text: str) -> list[str]:
    """Extract deduplicated technical/financial codes, standards, part numbers, and ISINs."""
    seen: set[str] = set()
    out: list[str] = []

    def _add_single(raw: str) -> None:
        tok = raw.strip(".,;:()[]{}")
        if len(tok) < 3 or len(tok) > 40:
            return
        if _DATE_OR_NUM_RE.match(tok):
            return
        has_alpha = any(c.isalpha() for c in tok)
        has_digit = any(c.isdigit() for c in tok)
        if not (has_alpha and has_digit):
            return
        # Reject plain year ranges like "2023-2024" or simple fiscal period tags like "1Q26"/"FY25"
        if re.fullmatch(r"(?:19|20)\d{2}[-/](?:19|20)?\d{2}", tok):
            return
        if _PERIOD_RE.fullmatch(tok):
            return
        # Reject metric quantities like "150mm", "24V", "10kg", "2024Q1"
        if re.fullmatch(
            r"\d+(?:[.,]\d+)?(?:mm|cm|km|m|kg|g|mg|kw|mw|gw|kwh|mwh|gwh|hz|khz|mhz|v|mv|a|ma|w|bar|kpa|mpa|pa|l|ml|s|ms|h|hr|min|db|ppm|gb|mb|kb|tb|bit|bps)",
            tok,
            re.IGNORECASE,
        ):
            return
        canon = canonicalize_code(tok)
        if len(canon) < 3 or canon in seen:
            return
        seen.add(canon)
        out.append(tok)

    def _add(raw: str) -> None:
        for piece in _expand_code_range_or_pair(raw.strip(".,;:()[]{}")):
            _add_single(piece)

    for m in _NORM_RE.finditer(text):
        _add_single(m.group(0))
    for m in _ALNUM_CODE_RE.finditer(text):
        _add(m.group(1))
    return out


def extract_acronyms(text: str) -> list[str]:
    """Extract candidate domain acronyms and hardware registers (excluding stopwords/currencies)."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _ACRONYM_RE.finditer(text):
        acr = m.group(1)
        if acr in _STOP_ACRONYMS or acr in seen:
            continue
        if len(acr) < 2 or len(acr) > 9:
            continue
        seen.add(acr)
        out.append(acr)
    return out


def _matches_acronym_initials(acronym: str, expansion: str) -> bool:
    """Verify that ``expansion`` plausibly spells out ``acronym`` (strict precision filter)."""
    acr = re.sub(r"[^A-Za-z0-9]", "", acronym).upper()
    if len(acr) < 2 or len(acr) > 9:
        return False
    words = [w for w in re.findall(r"[A-Za-zÀ-öø-ÿ0-9]+", expansion) if w]
    if len(words) < 2 or len(words) > max(10, len(acr) * 3):
        return False
    # Check sequential character matching across word initials (allowing stopword skips &
    # 2nd char matches for compact acronyms like "PFN", "EBITDA", "WDTE")
    exp_upper = expansion.upper()
    # First character must appear near the start of expansion
    if acr[0] not in (words[0][0].upper(), exp_upper[0]):
        return False
    initials = "".join(w[0].upper() for w in words)
    # Strategy 1: subsequence of word initials
    pos = 0
    matched_initials = 0
    for ch in acr:
        found = initials.find(ch, pos)
        if found >= 0:
            matched_initials += 1
            pos = found + 1
    if matched_initials == len(acr):
        return True
    # Strategy 2: ordered subsequence in expansion where most hits are word-initial
    pos = 0
    hits = 0
    for ch in acr:
        found = exp_upper.find(ch, pos)
        if found < 0:
            return False
        if found == 0 or not exp_upper[found - 1].isalnum():
            hits += 1
        pos = found + 1
    return hits >= max(2, int(len(acr) * 0.6))


def _extract_matching_expansion(acronym: str, raw_exp: str) -> str | None:
    """Find the tightest trailing phrase in ``raw_exp`` that legitimately expands ``acronym``."""
    acr = re.sub(r"[^A-Za-z0-9]", "", acronym).upper()
    if len(acr) < 2 or len(acr) > 9:
        return None
    cleaned = " ".join(raw_exp.strip(" .,;:-–()[]{}").split())
    if len(cleaned) < 5 or len(cleaned) > 130:
        return None
    # Strip anything before sentence/clause punctuation if the tail matches
    for sep in (". ", "; ", ": ", "\n", " - ", " — "):
        if sep in cleaned:
            cleaned = cleaned.rsplit(sep, 1)[-1].strip()
    words = cleaned.split()
    if len(words) < 2:
        return None
    # Try suffixes starting at any word whose first alphanumeric char matches acr[0]
    first_ch = acr[0]
    best: str | None = None
    for idx in range(len(words) - 1, -1, -1):
        w_clean = re.sub(r"^[^A-Za-zÀ-öø-ÿ0-9]+", "", words[idx])
        if not w_clean or w_clean[0].upper() != first_ch:
            continue
        cand = " ".join(words[idx:])
        if _matches_acronym_initials(acr, cand):
            best = cand
            break
    if best is not None:
        return best
    if _matches_acronym_initials(acr, cleaned):
        return cleaned
    return None


def extract_acronym_aliases(text: str) -> dict[str, list[str]]:
    """Mine ``acronym -> [expansions]`` dictionary directly from document text."""
    aliases: dict[str, list[str]] = {}

    def _register(acr: str, exp: str) -> None:
        a = acr.strip()
        if a in _STOP_ACRONYMS or len(a) < 2 or len(a) > 9:
            return
        matched = _extract_matching_expansion(a, exp)
        if not matched or len(matched) < 5 or len(matched) > 120:
            return
        bucket = aliases.setdefault(a, [])
        if matched not in bucket and all(matched.lower() != prev.lower() for prev in bucket):
            bucket.append(matched)

    for m in _ACR_DEF_PARENS_RE.finditer(text):
        _register(m.group(2), m.group(1))
    for m in _ACR_DEF_REV_RE.finditer(text):
        _register(m.group(1), m.group(2))
    for m in _ACR_DEF_GLOSS_RE.finditer(text):
        _register(m.group(1), m.group(2))
    return aliases


def extract_cross_refs(text: str) -> list[CrossRef]:
    """Extract explicit intra-document pointers (pages, sections, notes, tables, figures)."""
    out: list[CrossRef] = []
    seen: set[tuple[str, str]] = set()
    for kind, pat in _XREF_PATTERNS:
        for m in pat.finditer(text):
            target = m.group(1).strip()
            key = (kind, target.lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(
                CrossRef(
                    ref_kind=kind,
                    target=target,
                    raw_match=m.group(0),
                    char_offset=m.start(),
                )
            )
    return out


def is_exception_or_footnote(text: str) -> bool:
    """Return True if a passage contains derogation, exception, restatement, or footnote cues."""
    stripped = text.strip()
    if not stripped:
        return False
    if _FOOTNOTE_START_RE.match(stripped):
        return True
    return bool(_EXCEPTION_RE.search(stripped))


def extract_entities(text: str, *, max_entities: int = 40) -> list[str]:
    """Extract clean proper-noun phrases and organization/entity names deterministically."""
    clean = PAGE_MARKER_RE.sub(" ", text)
    seen: set[str] = set()
    out: list[str] = []
    skip_single = {
        "Il",
        "La",
        "Le",
        "Lo",
        "Gli",
        "Un",
        "Una",
        "Nel",
        "Nella",
        "Nelle",
        "Del",
        "Della",
        "Delle",
        "Per",
        "Con",
        "Non",
        "Che",
        "Come",
        "Quando",
        "Quale",
        "Quali",
        "Quanto",
        "Dove",
        "Cosa",
        "Sono",
        "The",
        "This",
        "That",
        "These",
        "Those",
        "What",
        "Which",
        "Where",
        "When",
        "How",
        "Who",
        "Why",
        "In",
        "On",
        "At",
        "For",
        "From",
        "With",
        "Under",
        "Between",
        "During",
        "After",
        "Before",
        "According",
        "Based",
        "Total",
        "Table",
        "Figure",
        "Note",
        "Notes",
        "Section",
        "Chapter",
        "Page",
        "Tabella",
        "Figura",
        "Nota",
        "Sezione",
        "Capitolo",
        "Pagina",
        "Grafico",
        "Allegato",
        "Bilancio",
        "Relazione",
        "Annual",
        "Report",
        "Consolidated",
        "Group",
        "Gruppo",
    }
    for m in _ENTITY_RE.finditer(clean):
        ent = " ".join(m.group(1).strip(" .,;:()[]{}").split())
        if len(ent) < 3 or len(ent) > 70:
            continue
        words = ent.split()
        # Drop leading sentence-start question/stop words on multi-word matches
        while len(words) > 1 and words[0] in skip_single:
            words = words[1:]
        ent = " ".join(words)
        if len(words) == 1 and (ent in skip_single or len(ent) < 4 or ent.isupper()):
            continue
        key = ent.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(ent)
        if len(out) >= max_entities:
            break
    return out


def extract_years(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in _YEAR_RE.finditer(text):
        y = m.group(1)
        if y not in seen:
            seen.add(y)
            out.append(y)
    return out


def extract_periods(text: str) -> list[str]:
    """Extract explicit fiscal/quarterly/half-year tags (``1Q26``, ``FY25``, ``2H24``)."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _PERIOD_RE.finditer(text):
        p = " ".join(m.group(1).upper().split())
        key = re.sub(r"\s+", "", p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def extract_numbered_categories(text: str) -> list[str]:
    """Extract numbered taxonomy constraints (e.g. ``Scope 3``, ``Category 15``, ``Tier 1``)."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _NUMBERED_CAT_RE.finditer(text):
        val = " ".join(m.group(1).split())
        key = re.sub(r"[^a-z0-9]+", "", val.lower())
        if key not in seen:
            seen.add(key)
            out.append(val)
    return out


def tokenize_terms(text: str) -> list[str]:
    """Unicode-aware alphanumeric word tokenizer (preserving IT/EN accented chars)."""
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def estimate_tokens(text: str) -> int:
    """Fast model-agnostic token count estimate (~1.3x words / chars/3.8)."""
    if not text:
        return 0
    return max(1, int(round(max(len(text) / 3.8, len(text.split()) * 1.28))))


def detect_language(text: str) -> str:
    """Lightweight deterministic IT vs EN detector for query/document routing."""
    toks = set(tokenize_terms(text))
    it_cues = {
        "quale",
        "quali",
        "quanto",
        "quanti",
        "quante",
        "come",
        "dove",
        "secondo",
        "della",
        "delle",
        "degli",
        "dello",
        "nella",
        "nelle",
        "nel",
        "esercizio",
        "bilancio",
        "tabella",
        "grafico",
        "codice",
        "soglia",
        "rispetto",
        "sono",
        "viene",
        "previsto",
        "prevista",
        "indica",
        "riportato",
        "valore",
        "percentuale",
        "milioni",
        "anno",
    }
    en_cues = {
        "what",
        "which",
        "how",
        "where",
        "when",
        "does",
        "did",
        "the",
        "between",
        "under",
        "according",
        "report",
        "table",
        "chart",
        "figure",
        "code",
        "threshold",
        "value",
        "million",
        "percent",
        "fiscal",
        "year",
        "total",
        "stated",
        "maximum",
        "minimum",
        "standard",
    }
    it_score = len(toks & it_cues)
    en_score = len(toks & en_cues)
    if it_score > en_score:
        return "it"
    if en_score > it_score:
        return "en"
    # Accent tiebreaker
    if any(ch in text for ch in "àèéìòù"):
        return "it"
    return "en"
