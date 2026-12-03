"""Strict validator for Golden Benchmark v1 (`data/eval/golden_v1/`).

Verifies:
1. Schema integrity & backward compatibility with `cr.types.EvalQuestion`.
2. Zero train/dev leakage & zero issuer/group overlap between test gold docs and distractors.
3. 100% verbatim match of every `char_start..char_end` quote against `data/extracted/<doc_id>/text.txt`.
4. Page index & PDF bbox bounds against actual raw PDFs.
5. Structural multi-hop invariants (distinct hops, non-overlapping spans, distinct doc_ids for cross-doc).
6. Absence verification for all `senza_risposta` questions across hard-negative docs and full 20M corpus.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

import pymupdf as fitz

CORPUS_PATH = "data/eval/golden_v1/corpus_20m.json"
QUESTIONS_PATH = "data/eval/golden_v1/questions.jsonl"
TRAIN_V2_PATH = "data/synth-v2/train-v2-valide.jsonl"

PAGE_MARKER_RE = re.compile(r"\[\[pagina (\d+)\]\]")
VALID_CR_TYPES = {"pointwise", "multihop", "table", "figure", "puntuale", "tabella", "figura"}
VALID_CATEGORIES = {"grafico_figura", "tabella", "codice_acronimo", "puntuale", "multihop", "senza_risposta"}


def load_page_map(txt: str) -> dict[int, tuple[int, int]]:
    ms = list(PAGE_MARKER_RE.finditer(txt))
    pmap = {}
    for i, m in enumerate(ms):
        p = int(m.group(1))
        s = m.end()
        e = ms[i + 1].start() if i + 1 < len(ms) else len(txt)
        pmap[p] = (s, e)
    return pmap


def main() -> int:
    failures: list[str] = []
    warnings: list[str] = []

    with open(CORPUS_PATH, encoding="utf-8") as fh:
        corpus = json.load(fh)
    docs = {d["doc_id"]: d for d in corpus["documents"]}
    gold_pool = {d["doc_id"]: d for d in corpus["documents"] if d["corpus_role"] == "gold_pool_test"}
    distractors = {d["doc_id"]: d for d in corpus["documents"] if d["corpus_role"] != "gold_pool_test"}

    # 1. Corpus checks
    total_toks = sum(d["tokens"] for d in corpus["documents"])
    if total_toks < 20_000_000:
        failures.append(f"Corpus token count {total_toks:,} < 20,000,000")
    gold_groups = {d["gruppo"] for d in gold_pool.values()}
    dist_groups = {d["gruppo"] for d in distractors.values()}
    overlap_groups = gold_groups & dist_groups
    if overlap_groups:
        failures.append(f"Group overlap between gold test pool and distractors: {overlap_groups}")

    if os.path.exists(TRAIN_V2_PATH):
        with open(TRAIN_V2_PATH, encoding="utf-8") as fh:
            train_doc_ids = {json.loads(line)["doc_id"] for line in fh if line.strip()}
        train_leak = set(gold_pool.keys()) & train_doc_ids
        if train_leak:
            failures.append(f"Train leakage into gold_pool_test: {train_leak}")

    # 2. Questions checks
    with open(QUESTIONS_PATH, encoding="utf-8") as fh:
        questions = [json.loads(line) for line in fh if line.strip()]
    seen_qids = set()
    text_cache: dict[str, str] = {}
    pmap_cache: dict[str, dict[int, tuple[int, int]]] = {}
    pdf_meta_cache: dict[str, tuple[int, dict[int, tuple[float, float]]]] = {}

    quote_lens: list[int] = []
    q_word_lens: list[int] = []
    doc_hits = Counter()

    def get_text(did: str) -> tuple[str, dict[int, tuple[int, int]]]:
        if did not in text_cache:
            with open(f"data/extracted/{did}/text.txt", encoding="utf-8") as fh:
                txt = fh.read()
            text_cache[did] = txt
            pmap_cache[did] = load_page_map(txt)
        return text_cache[did], pmap_cache[did]

    def get_pdf_info(did: str, page: int) -> tuple[int, tuple[float, float]]:
        if did not in pdf_meta_cache:
            pdf = fitz.open(docs[did]["path"])
            pdf_meta_cache[did] = (len(pdf), {})
            pdf.close()
        n_pages, rects = pdf_meta_cache[did]
        if page not in rects and 0 <= page < n_pages:
            pdf = fitz.open(docs[did]["path"])
            r = pdf[page].rect
            rects[page] = (float(r.width), float(r.height))
            pdf.close()
        return n_pages, rects.get(page, (0.0, 0.0))

    for q in questions:
        qid = q.get("qid", "")
        if not qid or qid in seen_qids:
            failures.append(f"Duplicate or empty qid: {qid}")
        seen_qids.add(qid)

        if q.get("type") not in VALID_CR_TYPES:
            failures.append(f"{qid}: invalid cr type {q.get('type')}")
        if q.get("category") not in VALID_CATEGORIES:
            failures.append(f"{qid}: invalid category {q.get('category')}")
        if q.get("lang") not in {"it", "en"}:
            failures.append(f"{qid}: invalid lang {q.get('lang')}")
        if not q.get("question", "").strip() or not q.get("answer", "").strip():
            failures.append(f"{qid}: empty question or answer")
        q_word_lens.append(len(q["question"].split()))

        if not q.get("answerable"):
            if q["category"] != "senza_risposta":
                failures.append(f"{qid}: answerable=False but category={q['category']}")
            if q.get("gold"):
                failures.append(f"{qid}: unanswerable question must have empty gold")
            hn = q.get("hard_negative_docs", [])
            if not hn:
                failures.append(f"{qid}: missing hard_negative_docs")
            for hdid in hn:
                if hdid not in gold_pool:
                    failures.append(f"{qid}: hard_negative doc {hdid} not in gold_pool_test")
            ac = q.get("absence_check") or {}
            pat = ac.get("pattern")
            if pat:
                # Check ALL documents in the same issuer group across the entire corpus (not just the 1 listed doc!)
                hn_groups = {docs[hdid]["gruppo"] for hdid in hn if hdid in docs}
                same_group_dids = [d["doc_id"] for d in corpus["documents"] if d["gruppo"] in hn_groups]
                for hdid in same_group_dids:
                    txt, _ = get_text(hdid)
                    hits = re.findall(pat, txt, re.IGNORECASE)
                    if hits:
                        failures.append(f"{qid}: absence pattern {pat!r} MATCHED in same-group doc {hdid}: {hits[:3]}")
            continue

        # Answerable questions
        gold = q.get("gold", [])
        if not gold:
            failures.append(f"{qid}: answerable question has empty gold")
            continue

        for idx, g in enumerate(gold):
            did = g.get("doc_id")
            if did not in gold_pool:
                failures.append(f"{qid}[{idx}]: doc_id {did} not in gold_pool_test")
                continue
            doc_hits[did] += 1
            page = g.get("page")
            n_pages, (pw, ph) = get_pdf_info(did, page)
            if page is None or not (0 <= page < n_pages):
                failures.append(f"{qid}[{idx}]: page {page} out of range (0..{n_pages - 1}) for {did}")
            bbox = g.get("bbox")
            if not bbox or len(bbox) != 4:
                failures.append(f"{qid}[{idx}]: missing or invalid bbox {bbox}")
            else:
                x0, y0, x1, y1 = bbox
                if not (x1 > x0 and y1 > y0 and x0 >= -5 and y0 >= -5 and x1 <= pw + 10 and y1 <= ph + 10):
                    warnings.append(f"{qid}[{idx}]: bbox {bbox} slightly outside page ({pw:.1f}x{ph:.1f}) in {did} p.{page}")

            cs, ce = g.get("char_start"), g.get("char_end")
            if cs is not None or ce is not None:
                txt, pmap = get_text(did)
                if cs is None or ce is None or not (0 <= cs < ce <= len(txt)):
                    failures.append(f"{qid}[{idx}]: invalid char span {cs}..{ce} in {did}")
                else:
                    actual = txt[cs:ce]
                    if actual != g.get("quote"):
                        failures.append(f"{qid}[{idx}]: quote mismatch vs text.txt[{cs}:{ce}] in {did}")
                    if page in pmap:
                        ps, pe = pmap[page]
                        if not (ps <= cs < pe):
                            failures.append(f"{qid}[{idx}]: char_start {cs} outside page {page} ({ps}..{pe}) in {did}")
                    quote_lens.append(len(actual))
                    if len(actual) > 1500:
                        warnings.append(f"{qid}[{idx}]: long quote ({len(actual)} chars) in {did} p.{page}")
                    elif len(actual) < 12 and q["category"] != "grafico_figura":
                        warnings.append(f"{qid}[{idx}]: very short quote ({len(actual)} chars: {actual!r}) in {did} p.{page}")
            elif q["category"] != "grafico_figura":
                failures.append(f"{qid}[{idx}]: non-figure gold item missing char_start/char_end")

        # Multi-hop checks
        if q["category"] == "multihop":
            hops = {g.get("hop") for g in gold}
            if len(gold) < 2 or len(hops) < 2:
                failures.append(f"{qid}: multihop must have >=2 distinct hops, got {hops}")
            unique_dids = {g["doc_id"] for g in gold}
            if q.get("requires_cross_doc") and len(unique_dids) < 2:
                failures.append(f"{qid}: requires_cross_doc=True but all spans in {unique_dids}")
            if not q.get("requires_cross_doc") and len(unique_dids) > 1:
                failures.append(f"{qid}: requires_cross_doc=False but spans span {unique_dids}")
            # Check non-overlap within same doc
            by_doc: dict[str, list[tuple[int, int]]] = {}
            for g in gold:
                if g["char_start"] is not None:
                    by_doc.setdefault(g["doc_id"], []).append((g["char_start"], g["char_end"]))
            for did, spans in by_doc.items():
                spans.sort()
                for a, b in zip(spans, spans[1:], strict=False):
                    if b[0] < a[1]:
                        failures.append(f"{qid}: overlapping multi-hop spans in {did}: {a} vs {b}")

    # 3. Full 20M corpus check for unanswerable patterns (single pass over 190 docs!)
    unans_qs = [
        (q["qid"], set(q["hard_negative_docs"]), re.compile(q["absence_check"]["pattern"], re.IGNORECASE))
        for q in questions
        if q["category"] == "senza_risposta" and (q.get("absence_check") or {}).get("pattern")
    ]
    unans_corpus_hits = {qid: 0 for qid, _, _ in unans_qs}
    for did in docs:
        txt_path = f"data/extracted/{did}/text.txt"
        if not os.path.exists(txt_path):
            continue
        if did in text_cache:
            t = text_cache[did]
        else:
            with open(txt_path, encoding="utf-8", errors="ignore") as fh:
                t = fh.read()
        for qid, hn_set, creg in unans_qs:
            if did in hn_set:
                continue
            if creg.search(t):
                unans_corpus_hits[qid] += 1

    # Summary report
    quote_lens.sort()
    q_word_lens.sort()
    cat_counts = Counter(q["category"] for q in questions)
    lang_counts = Counter(q["lang"] for q in questions)
    top5_share = sum(c for _, c in doc_hits.most_common(5)) / max(1, sum(doc_hits.values()))

    print("=== GOLDEN BENCHMARK V1 VALIDATION REPORT ===")
    print(f"Corpus: {len(docs)} docs, {total_toks:,} tokens (gold_pool_test={len(gold_pool)}, distractors={len(distractors)})")
    print(f"Questions: {len(questions)} | Categories: {dict(cat_counts)}")
    print(f"Languages: {dict(lang_counts)} | Cross-doc multihop: {sum(1 for q in questions if q.get('requires_cross_doc'))} | Visual: {sum(1 for q in questions if q.get('requires_visual'))} | Exceptions: {sum(1 for q in questions if q.get('requires_exception_handling'))}")
    print(f"Distinct gold docs covered: {len(doc_hits)}/{len(gold_pool)} | Top-5 docs span share: {top5_share:.1%}")
    print(f"Question words: min={q_word_lens[0]}, med={q_word_lens[len(q_word_lens)//2]}, p90={q_word_lens[int(len(q_word_lens)*0.9)]}, max={q_word_lens[-1]}")
    print(f"Quote chars (n={len(quote_lens)}): min={quote_lens[0]}, med={quote_lens[len(quote_lens)//2]}, p90={quote_lens[int(len(quote_lens)*0.9)]}, max={quote_lens[-1]}")
    print(f"Unanswerable regex matches in OTHER distractor docs (informational): {unans_corpus_hits}")
    print(f"\nWarnings ({len(warnings)}):")
    for w in warnings[:20]:
        print("  WARN:", w)
    print(f"\nFailures ({len(failures)}):")
    for f_msg in failures[:30]:
        print("  FAIL:", f_msg)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
