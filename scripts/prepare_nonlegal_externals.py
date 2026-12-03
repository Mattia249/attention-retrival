"""Prepare 5 diverse, non-legal long-document external benchmarks with verified exact gold char spans.

Outputs standard ``data/esterno-preparato/<source>/`` layout (``estratti/<doc_id>/text.txt`` +
``domande.jsonl`` + ``riepilogo.json``) compatible with ``scripts/eval_colbert_externals.py``,
``scripts/eval_phase_a_externals.py``, and ``scripts/eval_rag_sota_externals.py``:

  1. ``covid_qa``     (Biomedical / Clinical full-text PMC papers, deepset/covid_qa_deepset)
  2. ``techqa``       (IT Technical Support & Engineering manuals, nvidia/TechQA-RAG-Eval)
  3. ``repliqa``      (Multi-domain zero-contamination reports, 17 topics, ServiceNow/repliqa)
  4. ``tydiqa_en``    (Long encyclopedic full Wikipedia articles, English, TyDi QA primary val)
  5. ``tydiqa_multi`` (Multilingual long full articles: Finnish + Russian + Indonesian, TyDi QA val)

Performs exact character-span verification + decontamination check against training queries.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
PREP_ROOT = ROOT / "data" / "esterno-preparato"
TRAIN_DISTILL = ROOT / "data" / "training_colbert" / "mix_definitivo_distill.jsonl"

_WS_RE = re.compile(r"\s+")


def _doc_hash(prefix: str, key: str) -> str:
    return hashlib.sha1(f"{prefix}:{key}".encode("utf-8")).hexdigest()[:16]


def _norm_q(q: str) -> str:
    return _WS_RE.sub(" ", q.strip().lower())


def _load_train_query_hashes() -> set[str]:
    hashes: set[str] = set()
    if TRAIN_DISTILL.is_file():
        with TRAIN_DISTILL.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("query") or r.get("question") or ""
                if q:
                    hashes.add(_norm_q(q))
    return hashes


def _find_span_fuzzy_ws(doc_text: str, needle: str, hint_start: int | None = None) -> tuple[int, int] | None:
    """Locate ``needle`` verbatim or whitespace-normalized inside ``doc_text``."""
    needle_s = needle.strip()
    if not needle_s:
        return None
    if hint_start is not None and 0 <= hint_start < len(doc_text):
        if doc_text[hint_start : hint_start + len(needle_s)] == needle_s:
            return (hint_start, hint_start + len(needle_s))
    pos = doc_text.find(needle_s)
    if pos >= 0:
        return (pos, pos + len(needle_s))

    # Whitespace-collapsed regex match (exact words, flexible spaces/newlines)
    parts = [re.escape(p) for p in needle_s.split() if p]
    if not parts:
        return None
    pat = r"\s+".join(parts)
    m = re.search(pat, doc_text)
    if m is not None:
        return (m.start(), m.end())
    m = re.search(pat, doc_text, flags=re.IGNORECASE)
    if m is not None:
        return (m.start(), m.end())
    return None


def _write_prepared(
    source: str,
    docs: dict[str, str],
    rows: list[dict[str, Any]],
    *,
    train_q_set: set[str],
    meta: dict[str, Any],
) -> dict[str, Any]:
    out_dir = PREP_ROOT / source
    extracted_dir = out_dir / "estratti"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    # Filter out any query colliding with training set
    kept: list[dict[str, Any]] = []
    dropped_train = 0
    for r in rows:
        if _norm_q(r["question"]) in train_q_set:
            dropped_train += 1
            continue
        # Verify span bounds
        txt = docs[r["doc_id"]]
        valid_spans = []
        for a, b in r["evidence_spans"]:
            a_i, b_i = int(a), int(b)
            if 0 <= a_i < b_i <= len(txt):
                valid_spans.append([a_i, b_i])
        if not valid_spans:
            continue
        r["evidence_spans"] = valid_spans
        kept.append(r)

    # Write ALL corpus docs (including distractors if present)
    for did, txt in docs.items():
        ddir = extracted_dir / did
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "text.txt").write_text(txt, encoding="utf-8")

    # Write domande.jsonl in exact schema expected by scripts/eval_colbert_externals.py
    with (out_dir / "domande.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            lang = r.get("meta", {}).get("language", "en") if isinstance(r.get("meta"), dict) else "en"
            rec = {
                "qid": r["qid"],
                "doc_id": r["doc_id"],
                "type": source,
                "lingua": lang,
                "question": r["question"],
                "answer_char_spans": [[int(a), int(b)] for a, b in r["evidence_spans"]],
                "split": "esterno",
            }
            if "meta" in r:
                rec["meta"] = r["meta"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    doc_lens = [len(t) for t in docs.values()]
    span_lens = [r["evidence_spans"][0][1] - r["evidence_spans"][0][0] for r in kept]
    q_docs = len({r["doc_id"] for r in kept})
    summary = {
        "source": source,
        "n_docs": len(docs),
        "n_docs_with_q": q_docs,
        "n_queries": len(kept),
        "dropped_train_overlap": dropped_train,
        "doc_chars_median": round(float(np.median(doc_lens)), 1),
        "doc_chars_p90": round(float(np.percentile(doc_lens, 90)), 1),
        "doc_chars_max": int(max(doc_lens)),
        "total_chars": int(sum(doc_lens)),
        "span_chars_median": round(float(np.median(span_lens)), 1) if span_lens else 0.0,
        **meta,
    }
    (out_dir / "riepilogo.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{source:12s}] docs={summary['n_docs']:4d} (with_q={q_docs:4d}) | q={summary['n_queries']:4d} "
        f"(train_drop={dropped_train}) | doc_chars med={summary['doc_chars_median']:,.0f} "
        f"p90={summary['doc_chars_p90']:,.0f} max={summary['doc_chars_max']:,} | span_med={summary['span_chars_median']:.0f}ch",
        flush=True,
    )
    return summary


def prepare_covid_qa(train_q_set: set[str]) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("deepset/covid_qa_deepset", split="train")
    docs: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for r in ds:
        did = _doc_hash("covid_qa", str(r["document_id"]))
        txt = r["context"]
        docs[did] = txt
        if r["is_impossible"] or not r["answers"]["text"]:
            continue
        ans = r["answers"]["text"][0]
        st = int(r["answers"]["answer_start"][0])
        sp = _find_span_fuzzy_ws(txt, ans, hint_start=st)
        if sp is None:
            continue
        rows.append(
            {
                "qid": f"covidqa-{r['id']}",
                "doc_id": did,
                "question": r["question"].strip(),
                "evidence_spans": [sp],
            }
        )
    return _write_prepared(
        "covid_qa",
        docs,
        rows,
        train_q_set=train_q_set,
        meta={"domain": "biomedical_clinical", "hf_repo": "deepset/covid_qa_deepset"},
    )


def prepare_techqa(train_q_set: set[str]) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("nvidia/TechQA-RAG-Eval", split="train")
    docs: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for r in ds:
        ctxs = r["contexts"] or []
        for c in ctxs:
            did = _doc_hash("techqa", c["filename"])
            if did not in docs or len(c["text"]) > len(docs[did]):
                docs[did] = c["text"]
        if r["is_impossible"] or not (r["answer"] or "").strip():
            continue
        ans = r["answer"].strip()
        found = None
        for c in ctxs:
            did = _doc_hash("techqa", c["filename"])
            sp = _find_span_fuzzy_ws(docs[did], ans)
            if sp is not None:
                found = (did, sp)
                break
        if found is None:
            continue
        rows.append(
            {
                "qid": f"techqa-{r['id']}",
                "doc_id": found[0],
                "question": r["question"].strip(),
                "evidence_spans": [found[1]],
            }
        )
    return _write_prepared(
        "techqa",
        docs,
        rows,
        train_q_set=train_q_set,
        meta={"domain": "it_technical_support", "hf_repo": "nvidia/TechQA-RAG-Eval"},
    )


def prepare_repliqa(train_q_set: set[str], *, n_docs_target: int = 500, seed: int = 0) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("ServiceNow/repliqa", split="repliqa_0")
    doc_texts: dict[str, str] = {}
    doc_topic: dict[str, str] = {}
    doc_rows: dict[str, list[dict[str, Any]]] = {}

    for r in ds:
        raw_did = str(r["document_id"])
        did = _doc_hash("repliqa", raw_did)
        txt = r["document_extracted"]
        if did not in doc_texts:
            doc_texts[did] = txt
            doc_topic[did] = str(r["document_topic"])
        la = (r["long_answer"] or "").strip()
        if not la or la.upper() == "NA":
            continue
        sp = _find_span_fuzzy_ws(txt, la)
        if sp is None:
            continue
        doc_rows.setdefault(did, []).append(
            {
                "qid": f"repliqa-{r['question_id']}",
                "doc_id": did,
                "question": r["question"].strip(),
                "evidence_spans": [sp],
                "meta": {"topic": doc_topic[did]},
            }
        )

    # Stratified deterministic sample of n_docs_target documents across all 17 topics
    by_topic: dict[str, list[str]] = {}
    for did in sorted(doc_rows.keys()):
        by_topic.setdefault(doc_topic[did], []).append(did)
    rng = np.random.default_rng(seed)
    chosen_docs: list[str] = []
    topics = sorted(by_topic.keys())
    per_topic = max(1, n_docs_target // len(topics))
    leftovers: list[str] = []
    for tp in topics:
        arr = list(by_topic[tp])
        rng.shuffle(arr)
        chosen_docs.extend(arr[:per_topic])
        leftovers.extend(arr[per_topic:])
    if len(chosen_docs) < n_docs_target and leftovers:
        rng.shuffle(leftovers)
        chosen_docs.extend(leftovers[: n_docs_target - len(chosen_docs)])

    chosen_set = set(chosen_docs[:n_docs_target])
    docs_sel = {d: doc_texts[d] for d in sorted(chosen_set)}
    rows_sel = [row for d in sorted(chosen_set) for row in doc_rows[d]]
    return _write_prepared(
        "repliqa",
        docs_sel,
        rows_sel,
        train_q_set=train_q_set,
        meta={
            "domain": "multi_domain_zero_contamination_17_topics",
            "hf_repo": "ServiceNow/repliqa (repliqa_0)",
            "sampling": f"stratified {n_docs_target} docs across {len(topics)} topics, seed={seed}",
        },
    )


def _utf8_byte_span_to_char_span(text: str, b_start: int, b_end: int) -> tuple[int, int] | None:
    raw = text.encode("utf-8")
    if not (0 <= b_start < b_end <= len(raw)):
        return None
    c_start = len(raw[:b_start].decode("utf-8", errors="ignore"))
    c_end = len(raw[:b_end].decode("utf-8", errors="ignore"))
    if 0 <= c_start < c_end <= len(text):
        return (c_start, c_end)
    return None


def _extract_tydiqa_rows(ds, target_langs: set[str], prefix: str) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], dict[str, str]]:
    docs: dict[str, str] = {}
    doc_lang: dict[str, str] = {}
    by_doc: dict[str, list[dict[str, Any]]] = {}
    q_counter = 0
    for r in ds:
        lang = str(r["language"])
        if lang not in target_langs:
            continue
        ann = r["annotations"]
        cands = r["passage_answer_candidates"]
        p_idxs = [int(x) for x in ann["passage_answer_candidate_index"] if int(x) >= 0]
        if not p_idxs:
            continue
        # Majority-vote or first annotated gold passage candidate
        best_p = Counter(p_idxs).most_common(1)[0][0]
        bs_list = cands["plaintext_start_byte"]
        be_list = cands["plaintext_end_byte"]
        if best_p >= len(bs_list):
            continue
        txt = r["document_plaintext"]
        title = (r["document_title"] or "").strip()
        # Prepend document title cleanly ONLY if not already present at start, matching real article text
        if title and not txt.lstrip().startswith(title):
            prefix_str = f"{title}\n\n"
            full_txt = prefix_str + txt
            off_shift = len(prefix_str)
        else:
            full_txt = txt
            off_shift = 0
        sp = _utf8_byte_span_to_char_span(txt, int(bs_list[best_p]), int(be_list[best_p]))
        if sp is None:
            continue
        did = _doc_hash(prefix, f"{lang}:{r['document_url']}")
        docs[did] = full_txt
        doc_lang[did] = lang
        q_counter += 1
        by_doc.setdefault(did, []).append(
            {
                "qid": f"{prefix}-{lang}-{q_counter}",
                "doc_id": did,
                "question": r["question_text"].strip(),
                "evidence_spans": [(sp[0] + off_shift, sp[1] + off_shift)],
                "meta": {"language": lang, "title": title},
            }
        )
    return docs, by_doc, doc_lang


def prepare_tydiqa(train_q_set: set[str], *, seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    from datasets import load_dataset
    from huggingface_hub import list_repo_files

    files = [
        f
        for f in list_repo_files("google-research-datasets/tydiqa", repo_type="dataset")
        if "primary_task/validation" in f
    ]
    ds = load_dataset(
        "parquet",
        data_files=[f"hf://datasets/google-research-datasets/tydiqa/{f}" for f in files],
        split="train",
    )

    # 1. tydiqa_en: ALL English answerable long Wikipedia articles (673 docs, ~747 queries)
    en_docs, en_by_doc, _ = _extract_tydiqa_rows(ds, {"english"}, "tydiqa_en")
    en_rows = [row for d in sorted(en_by_doc.keys()) for row in en_by_doc[d]]
    s_en = _write_prepared(
        "tydiqa_en",
        en_docs,
        en_rows,
        train_q_set=train_q_set,
        meta={
            "domain": "encyclopedic_long_articles_en",
            "hf_repo": "google-research-datasets/tydiqa (primary_task/validation, english)",
        },
    )

    # 2. tydiqa_multi: Balanced 450 long non-English articles (150 Finnish + 150 Russian + 150 Indonesian)
    multi_langs = {"finnish", "russian", "indonesian"}
    m_docs, m_by_doc, m_doc_lang = _extract_tydiqa_rows(ds, multi_langs, "tydiqa_multi")
    rng = np.random.default_rng(seed)
    chosen_m: list[str] = []
    for lang in sorted(multi_langs):
        lang_docs = sorted(d for d in m_by_doc.keys() if m_doc_lang[d] == lang)
        rng.shuffle(lang_docs)
        chosen_m.extend(lang_docs[:150])
    chosen_set = set(chosen_m)
    m_docs_sel = {d: m_docs[d] for d in sorted(chosen_set)}
    m_rows_sel = [row for d in sorted(chosen_set) for row in m_by_doc[d]]
    s_multi = _write_prepared(
        "tydiqa_multi",
        m_docs_sel,
        m_rows_sel,
        train_q_set=train_q_set,
        meta={
            "domain": "multilingual_long_articles_fi_ru_id",
            "hf_repo": "google-research-datasets/tydiqa (primary_task/validation, fi+ru+id)",
            "sampling": f"150 docs per language (450 total), seed={seed}",
        },
    )
    return s_en, s_multi


def main() -> int:
    print("[prep] Loading training query set for decontamination audit...", flush=True)
    train_q_set = _load_train_query_hashes()
    print(f"[prep] Loaded {len(train_q_set):,} unique training query hashes", flush=True)

    summaries = {}
    summaries["covid_qa"] = prepare_covid_qa(train_q_set)
    summaries["techqa"] = prepare_techqa(train_q_set)
    summaries["repliqa"] = prepare_repliqa(train_q_set, n_docs_target=500, seed=0)
    summaries["tydiqa_en"], summaries["tydiqa_multi"] = prepare_tydiqa(train_q_set, seed=0)

    out_p = PREP_ROOT / "nonlegali_manifest.json"
    out_p.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\n[prep] Saved non-legal manifest to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
