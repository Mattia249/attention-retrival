#!/usr/bin/env python
"""Train ``HyperDecisionModel`` (sub-2ms CPU GBDT ranker + Hop-2 policy + abstention head).

Strict evaluation hygiene:
  - Uses ONLY the 51 ``distractor_dev`` documents from ``data/eval/golden_v1/corpus_20m.json``.
  - Asserts ZERO overlap with the 53 held-out ``gold_pool_test`` documents.
  - Collects online Stage-1 + Hop-2 candidate features directly from ``index/hyper_golden_20m``
    (zero train/serve skew, full 20.26M-token distractor difficulty!).
  - Evaluates both heads with 5-fold ``GroupKFold`` grouped by issuer (``gruppo``) so the
    abstention head is trained purely on out-of-fold ranker probabilities.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.hyper import (  # noqa: E402
    EngineConfig,
    HyperDecisionModel,
    HyperRetrievalEngine,
    LexicalHeuristicVerifier,
)
from cr.hyper.decision_model import (  # noqa: E402
    CANDIDATE_FEATURE_NAMES,
    QUERY_ABSTENTION_FEATURE_NAMES,
    audit_facets_for_abstention,
    extract_query_abstention_features,
)
from cr.hyper.text_clean import extract_codes, extract_years  # noqa: E402


def _overlap_frac(a0: int, a1: int, b0: int, b1: int) -> float:
    if a0 < 0 or b0 < 0 or a1 <= a0 or b1 <= b0:
        return 0.0
    inter = max(0, min(a1, b1) - max(a0, b0))
    return inter / float(max(1, a1 - a0))


def _unit_is_gold(unit: Any, target_doc_id: str, gold_spans: list[tuple[int, int]]) -> bool:
    if unit.doc_id != target_doc_id:
        return False
    if unit.char_start < 0 or unit.char_end <= unit.char_start:
        return False
    for gs, ge in gold_spans:
        if _overlap_frac(gs, ge, unit.char_start, unit.char_end) >= 0.45:
            return True
        if _overlap_frac(unit.char_start, unit.char_end, gs, ge) >= 0.65:
            return True
    return False


def _stratified_sample(
    rows: list[dict[str, Any]], limit: int, rng: random.Random
) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return list(rows)
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_doc[str(r["doc_id"])].append(r)
    for lst in by_doc.values():
        rng.shuffle(lst)
    out: list[dict[str, Any]] = []
    docs = sorted(by_doc.keys())
    rng.shuffle(docs)
    while len(out) < limit:
        progressed = False
        for d in docs:
            if by_doc[d]:
                out.append(by_doc[d].pop())
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
    return out


def _anchor_if_needed(question: str, issuer: str, lang: str, force_anchor: bool) -> str:
    if not force_anchor or not issuer or issuer.lower() in question.lower():
        return question
    if lang == "it":
        return f"Nel documento di {issuer}, {question[0].lower()}{question[1:]}"
    return f"In {issuer}'s report, {question[0].lower()}{question[1:]}"


def _mutate_code_token(code: str) -> str | None:
    """Flip one digit inside an alphanumeric code to create a realistic nonexistent variant."""
    digits = [i for i, ch in enumerate(code) if ch.isdigit()]
    if not digits:
        return None
    pos = digits[len(digits) // 2]
    old_d = int(code[pos])
    new_d = (old_d + 7) % 10
    if new_d == old_d:
        new_d = (old_d + 3) % 10
    return code[:pos] + str(new_d) + code[pos + 1 :]


def _build_dev_queries(
    dev_docs: dict[str, dict[str, Any]],
    test_docs: set[str],
    *,
    max_answerable: int,
    max_unanswerable: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    p2r1_path = ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"
    p4_path = ROOT / "data/synth-v2/dev-p4-luna-dev1/dev-p4-luna-dev1.jsonl"
    s1_path = ROOT / "data/synth-v2/dev-p4-luna-dev1/dev1-valide-singolo-salto.jsonl"

    p2_rows = [json.loads(line) for line in p2r1_path.open(encoding="utf-8") if line.strip()]
    p2_rows = [r for r in p2_rows if r.get("doc_id") in dev_docs]

    # Partition p2r1 into code-bearing, table, and punctual self-contained multi-doc queries
    p2_code = [r for r in p2_rows if extract_codes(r.get("question", ""))]
    code_qids = {r["qid"] for r in p2_code}
    p2_tbl = [r for r in p2_rows if r.get("type") == "tabella" and r["qid"] not in code_qids]
    p2_pnt = [r for r in p2_rows if r.get("type") == "puntuale" and r["qid"] not in code_qids]

    n_code = min(len(p2_code), max(30, int(max_answerable * 0.24)))
    n_tbl = min(len(p2_tbl), max(40, int(max_answerable * 0.28)))
    n_pnt = min(len(p2_pnt), max(50, int(max_answerable * 0.30)))

    chosen: list[dict[str, Any]] = []
    seen_qids: set[str] = set()

    def _add_ans(r: dict[str, Any], q_text: str, cat_tag: str) -> None:
        did = str(r["doc_id"])
        assert did in dev_docs and did not in test_docs, f"LEAKAGE DETECTED: {did}"
        qid = str(r["qid"])
        if qid in seen_qids:
            return
        spans: list[tuple[int, int]] = []
        for key in ("answer_char_spans", "hop_spans"):
            for sp in r.get(key) or []:
                if isinstance(sp, list | tuple) and len(sp) == 2 and int(sp[1]) > int(sp[0]):
                    spans.append((int(sp[0]), int(sp[1])))
        if not spans:
            return
        seen_qids.add(qid)
        chosen.append(
            {
                "qid": qid,
                "doc_id": did,
                "group": str(dev_docs[did].get("gruppo", did)),
                "category": cat_tag,
                "question": q_text,
                "gold_spans": spans,
                "answerable": True,
            }
        )

    for r in _stratified_sample(p2_code, n_code, rng):
        _add_ans(r, str(r["question"]), "code")
    for r in _stratified_sample(p2_tbl, n_tbl, rng):
        _add_ans(r, str(r["question"]), "tabella")
    for r in _stratified_sample(p2_pnt, n_pnt, rng):
        _add_ans(r, str(r["question"]), "puntuale")

    # Add ALL 44 multihop2 queries from dev-p4-luna-dev1 (half anchored to issuer, half open)
    if p4_path.is_file():
        p4_rows = [json.loads(line) for line in p4_path.open(encoding="utf-8") if line.strip()]
        mh_rows = [
            r for r in p4_rows if r.get("type") == "multihop2" and r.get("doc_id") in dev_docs
        ]
        for idx, r in enumerate(mh_rows):
            dmeta = dev_docs[str(r["doc_id"])]
            q_txt = _anchor_if_needed(
                str(r["question"]),
                str(dmeta.get("emittente", "")),
                str(r.get("lingua", "it")),
                force_anchor=(idx % 2 == 0),
            )
            _add_ans(r, q_txt, "multihop")

    # Fill any remaining slots with diverse dev1-singolo-salto queries
    if s1_path.is_file() and len(chosen) < max_answerable:
        s1_rows = [json.loads(line) for line in s1_path.open(encoding="utf-8") if line.strip()]
        s1_rows = [r for r in s1_rows if r.get("doc_id") in dev_docs and r["qid"] not in seen_qids]
        rem = max_answerable - len(chosen)
        for idx, r in enumerate(_stratified_sample(s1_rows, rem, rng)):
            dmeta = dev_docs[str(r["doc_id"])]
            q_txt = _anchor_if_needed(
                str(r["question"]),
                str(dmeta.get("emittente", "")),
                str(r.get("lingua", "it")),
                force_anchor=(idx % 2 == 0),
            )
            _add_ans(r, q_txt, str(r.get("type", "puntuale")))

    # ------------------------------------------------------------------
    # Build synthetic hard-negative unanswerables STRICTLY from dev docs
    # ------------------------------------------------------------------
    unans: list[dict[str, Any]] = []
    seen_u_text: set[str] = set()

    def _add_unans(qid: str, did: str, q_text: str, trap_kind: str) -> None:
        assert did in dev_docs and did not in test_docs, f"LEAKAGE DETECTED: {did}"
        qt = q_text.strip()
        if not qt or qt in seen_u_text:
            return
        seen_u_text.add(qt)
        unans.append(
            {
                "qid": qid,
                "doc_id": did,
                "group": str(dev_docs[did].get("gruppo", did)),
                "category": f"unans_{trap_kind}",
                "question": qt,
                "gold_spans": [],
                "answerable": False,
            }
        )

    # Trap 1: Mutated exact code (~25%)
    target_t1 = max(12, int(max_unanswerable * 0.25))
    shuffled_code = list(p2_code)
    rng.shuffle(shuffled_code)
    for r in shuffled_code:
        if len([u for u in unans if u["category"] == "unans_code"]) >= target_t1:
            break
        q_orig = str(r["question"])
        codes = extract_codes(q_orig)
        if not codes:
            continue
        mut = _mutate_code_token(codes[0])
        if mut and mut != codes[0] and codes[0] in q_orig:
            q_mut = q_orig.replace(codes[0], mut, 1)
            _add_unans(f"unans-code-{r['qid']}", str(r["doc_id"]), q_mut, "code")

    # Trap 2: Future year / quarter (~25%)
    target_t2 = max(12, int(max_unanswerable * 0.25))
    yr_pool = [r for r in p2_rows if extract_years(r.get("question", ""))]
    rng.shuffle(yr_pool)
    for r in yr_pool:
        if len([u for u in unans if u["category"] == "unans_year"]) >= target_t2:
            break
        q_orig = str(r["question"])
        yrs = [y for y in extract_years(q_orig) if 2018 <= int(y) <= 2025]
        if not yrs:
            continue
        rep = rng.choice(["2029", "2028", "Q4 2028", "1Q29"])
        q_mut = re.sub(rf"\b{re.escape(yrs[0])}\b", rep, q_orig, count=1)
        if q_mut != q_orig:
            _add_unans(f"unans-yr-{r['qid']}", str(r["doc_id"]), q_mut, "year")

    # Trap 3: Nonexistent category/recommendation/scope (~15%)
    target_t3 = max(8, int(max_unanswerable * 0.15))
    cat_re = re.compile(
        r"\b(Scope|Category|Categoria|Recommendation|Raccomandazione|Article|Articolo)\s+(\d{1,3})\b",
        re.IGNORECASE,
    )
    cat_pool = [r for r in p2_rows if cat_re.search(r.get("question", ""))]
    rng.shuffle(cat_pool)
    for r in cat_pool:
        if len([u for u in unans if u["category"] == "unans_cat"]) >= target_t3:
            break
        q_orig = str(r["question"])
        m = cat_re.search(q_orig)
        if not m:
            continue
        lbl = m.group(1)
        fake_n = "5" if lbl.lower() == "scope" else ("19" if "cat" in lbl.lower() else "97")
        q_mut = q_orig[: m.start()] + f"{lbl} {fake_n}" + q_orig[m.end() :]
        _add_unans(f"unans-cat-{r['qid']}", str(r["doc_id"]), q_mut, "cat")

    # Trap 4: Cross-issuer semantic-neighbor swap (NO fake code/year — hardest unanswerable!)
    dev_issuers_by_type: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for did, dm in dev_docs.items():
        em = str(dm.get("emittente", "")).strip()
        if len(em) >= 4:
            dev_issuers_by_type[str(dm.get("tipo", ""))].append((did, em))
    all_dev_issuers = [
        (did, str(dm.get("emittente", "")).strip(), str(dm.get("tipo", "")))
        for did, dm in dev_docs.items()
        if len(str(dm.get("emittente", "")).strip()) >= 4
    ]

    swap_pool = list(p2_rows)
    rng.shuffle(swap_pool)
    for r in swap_pool:
        if len(unans) >= max_unanswerable:
            break
        did = str(r["doc_id"])
        dm = dev_docs[did]
        em_a = str(dm.get("emittente", "")).strip()
        tipo_a = str(dm.get("tipo", ""))
        q_orig = str(r["question"])
        if len(em_a) < 4 or em_a.lower() not in q_orig.lower():
            continue
        # Pick an issuer from a DIFFERENT document type so the metric/topic cannot exist there
        other_cands = [
            (d_b, em_b)
            for d_b, em_b, t_b in all_dev_issuers
            if t_b != tipo_a and em_b.lower() != em_a.lower()
        ]
        if not other_cands:
            continue
        _, em_b = rng.choice(other_cands)
        q_mut = re.sub(re.escape(em_a), em_b, q_orig, count=1, flags=re.IGNORECASE)
        if q_mut != q_orig:
            _add_unans(f"unans-swap-{r['qid']}", did, q_mut, "swap")

    return chosen[:max_answerable], unans[:max_unanswerable]


def _pack_for_budget(
    units: list[Any], probs: np.ndarray, budget_tokens: int = 2048
) -> list[str]:
    order = np.argsort(-probs)
    texts: list[str] = []
    used = 0
    for i in order:
        u = units[int(i)]
        nt = max(1, int(u.n_tokens))
        if texts and used + nt > budget_tokens:
            continue
        texts.append(u.clean_text)
        used += nt
        if used >= budget_tokens:
            break
    return texts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-dir", default="index/hyper_golden_20m")
    p.add_argument("--corpus-json", default="data/eval/golden_v1/corpus_20m.json")
    p.add_argument("--out-model", default="models/built/hyper_decision_model.joblib")
    p.add_argument("--max-answerable", type=int, default=420)
    p.add_argument("--max-unanswerable", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    corpus_meta = json.loads(Path(args.corpus_json).read_text(encoding="utf-8"))
    dev_docs = {
        str(d["doc_id"]): d
        for d in corpus_meta["documents"]
        if d.get("corpus_role") == "distractor_dev"
    }
    test_docs = {
        str(d["doc_id"])
        for d in corpus_meta["documents"]
        if d.get("corpus_role") == "gold_pool_test"
    }
    assert dev_docs, "No distractor_dev documents found"
    assert not (set(dev_docs) & test_docs), "FATAL: overlap between dev and test docs!"
    print(
        f"[train-dm] Strict dev split: {len(dev_docs)} dev docs, {len(test_docs)} held-out test docs "
        f"(overlap=0).",
        flush=True,
    )

    ans_qs, unans_qs = _build_dev_queries(
        dev_docs,
        test_docs,
        max_answerable=args.max_answerable,
        max_unanswerable=args.max_unanswerable,
        seed=args.seed,
    )
    print(
        f"[train-dm] Prepared {len(ans_qs)} answerable + {len(unans_qs)} synthetic unanswerable "
        f"dev queries.",
        flush=True,
    )

    eng = HyperRetrievalEngine(
        args.index_dir,
        config=EngineConfig(
            fast_cpu_mode=True,
            enable_on_demand_heron=False,
            enable_pair_verification=False,
            enable_dig=False,
            enable_exception_check=False,
        ),
        verifier=LexicalHeuristicVerifier(),
    )

    ans_records: list[dict[str, Any]] = []
    unans_records: list[dict[str, Any]] = []
    t_collect = time.perf_counter()

    try:
        for i, q in enumerate(ans_qs, start=1):
            diag: dict[str, Any] = {}
            eng.query(q["question"], budget_tokens=2048, collect_diagnostics=diag)
            wide_units = diag.get("wide_units") or []
            wide_X = diag.get("wide_X")
            pool_units = diag.get("pool_units") or []
            pool_X = diag.get("pool_X")
            if not wide_units or wide_X is None or len(wide_units) == 0:
                continue
            y_wide = np.asarray(
                [1 if _unit_is_gold(u, q["doc_id"], q["gold_spans"]) else 0 for u in wide_units],
                dtype=np.int32,
            )
            ans_records.append(
                {
                    "qid": q["qid"],
                    "doc_id": q["doc_id"],
                    "group": q["group"],
                    "category": q["category"],
                    "profile": diag["profile"],
                    "wide_X": wide_X.astype(np.float32),
                    "wide_y": y_wide,
                    "pool_units": pool_units,
                    "pool_X": pool_X.astype(np.float32) if pool_X is not None else wide_X[:1],
                    "doc_headers_text": str(diag.get("doc_headers_text", "")),
                }
            )
            if i == 1 or i % 50 == 0 or i == len(ans_qs):
                pos_qs = sum(1 for rec in ans_records if int(rec["wide_y"].sum()) > 0)
                print(
                    f"[train-dm] Collected answerable {i}/{len(ans_qs)} "
                    f"(pool_recall={100.0 * pos_qs / max(1, len(ans_records)):.1f}%, "
                    f"{time.perf_counter() - t_collect:.1f}s)",
                    flush=True,
                )

        for i, q in enumerate(unans_qs, start=1):
            diag = {}
            eng.query(q["question"], budget_tokens=2048, collect_diagnostics=diag)
            pool_units = diag.get("pool_units") or []
            pool_X = diag.get("pool_X")
            if not pool_units or pool_X is None or len(pool_units) == 0:
                continue
            unans_records.append(
                {
                    "qid": q["qid"],
                    "doc_id": q["doc_id"],
                    "group": q["group"],
                    "category": q["category"],
                    "profile": diag["profile"],
                    "pool_units": pool_units,
                    "pool_X": pool_X.astype(np.float32),
                    "doc_headers_text": str(diag.get("doc_headers_text", "")),
                }
            )
            if i % 40 == 0 or i == len(unans_qs):
                print(
                    f"[train-dm] Collected unanswerable {i}/{len(unans_qs)} "
                    f"({time.perf_counter() - t_collect:.1f}s)",
                    flush=True,
                )
    finally:
        eng.close()

    # ------------------------------------------------------------------
    # Stage A: 5-Fold Issuer-Grouped CV for Candidate Ranker Head
    # ------------------------------------------------------------------
    trainable_ans = [r for r in ans_records if int(r["wide_y"].sum()) > 0]
    print(
        f"[train-dm] Trainable answerable queries with >=1 gold candidate: "
        f"{len(trainable_ans)}/{len(ans_records)}",
        flush=True,
    )
    if len(trainable_ans) < 20:
        raise RuntimeError("Too few trainable dev queries with gold hits!")

    q_groups = np.asarray([r["group"] for r in trainable_ans])
    n_unique_groups = len(set(q_groups.tolist()))
    n_splits = min(5, max(2, n_unique_groups))
    gkf = GroupKFold(n_splits=n_splits)

    oof_wide_probs: dict[str, np.ndarray] = {}
    oof_pool_probs: dict[str, np.ndarray] = {}
    fold_models: list[tuple[set[str], HistGradientBoostingClassifier]] = []

    def _make_ranker() -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.045,
            min_samples_leaf=30,
            l2_regularization=4.0,
            max_bins=128,
            random_state=args.seed,
        )

    s1_r1, s1_r5, s1_mrr = [], [], []
    dm_r1, dm_r5, dm_mrr = [], [], []
    all_y_oof, all_p_oof = [], []

    for fold_i, (tr_idx, va_idx) in enumerate(gkf.split(trainable_ans, groups=q_groups), start=1):
        X_tr = np.vstack([trainable_ans[j]["wide_X"] for j in tr_idx])
        y_tr = np.concatenate([trainable_ans[j]["wide_y"] for j in tr_idx])
        # Mild class weighting (sqrt ratio) preserves ranking & calibration
        n_pos = max(1, int(y_tr.sum()))
        n_neg = max(1, len(y_tr) - n_pos)
        pos_w = min(4.0, float(np.sqrt(n_neg / float(n_pos))))
        sw_tr = np.where(y_tr == 1, pos_w, 1.0).astype(np.float32)

        clf = _make_ranker()
        clf.fit(X_tr, y_tr, sample_weight=sw_tr)
        val_groups = {trainable_ans[j]["group"] for j in va_idx}
        fold_models.append((val_groups, clf))

        for j in va_idx:
            rec = trainable_ans[j]
            Xw = rec["wide_X"]
            yw = rec["wide_y"]
            p_w = clf.predict_proba(Xw)[:, 1].astype(np.float32)
            oof_wide_probs[rec["qid"]] = p_w
            oof_pool_probs[rec["qid"]] = clf.predict_proba(rec["pool_X"])[:, 1].astype(np.float32)

            all_y_oof.append(yw)
            all_p_oof.append(p_w)

            # Baseline Stage-1 raw score is column 0
            ord_s1 = np.argsort(-Xw[:, 0])
            ord_dm = np.argsort(-p_w)
            s1_r1.append(float(yw[ord_s1[0]]))
            s1_r5.append(float(yw[ord_s1[:5]].max()))
            dm_r1.append(float(yw[ord_dm[0]]))
            dm_r5.append(float(yw[ord_dm[:5]].max()))
            pos_s1 = np.flatnonzero(yw[ord_s1] == 1)
            pos_dm = np.flatnonzero(yw[ord_dm] == 1)
            s1_mrr.append(1.0 / (int(pos_s1[0]) + 1) if pos_s1.size else 0.0)
            dm_mrr.append(1.0 / (int(pos_dm[0]) + 1) if pos_dm.size else 0.0)

        print(f"[train-dm] Ranker fold {fold_i}/{n_splits} done (tr_rows={len(y_tr)}, pos_w={pos_w:.2f})", flush=True)

    y_cat = np.concatenate(all_y_oof)
    p_cat = np.concatenate(all_p_oof)
    cv_auc = float(roc_auc_score(y_cat, p_cat))
    print(
        f"[train-dm] 5-Fold GroupKFold OOF Ranker Metrics (n_q={len(trainable_ans)}):\n"
        f"  Stage-1 raw : R@1={100*np.mean(s1_r1):.2f}% | R@5={100*np.mean(s1_r5):.2f}% | MRR={np.mean(s1_mrr):.4f}\n"
        f"  Decision GBDT: R@1={100*np.mean(dm_r1):.2f}% | R@5={100*np.mean(dm_r5):.2f}% | MRR={np.mean(dm_mrr):.4f} | ROC-AUC={cv_auc:.4f}",
        flush=True,
    )

    # Fit final ranker on 100% of trainable dev queries
    X_all = np.vstack([r["wide_X"] for r in trainable_ans])
    y_all = np.concatenate([r["wide_y"] for r in trainable_ans])
    n_pos_all = max(1, int(y_all.sum()))
    n_neg_all = max(1, len(y_all) - n_pos_all)
    pos_w_all = min(4.0, float(np.sqrt(n_neg_all / float(n_pos_all))))
    sw_all = np.where(y_all == 1, pos_w_all, 1.0).astype(np.float32)
    final_ranker = _make_ranker()
    final_ranker.fit(X_all, y_all, sample_weight=sw_all)

    # Permutation importance on last CV fold for diagnostics
    va_last = [r for r in trainable_ans if r["group"] in fold_models[-1][0]]
    X_imp = np.vstack([r["wide_X"] for r in va_last])
    y_imp = np.concatenate([r["wide_y"] for r in va_last])
    pi = permutation_importance(
        fold_models[-1][1], X_imp, y_imp, scoring="roc_auc", n_repeats=5, random_state=args.seed
    )
    top_feats = sorted(
        zip(CANDIDATE_FEATURE_NAMES, pi.importances_mean, strict=False), key=lambda x: -x[1]
    )[:12]
    print("[train-dm] Top-12 candidate features (permutation AUC drop):", flush=True)
    for fn, imp in top_feats:
        print(f"  {fn:28s}: {imp:+.4f}", flush=True)

    # ------------------------------------------------------------------
    # Stage B: OOF Adaptive Hop-2 Threshold Selection
    # ------------------------------------------------------------------
    # Find crisp single-hop probability & margin threshold where top-1 is already >=92% gold!
    best_thr, best_mrg = 0.72, 0.14
    for thr in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        for mrg in (0.10, 0.15, 0.20, 0.25):
            skipped = 0
            skipped_gold = 0
            for r in trainable_ans:
                if r["category"] == "multihop":
                    continue
                pw = oof_wide_probs[r["qid"]]
                ord_p = np.argsort(-pw)
                p1 = float(pw[ord_p[0]])
                p2 = float(pw[ord_p[1]]) if len(pw) > 1 else 0.0
                if p1 >= thr and (p1 - p2) >= mrg:
                    skipped += 1
                    if int(r["wide_y"][ord_p[0]]) == 1:
                        skipped_gold += 1
            if skipped >= 20 and (skipped_gold / float(skipped)) >= 0.90:
                best_thr, best_mrg = thr, mrg
                print(
                    f"[train-dm] Hop-2 skip calibration: thr={thr:.2f}, margin={mrg:.2f} -> "
                    f"skips {skipped} crisp single-hop Qs with {100.0*skipped_gold/skipped:.1f}% top-1 precision",
                    flush=True,
                )
                break
        else:
            continue
        break

    # ------------------------------------------------------------------
    # Stage C: Out-of-Fold Query Abstention Head Training
    # ------------------------------------------------------------------
    def _oof_predict_pool(rec: dict[str, Any]) -> np.ndarray:
        if rec["qid"] in oof_pool_probs:
            return oof_pool_probs[rec["qid"]]
        grp = rec["group"]
        for val_grps, f_clf in fold_models:
            if grp in val_grps:
                return f_clf.predict_proba(rec["pool_X"])[:, 1].astype(np.float32)
        return fold_models[0][1].predict_proba(rec["pool_X"])[:, 1].astype(np.float32)

    X_abs_list: list[np.ndarray] = []
    y_abs_list: list[int] = []
    g_abs_list: list[str] = []

    for rec in ans_records:
        p_pool = _oof_predict_pool(rec)
        packed = _pack_for_budget(rec["pool_units"], p_pool, budget_tokens=2048)
        cov, n_miss, n_hard, n_req = audit_facets_for_abstention(
            rec["profile"], packed, doc_headers_text=rec["doc_headers_text"]
        )
        qv = extract_query_abstention_features(
            p_pool,
            rec["pool_X"],
            constraint_coverage=cov,
            n_missing_total=n_miss,
            n_missing_hard=n_hard,
            n_req_facets=n_req,
        )
        X_abs_list.append(qv[0])
        y_abs_list.append(1)
        g_abs_list.append(rec["group"])

    for rec in unans_records:
        p_pool = _oof_predict_pool(rec)
        packed = _pack_for_budget(rec["pool_units"], p_pool, budget_tokens=2048)
        cov, n_miss, n_hard, n_req = audit_facets_for_abstention(
            rec["profile"], packed, doc_headers_text=rec["doc_headers_text"]
        )
        qv = extract_query_abstention_features(
            p_pool,
            rec["pool_X"],
            constraint_coverage=cov,
            n_missing_total=n_miss,
            n_missing_hard=n_hard,
            n_req_facets=n_req,
        )
        X_abs_list.append(qv[0])
        y_abs_list.append(0)
        g_abs_list.append(rec["group"])

    X_abs = np.vstack(X_abs_list).astype(np.float32)
    y_abs = np.asarray(y_abs_list, dtype=np.int32)
    g_abs = np.asarray(g_abs_list)

    # Compare regularized LogisticRegression vs shallow HGB on 5-fold GroupKFold CV
    abs_candidates = {
        "logreg": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.35, max_iter=500, random_state=args.seed)),
            ]
        ),
        "hgb_shallow": lambda: HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=6.0,
            random_state=args.seed,
        ),
    }

    best_abs_name = "logreg"
    best_abs_auc = -1.0
    best_abs_metrics: dict[str, float] = {}
    gkf_abs = GroupKFold(n_splits=min(5, max(2, len(set(g_abs.tolist())))))

    for name, ctor in abs_candidates.items():
        oof_a = np.zeros(len(y_abs), dtype=np.float64)
        for tr_i, va_i in gkf_abs.split(X_abs, y_abs, groups=g_abs):
            m = ctor()
            m.fit(X_abs[tr_i], y_abs[tr_i])
            oof_a[va_i] = m.predict_proba(X_abs[va_i])[:, 1]
        auc_a = float(roc_auc_score(y_abs, oof_a))
        # Abstention F1 where positive class is unanswerable (y_abs == 0, pred < 0.45)
        pred_unans = (oof_a < 0.45).astype(int)
        true_unans = (y_abs == 0).astype(int)
        f1_u = float(f1_score(true_unans, pred_unans, zero_division=0))
        far = float(((pred_unans == 1) & (true_unans == 0)).sum()) / max(1, int((y_abs == 1).sum()))
        print(
            f"[train-dm] Abstention CV ({name:11s}): ROC-AUC={auc_a:.4f} | "
            f"Unans-F1@0.45={100*f1_u:.2f}% | False-Abstain={100*far:.2f}%",
            flush=True,
        )
        if auc_a > best_abs_auc:
            best_abs_auc = auc_a
            best_abs_name = name
            best_abs_metrics = {"roc_auc": round(auc_a, 4), "unans_f1": round(100 * f1_u, 2), "false_abstain_pct": round(100 * far, 2)}

    final_abs_clf = abs_candidates[best_abs_name]()
    final_abs_clf.fit(X_abs, y_abs)

    model = HyperDecisionModel(
        ranker_clf=final_ranker,
        abstention_clf=final_abs_clf,
        hop2_prob_threshold=best_thr,
        hop2_margin_threshold=best_mrg,
        metadata={
            "train_split": "distractor_dev_only",
            "n_dev_docs": len(dev_docs),
            "n_ans_queries": len(ans_records),
            "n_trainable_ans_queries": len(trainable_ans),
            "n_unans_queries": len(unans_records),
            "cv_ranker_auc": round(cv_auc, 4),
            "cv_ranker_r1_pct": round(100.0 * float(np.mean(dm_r1)), 2),
            "cv_ranker_r5_pct": round(100.0 * float(np.mean(dm_r5)), 2),
            "cv_stage1_r1_pct": round(100.0 * float(np.mean(s1_r1)), 2),
            "cv_stage1_r5_pct": round(100.0 * float(np.mean(s1_r5)), 2),
            "cv_ranker_mrr": round(float(np.mean(dm_mrr)), 4),
            "cv_stage1_mrr": round(float(np.mean(s1_mrr)), 4),
            "abstention_model": best_abs_name,
            "abstention_cv": best_abs_metrics,
            "abstention_feature_names": list(QUERY_ABSTENTION_FEATURE_NAMES),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
    )
    model.save(args.out_model)
    print(
        f"[train-dm] Saved HyperDecisionModel -> {args.out_model} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
