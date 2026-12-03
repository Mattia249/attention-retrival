# Dataset v2: Hard Questions on Document Bases (Specification)

Status: specification of 2026-11-26, approved by the user. Replaces, for development, the current dev set (p2r1 and Luna-dev), which remains as an easy regression set. Reason: the current dev names the document in the question, is lexical, is single-hop, and shares its generator with training; real questions do not name the document, can be multi-hop, use tables (charts: later), and span multiple languages (Italian and English primary; the system must be able to be multilingual).

## Firm Rules
- **No external benchmark enters training or any algorithm.** Externals (LegalBench-RAG, QASPER, FinanceBench…) measure only.
- **The 389 `controllo_facile` (CUAD) contracts are excluded** from bases, generation, training contexts, and the prior pool: 376 are also in LegalBench-RAG. Verified 2026-11-26: none are in `data/extracted`.
- **Generators:** only Luna for questions and Haiku for code; never Strata (user decision). Luna quota usable until exhausted. Since dev and test lack a second generator, style sharing is reduced with different prompts and rules from train where possible, sample judges from another family (Claude/Haiku), and the risk is disclosed.
- **The sealed test set (53 documents) is not opened before gate G3.** The runner refuses to generate it without an explicit flag.
- **Document metadata (type, issuer, group) is used only to build the dataset.** No system component uses it: any document base must work.
- **Charts: later** (phase M5). The generator does not see images.

## Document Bases
A base is a set of documents to search over. A question belongs to one document and is valid in a base only if it has a unique answer in that base. Three regimes, reported separately:
- **tipica (typical):** at most one document per type (6 types), 3–6 documents, different issuers, mixed languages. Most frequent case in real bases ("one Cerved per base").
- **difficile (hard):** 4–10 documents with multiple documents of the same type, including near-twin pairs (same group in different years, similar manuals).
- **grande (large):** all documents in the split, for the gate G3 scaling curve (1M–10M tokens).
Bases are built inside each split (train/dev/test), respecting issuer groups. Script: `scripts/build_bases.py` → `data/synth-v2/basi.json`.

## Questions
Each document receives questions without the document name and with low lexical overlap; per-base validity is computed afterward.
- **Types:** `puntuale` (factual); `tabella` (table: the row is identified by its label and column/year, not the document); `multihop2` (two hops in the same document, both required); later cross-document multi-hop within the same base via a bridge entity.
- **Indicative mix (train):** ~40% nameless low-overlap, 25% tables, 20% multi-hop, 15% named lexical (reusing existing ones to save quota). Difficulty filtering (BM25 fails) is used only on evaluation subsets, never on train.
- **Languages:** question in the document's language plus a translation in the other language (`question_alt`), to measure cross-lingual retrieval (Italian on English document and vice versa). Other languages: evaluation only.
- **Record fields:** compatible with the old format (`answer_char_spans`: puntuale [answer], tabella [row, header], multihop [hop A, hop B]) plus explicit `hop_spans` (answer spans only) and `header_char_spans`. Current training code uses `answer_char_spans[0]` as answer and `[1]` as header: must be adapted before multi-hop training.

## Validity Checks (Post-Generation)
1. **Verbatim quote** found in the document's `text.txt` and outside the table of contents.
2. **Document name absent** and low lexical overlap (≤ 3 consecutive shared words with the quote).
3. **Uniqueness in base** (for every base containing the document): deterministic check (normalized gold text does not appear in other base documents) plus LLM judge (do other base documents answer anyway?). Non-unique questions are excluded from that base or reported separately.
4. **Multi-hop:** both hops required (a judge verifies that A alone or B alone does not suffice).
5. **Prior leakage** on the set: top-1/top-3 accuracy of the document prior on nameless questions; if it stays around 80%, the set is unrealistic (on externals it was 60–68%).
6. **Sample audit** (myself and advisor) before scaling: acceptance rate and cost per accepted question in the pilot.

## Metrics
- **Single-hop:** recall@2K (≥ 50% of gold span) **and** mean gold token coverage **and** fraction with 100% of tokens; the user's target ("≥ 90% of correct tokens @2K") is reported under both readings until chosen.
- **Multi-hop:** coverage of all spans within 2K, reported separately; the 90% target applies to single-hop first. Iterative retrieval = phase M6, not now.
- All measurements broken down by base regime (tipica, difficile, grande) and by language; with NMS48 as reference configuration.

## Work Order
1. Quick test: current dev without names (new qids to bypass question cache, leakage check, ambiguity). `scripts/dev_nameless.py`.
2. Document bases (`scripts/build_bases.py`) and p4 generator (`src/cr/data/synth_v2.py`, `scripts/generate_luna_v2.py`).
3. Pilot of a few hundred questions on dev documents with sample audit → cost estimate.
4. Hard dev (and sealed test, unopened) and measurement of NMS48, head-only, and hybrid RAG with reranker (512/64 and 256/128 chunks).
5. Train with Luna after pilot; then retrain (multi-document contexts from bases, hard negatives from the same base, multi-span positive loss, warm-start vs control), with pre-set success criterion: ≥ +1 point at 2K on hard dev with 2-block-per-document validation, no drop on the lexical slice.
