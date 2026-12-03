# 13 — Frozen Internal Slice Specification (2026-11-27 version, written BEFORE any reranking results)

Purpose (`docs/10` §3, `docs/11` step 1): generic **internal** questions, **not copied** from externals, to decide changes (reranking, fusion, geometry, training) without using externals for selection. Approved by the user on 2026-11-27: **Italian and English** languages; documents chosen by the assistant; go-ahead for generation.

## 1. Hard Rules

* No external benchmarks (LegalBench-RAG, QASPER, FinanceBench) in the spec, prompts, templates, documents, or calibration; no templates copied from externals (e.g., the prefix "Consider the … between …").
* `test` sealed (G3). Question generation with **Luna** (as in `docs/08`: Luna for questions, Claude/Haiku only for code and spot judgments/audits); never Strata. No commits.
* The 389 `controllo_facile` PDFs (CUAD contracts) are excluded (376 are also in LegalBench-RAG).
* **Declared risk of shared generator:** Luna also wrote the training (`p4t`) and dev1 (`p4`) questions. To reduce style sharing, the slice uses a **new prompt (`p5s`)**, different forms, and a blind audit with a model from another family (Claude); the risk remains and must be reported with the numbers.

## 2. Documents (decision, frozen)

The only documents not used for training are the 51 dev documents (the 53 test documents are sealed). Check on 2026-11-27: `data/extracted` contains 31 extractions (`037d3f55e60823d3`, …) that appear neither in `documents.csv`, nor in manifests, nor in `.bak` files, and whose text matches no current document: **unknown provenance** (no family, language, type, or license metadata). They are not used and left as-is. No new candidates are downloaded now (extraction, family check, and hidden states are a separate project).

**Assignment:** the 51 dev documents are split by **group (issuer family)** into **development** (25 documents, 12 groups) and **confirmation** (26 documents, 12 groups), balanced by type × language, in `data/slice-interna/split.json` (script `scripts/slice_split.py`; frozen, list SHA-256 `c960132f…4551`). The group `g-conadcentronord` (a family also present in training, docs/09 #13) is in **development**: confirmation contains no training families. **Limitation:** due to group constraints, confirmation contains no Italian financial statements (4 English financial statements; all 3 Italian financial statements are in development): Italian tables are evaluated only in development.

**Limitations of this choice (always report):** the documents are the same as dev1 and the old dev sets, used for all checkpoint selections; the slice is therefore "new" only in **questions** (forms, generator, prompt) and **windows**: windows whose gold overlaps any gold span of dev1, p2r1-dev, or Luna-dev are **excluded from generation**, and the number of excluded windows is reported. Comparing a reranker optimized on dev1 against the slice cannot be read as confirmation on new documents.

## 3. Question Forms (generic, defined without looking at externals)

Indicative quotas of valid questions. **No** form allows multiple valid answers or multiple spans for the first span (recall on the first span would make no sense): no "List…", "Find all clauses about…"; a request is allowed only if it targets **one** passage.

| Form (`forma`) | Quota | Definition |
|---|---|---|
| `breve` | 25% | 8–35 word interrogative, without document name (different style from `p4`/`p4t`) |
| `richiesta` | 15% | imperative or request targeting ONE passage ("Trova il passaggio che spiega…", "Find the passage stating…"), 8–35 words, no "?" and no lists/categories |
| `preambolo` | 20% | long context (40–90 words) with distracting entities and details NOT in the quote, then a final request; without document name |
| `lunga` | 15% | literal gold quote of 400–900 characters; question like `breve` |
| `tabella` | 15% | table row identified by label + column/year (header in `answer_char_spans[1]`) |
| `coppia` | 10% | same quote, two questions linked by `pair_id`: `senza_nome` and `con_nome` (naming issuer or document) |

Language: the question is in the language of the document (product assumption). **No translation**, no `question_alt`. **Italian and English only** (Chinese is out of scope). Literal gold quotes in the document's `text.txt` and outside the table of contents (existing `synth_v2` filters).

## 4. Size and Validation

* **Pilot before scaling** (`docs/08` work order 3): ~150 windows across all forms on **development** documents. **Retention rule per form, set before looking at the pilot:** a form advances to scaling only if ≥ 60% of its questions are valid after judgment and the blind audit finds ≤ 2% severe errors; otherwise that form's prompt is fixed (once only) and the pilot is repeated, or the form is dropped and declared.
* **Size after scaling:** ~800–1,200 valid questions; dev1 retained ~64%, so ~1,800 proposals with caps in `budget.json`. Two sets by document family: **development** (dev documents) and **confirmation** (confirmation documents, inspected once to promote).
* **Validation** like dev1 (`scripts/validate_v2.py`): quality judge (answers/ambiguous), duplicates in base, competitors, **single judgments** (not in groups of 5, accepted only for train). **Blind audit of 100–150 questions** by Claude (different family from the generator).
* **Prior leakage check** (`docs/08` §5): top-1 accuracy of the document prior on nameless questions; if it is around 80% the slice is too easy (dev1 is at ~41%). The slice is not regenerated based on a head-vs-RRF gap (`docs/10` rule 3).

## 5. Measurement and Promotion Rules

* Primary metric: recall @2K (≥ 50% of first span) and q90 @2K; secondary @12K, by form and by language; document-family clustered bootstrap CI; **paired** comparisons.
* **Promoting a change:** primary Δ ≥ +1 point with CI lower bound > 0 on the **development** slice, **confirmed on the confirmation slice**; no regression > 1 point on dev1 and old dev; p95 within product limit.
* If head and RRF do not show the gap observed on externals on the slice, **the slice is not modified** until it shows it (that would be selection on externals): the result is accepted.
* Externals are measured **once** on the locked system; LegalBench remains a historical comparison (already inspected).

## 6. Frozen Hypothesis Sequence (written BEFORE the pilot and any slice results; 2026-11-27)

Closed order, cannot be modified after seeing slice numbers; each hypothesis uses the promotion rule in §5 (primary Δ ≥ +1 point with CI lower bound > 0 on the dev slice, then confirmed once).

1. **H1, v2 retraining:** full production pipeline with **warm** checkpoint (`v2-caldo/migliore.pt`) vs **old** (`indexer-32k/ultimo.pt`), NMS48, `n_produzione=300`. Warm was selected on dev1 (blocks A/B): so far it has never been measured without selection. Cold is reported descriptively. Reading if H1 passes: warm enters production; otherwise old stays.
2. **H2, variant S2 at K=128:** on the checkpoint H1 leaves in production, 1:1 RRF (k=60, by window identity) between production rank and MaxSim rank, with definitions **exactly as measured** in `runs/2026-11-27-riordino-multivettore/` (MaxSim without mask on page markers and isolated newlines, λ=0.5, σ = standard deviation, ddof=0, of MaxSim scores of the K candidates; K=128: K=400 adds nothing to S2). MaxSim alone (reranking primary) is closed and not retried.
3. Any further hypotheses (cached QRHead, training on confusables) must be added **at the end** with their own preregistration and only after the feasibility check in docs/12 §7.

**Independence caveat:** S2 (like warm) was found on the same 51 documents of the slice; only the questions, forms, and generator are independent (windows overlapping known gold excluded). A success on the dev slice is not confirmation on new documents.

## 7. Status

**2026-11-27, pilot 1 (`data/synth-v2/fetta-sviluppo-p5s-luna-pilota1/`, 150 windows on 25 dev documents, 14 yielded questions).** 408 proposals; 171 kept by deterministic filters; 160 valid after Luna's judgment (competitors and duplicates included, typical regime). Claude blind audit (two reviewers, 110 sampled valid questions, blind to form and Luna's judgments): 6 severe (5.5%), 32 minor.

**Reading of the §4 retention rule.** "≥ 60% of valid questions" has **proposals** as denominator: it is the same quantity as dev1's 64% on which §4 sizes scaling (~1,800 proposals for ~1,000 valid). Read on questions passing filters it would give 75–100% for every form, an almost vacuous threshold, and would be a choice made after seeing the numbers: rejected.

| form | proposals | valid | valid/proposals | severe in audit |
|---|---|---|---|---|
| lunga | 13 | 8 | 62% | 1/8 |
| coppia | 84 | 47 | ~56% | 0/24 |
| richiesta | 68 | 35 | 51% | 0/24 |
| breve | 114 | 46 | 40% | 1/30 |
| tabella | 52 | 12 | 23% | 4/12 |
| preambolo | 77 | 12 | 16% | 0/12 |

**No form passes** (lunga has 62% but one severe out of 8). By the rule written beforehand, all six go to **a single prompt fix and a second pilot on new windows**; `tabella` is not dropped (product requirement). Unreclassified severe errors: A042 ("le due utility nominate", lunga) and A050 ("la certificazione indicata", breve) are deictic references that slipped past the `non_autonoma` filter. Statistical limitation: with 8–30 questions per form a single severe error exceeds 2%; the Clopper-Pearson upper bound is reported alongside each rate and the threshold is not changed. The table sample showed only the row without header (`answer_char_spans[1]`): the two reviewers judged it differently (minor vs severe); the second audit shows row and header with an explicit rubric.

Steps before the second pilot: analysis of rejection reasons (samples of `citazione_non_trovata`, `lunghezza_domanda` of preambolo, `riga_di_tabella_in_puntuale` of breve, `intestazione_mancante` of tabella), prior leakage check on pilot 1, **one** fix collecting all of them (code filter/matcher fixes are declared separately from prompt fixes), new windows, and document coverage. Expected cost: ~150 generation calls and ~430 validation calls with Luna.

**2026-11-27, pilot 2 (`data/synth-v2/fetta-sviluppo-p5s2-luna-pilota2/`, prompt `p5s2` = the single fix of §4, 200 calls on 9 dev documents).** 554 proposals; 327 kept by filters; 308 valid after Luna's judgment (same measure as pilot 1: "valid in at least one base", typical regime; validation required 817 calls with `--max-chiamate 900`: the 600 cap of the initial plan was insufficient, no results were inspected before raising it). Claude blind audit 2 (two reviewers, 145 stratified-sampled valid questions, form and Luna judgments hidden; for tables, row and column header together, explicit rubric): 1 severe (0.7%), 31 minor, 113 none.

| form | proposals | valid | valid/proposals | severe in audit (Clopper-Pearson 97.5% upper bound) | minor | rule outcome |
|---|---|---|---|---|---|---|
| breve | 147 | 95 | 65% | 0/30 (11.6%) | 4 | **pass** |
| coppia | 108 | 72 | 67% | 0/30 (11.6%) | 0 | **pass** |
| tabella | 71 | 44 | 62% | 0/30 (11.6%) | 18 | **pass** |
| richiesta | 84 | 55 | 66% | 1/30 = 3.3% (17.2%) | 7 | **fail** (severe > 2%) |
| preambolo | 105 | 32 | 31% | 0/15 (21.8%) | 1 | **fail** (valid < 60%) |
| lunga | 39 | 10 | 26% | 0/10 (30.8%) | 1 | **fail** (valid < 60%) |

**Decision, applying the pre-written rule (§4) without tweaking it.** (1) `breve`, `coppia`, `tabella` pass. (2) The allowed prompt fix has been used: `richiesta`, `preambolo`, `lunga` **are dropped from the slice and declared**. The severe error in `richiesta` (B090, "the committee", definite deictic NP that slipped past the filter) is not reclassified as minor, the aggregate 1/145 rate is not used, and no filter is added now to rescue it: that would be favorable post-hoc reading (same rule applied to A042/A050). Known filter gap: **definite deictic noun phrases** ("le due utility nominate", "la certificazione indicata", "the committee"; A042, A050, B090). (3) The 2% threshold with 10–30 questions is practically unprovable (with 0 severe out of 30 the upper bound is 11.6%): the bound is reported alongside the rate, the threshold does not change.

**To be reported, without acting.** (a) `lunga` **worsened** after the fix (62% on 8 proposals in pilot 1, 26% on 39 in pilot 2) and `preambolo` went from 16% to 31%: small samples in pilot 1 did not support the estimate. (b) `tabella` has 18 minor out of 30, not a rule criterion: 10 are 4–8 word copies of the row label in the question; 8 have a period/year not derivable from the row (header says "31 Dec 22" but question asks 2023) or an identical row in another table. It is a *specificity* issue, not an answer error. (c) `richiesta`: 5 of the 7 minor are "unique = doubtful" (nearby sentences answering almost equally).

**Open consequences (block scaling, not writing).** (1) **Mix:** the three remaining forms are 50% of the planned mix (breve 25 + tabella 15 + coppia 10); the lost 50 points are redistributed **proportionally** (breve 50%, tabella 30%, coppia 20%), fixed here before any slice numbers. `richiesta`, `preambolo`, and `lunga` are not measured by the slice: the slice says nothing about them. (2) **Coverage:** pilot 2 drew from 9 documents; 8 of the 25 dev documents are entirely covered by gold windows of dev1/p2r1/Luna-dev and another 7 have only the free windows used by pilot 1; scaling (~1,800 proposals, §4) thus rests on ~10–17 documents. **To be counted**, for the three kept forms and both halves (development and confirmation), the remaining free windows before scaling; if confirmation has the same overlap with dev1 gold, the confirmation half is weaker and must be declared.

**Counted coverage (dry-run `generate_luna_v2.py esegui --prompt p5s2 --forme breve,coppia,tabella`, 50/30/20 quotas, excluding windows from both pilots and those overlapping gold; no calls, no files written).** *Development:* assignable windows ≈ 510 across **9 of 25 documents** (16 with no windows: 8 entirely covered by dev1/p2r1/Luna-dev gold, 8 with only non-gold windows already used by the two pilots); `tabella` has ≈ 90 windows. *Confirmation:* ≈ 487 across **17 of 26 documents** (9 with no windows, all due to gold overlap); `tabella` has 67. Thus confirmation has *more* free documents than development, but in both halves 3–4 documents alone carry ~87 windows each: there are many questions, but the effective number of documents for clustered CIs is ~9 (development) and ~17 (confirmation). Must be declared with every slice result. At the pilot 2 ratio (2.8 proposals per window; for the three forms alone 211 valid out of 326 proposals = 65%) ~500 windows yield ~900 valid per half: the §4 sizing (~1,000 valid) is almost only reachable by summing both halves, in which case confirmation is no longer a set separate from tuning. Decision to be made before scaling (not made here): scale on confirmation + development as a single slice declared "with 26 effective documents", or stop at ~900 valid.

**2026-11-27, scaling (PREREG `runs/2026-11-27-fetta-scala/PREREG.md`, outcome in `runs/2026-11-27-fetta-scala/ESITO.md`).** `p5s2` generation on 510 (development) + 487 (confirmation) windows, forms breve/coppia/tabella 50/20/30; 1,659 and 1,681 proposals; 1,110 and 1,076 kept; 985 and 995 valid after judgment. **Yield rule (≥ 60% valid per proposal) applied literally: development breve 59.5%, coppia 59.8%, tabella 57.3% (no form passes); confirmation breve 63.2% (passes), coppia 55.2%, tabella 54.9% (fail).** The drop compared to pilot 2 (62–67%) is real: same validator, same bases, same parameters; confirmation coppia and tabella fail at filters, development breve and tabella at the judge. No prior leakage (top-1 43.3% / 34.5%), no question identical to dev1/pilots. 75% of development questions come from 5 documents, 50% of confirmation questions from 3; confirmation breve is ~95% English. **The blind audit was not launched**; the choice between applying the strict rule and a dated amendment (authorized by the user, labeled "rule changed after numbers") must be made before any severe-error rate. Full table in `ESITO.md`.
