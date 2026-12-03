# M5 · Tables and Images (S14–S15)

**Goal**: bring complex tables and figures into the index via visual tokens from the same model, and teach the indexer to find them with text questions.

**Outputs**: multimodal ingestion within budget, T3 training, evaluation on figures and tables, and **Gate G5**.

**Depends on**: G3 and the index format (M2). Does not depend on M4: with two people it runs in parallel. Planned in less detail: reviewed at the start of S14.

---

## S14 · Visual Tokens in the Index

### M5-S14-T1 · Page selection

- `cr.ingest.pages`: the layout model flags pages with complex tables (merged cells, borderless) or figures. Render only those, at reduced resolution, with a per-document page cap.
- Rendering all pages is not feasible: it would exceed both the window and the ingestion budget ([05 §6](../05-reference-numbers.md#6-ingestion-150-pages-100k-text-tokens-l--12)).
- **Acceptance**: on 10 PDFs, selection is compared against manual annotation of useful pages, reporting precision and recall.

### M5-S14-T2 · Multimodal sequence

- Visual tokens of a page go into the sequence where its table or figure appears, i.e., after the text block preceding it in reading order.
- Uses the processor verified in V13. Each visual token gets bit 2 of `flags` and the region's `block_id` (table or figure), with bbox computed from V13's patch map.
- **Acceptance**: a test checks that every visual token has a page and a bbox inside the page; visual token count per page matches V13.

### M5-S14-T3 · Ingestion time with images

- Time end-to-end a 150-page PDF with ~30 selected pages.
- **Acceptance**: time within the "with images" budget of G2 and [05 §6](../05-reference-numbers.md#6-ingestion-150-pages-100k-text-tokens-l--12). If exceeded: lower resolution, fewer pages, merging similar visual tokens.

---

## S15 · T3 Training and G5

### M5-S15-T1 · T3 data

- **Sources**: ColPali train set for visual pages and synthetic questions on tables and figures of `train` documents. If the local 27B LLM is not multimodal, figure questions are generated from the caption and nearby text, and the reference span is the figure region.
- Teacher filters as in M3, using calibrated mass on the region's visual tokens.
- **Acceptance**: T3 dataset with per-type counts; disjointness from eval documents verified.

### M5-S15-T2 · Indexer fine-tuning

- Resume from M3's indexer and continue training on a mix of M3 and T3 data, so as not to lose text quality.
- **Acceptance**:
  - Recall at 2K tokens on text does not degrade beyond margin (paired bootstrap against M3 indexer).
  - Recall on figures and tables improves.

### M5-S15-T3 · Evaluation

- **Sets**: the 40 + 40 of the real set (indicative), the synthetic table and figure dev set, and ViDoRe.
- **Metrics**: page and figure recall at fixed 3-page budget; recall at 2K tokens for tables.
- **Acceptance**: full record in `runs/`.

### M5-S15-T4 · Decision G5

| Gate | End of | Metric and threshold | If it fails |
| --- | --- | --- | --- |
| G5 | M5 | Fixed-budget recall on figures and tables ≥ M0 threshold, on real set and synthetic dev set | More T3 data, higher-resolution rendering |
