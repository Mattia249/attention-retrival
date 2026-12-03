# Evaluation Protocol

This protocol decides every gate and every system comparison. Thresholds are in [05-reference-numbers.md §4](05-reference-numbers.md#4-requirements-and-gate-thresholds); this file specifies how to measure them.

## Primary Metric: Recall at Token Budget

For each question, the system returns a ranked list of results. We walk the list accumulating tokens until reaching budget $B$ (1K, 2K, or 4K):

1. **Truncation**: the last unit that exceeds $B$ is truncated to $B$ tokens, so systems returning long chunks cannot overshoot.
2. **Overlaps**: tokens already returned by an earlier result are not counted again and do not consume budget twice. A system returning overlapping windows is not rewarded.
3. **Coverage**: we measure the fraction of reference tokens covered by the union of returned tokens.
4. **Multi-hop**: each required span must be at least 50% covered; the binary "all hops covered" metric sits alongside mean coverage.

```python
def recall_at_budget(results, gold, budget, tok):
    covered, used = set(), 0
    for r in results:                                  # already sorted by rank
        toks = [t for t in tok.span(r) if t not in covered]
        take = toks[: max(0, budget - used)]           # truncate at last unit
        covered.update(take); used += len(take)
        if used >= budget:
            break
    gold_toks = set().union(*(tok.span(g) for g in gold))
    return len(gold_toks & covered) / len(gold_toks)
```

Token counting always uses the same tokenizer (Qwen3.5) across all systems, including baselines. Reference spans are in characters and converted to tokens only here (see [02-data-formats.md](02-data-formats.md#evaluation-set)).

## Secondary Metrics and Checks

| Metric | Where it applies |
| --- | --- |
| Stage 1 candidate recall (128 windows, ~12K tokens), compared against chunk RAG at 12K tokens | From M2 onward |
| Stage 1.5 recall (48 windows) vs direct 128 windows | G2 |
| Span recall@k with 50% coverage threshold | Literature comparison |
| Page recall@k, nDCG@10 | Figures, ViDoRe |
| All-hops recall at 4K tokens | Multi-hop, G6 |
| Recall curve on nested corpora (1M, 10M, 50M) | Calibration, G3 |
| Hidden-state norms at layers 8–16 | M0, excluded-token decision |
| p50 and p95 latency per stage | G2, G4, G6 |
| Bytes per token, seconds per page during ingestion | G2, G4 |

## Comparing Two Systems

Two systems are **always compared on the same questions**, using paired bootstrap on the per-question metric difference.

```python
def paired_bootstrap(a, b, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    d = a - b                                   # one difference per question
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return BootstrapResult(mean=d.mean(), lo=lo, hi=hi)

def decide(res, margin):
    if res.lo > 0:                       return "beats"
    if res.hi < 0:                       return "loses"
    if -margin <= res.lo and res.hi <= margin:  return "tie"
    return "inconclusive"
```

- **Beats**: the 95% CI of the difference excludes zero, in favor of the system.
- **Tie**: the interval lies entirely within ±margin (provisional ±3 points at 2K tokens; finalized at end of M0).
- **Inconclusive**: neither condition holds. Decide on the larger synthetic dev set; the real set remains for confirmation.
- For binary metrics (recall@k, "all hops covered"), McNemar's test may also be used; bootstrap remains the gate rule.
- Per-category numbers are always reported, though tables and figures (40 questions each, ~±15-point CI) are directional: G5 also uses the synthetic dev set.

## Sets and Their Use

| Set | Contents | Use | Who touches it |
| --- | --- | --- | --- |
| Real (`real.jsonl`) | 280 manually annotated questions on `test` documents | Gates only | Final evaluation |
| Real dev | Questions on `dev` documents, if present | Threshold and margin tuning | End of M0, M3 |
| Synthetic dev (`dev_synth.jsonl`) | Synthetic questions on `dev` documents, a few thousand | Daily iteration, inconclusive cases | Every sprint |
| Public | LongBench QA, LongMemEval, CLIPPER, BEIR, BRIGHT, LIMIT, ViDoRe; HotpotQA, 2WikiMQA, MuSiQue | Literature comparison, weak spots | M1, M3, M5, M6 |

Rules:

- The real set is never used to tune hyperparameters. Its numbers are inspected only at gates, to avoid overfitting to it.
- An automated test verifies that no `doc_id` from the real set appears in training data.
- Every gate uses the same `index_version` for all compared systems when they share an index.

## Nested Corpora and Scaling Curve

1. Build 1M ⊂ 10M ⊂ 50M tokens with `cr.data.corpora.build_nested()`.
2. Questions are identical at every scale; answer documents are present at every scale.
3. Only distractors of the same document type and language are added.
4. The curve plots recall at 2K tokens (and candidate recall) vs scale. If it drops, scores are not comparable across documents: that is a calibration issue, not difficulty, because everything else is constant.

## Baselines

| Baseline | Implementation | Notes |
| --- | --- | --- |
| Whole-document and chunk BM25 | `cr.eval.baselines.bm25` with `bm25s` | Italian stemming (V9) |
| Chunk RAG + reranker | Qwen3-Embedding-0.6B on 512-token chunks, Qwen3-Reranker-0.6B on top 50 | 64-token overlap chunks (provisional) |
| Late chunking | jina-embeddings-v3 (mean pooling, 8,192-token context), pooled per layout block, "long" variant with overlapping windows | Not with Qwen3-Embedding (last-token pooling). License TO VERIFY (V10): research use |
| Multi-vector | GTE-ModernColBERT on chunks, with PyLate | V11 |
| In-context QRRetriever | Qwen3.5-0.8B, M1 QRHeads, document + question in the same context | Single-document ceiling: compared only on localization inside the right document |
| "Block-averaged keys" variant | Same indexer, mean-pooled keys per block | M3 ablation: isolates granularity at fixed model |

Baselines are evaluated with the same `cr.eval.runner` and write the same `per_question.jsonl`.

## Latency

- Measured with `bench/latency.py`: 200 synthetic dev questions, 20 warmup discarded, GPU idle (no other processes), `torch.cuda.synchronize()` before every timestamp.
- Report p50 and p95 per stage and total, plus peak VRAM.
- Every measurement records PCIe link width and generation (V8) and whether the downstream generator was loaded on the same GPU.
