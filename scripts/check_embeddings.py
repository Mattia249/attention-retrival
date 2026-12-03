#!/usr/bin/env python
"""V10, V11, V12: embedding baselines (docs/fasi/M0-fondamenta.md).

- **V10** jina-embeddings-v3: late chunking on a ~6K-token document, one vector
  per block, 8,192-token context, `retrieval.passage` adapter, recorded license.
- **V11** PyLate with GTE-ModernColBERT: indexing and search over 100 chunks.
- **V12** Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B: documented prompts and
  instructions; search and reranking over 100 chunks with a known example on top.

Fixtures come from ``scripts/prepare_queue.py`` (real corpus blocks): 100 chunks,
one ~6K-token document with block spans, and queries with expected blocks. Model
weights are prefetched there so the GPU window only computes.

Usage::

    python scripts/check_embeddings.py --device cuda
    python scripts/check_embeddings.py --only v11 --device cpu
    python scripts/check_embeddings.py --min-free-gib 6

Writes ``runs/<date>-embeddings/`` (``REPORT.md``, ``embeddings.json``) and appends
sections V10/V11/V12 to ``runs/<date>-checks/REPORT.md``. Exits **3** if free GPU
memory is insufficient.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

FIXTURES = ROOT / "data" / "fixtures"
TASK_V10 = "retrieval.passage"
MARKERS = {
    "V10": "<!-- checks-v10 -->",
    "V11": "<!-- checks-v11 -->",
    "V12": "<!-- checks-v12 -->",
}
JINA = "jinaai/jina-embeddings-v3"
GTE = "lightonai/GTE-ModernColBERT-v1"
QWEN_EMB = "Qwen/Qwen3-Embedding-0.6B"
QWEN_RERANK = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"


def load_fixtures() -> tuple[list[dict], dict, list[dict]]:
    chunks = [json.loads(r) for r in (FIXTURES / "chunk100.jsonl").read_text("utf-8").splitlines() if r]
    doc6k = json.loads((FIXTURES / "doc6k.json").read_text("utf-8"))
    queries = [json.loads(r) for r in (FIXTURES / "query.jsonl").read_text("utf-8").splitlines() if r]
    return chunks, doc6k, queries


def read_licenses() -> dict:
    """Model licenses read from ``prepare_queue`` record (V10: record license)."""
    out: dict[str, dict] = {}
    candidates = sorted(
        list((ROOT / "runs").glob("*-prepare-queue")) + list((ROOT / "runs").glob("*-prepara-coda")),
        key=lambda p: p.name,
        reverse=True,
    )
    for folder in candidates:
        plan_file = folder / "plan.json"
        if not plan_file.is_file():
            plan_file = folder / "piano.json"
        if plan_file.is_file():
            data = json.loads(plan_file.read_text("utf-8"))
            weights = data.get("weights") if "weights" in data else data.get("pesi", [])
            for r in weights:
                model_name = r.get("model") or r.get("modello")
                if model_name:
                    out[model_name] = {
                        "license": r.get("license") if "license" in r else r.get("licenza"),
                        "license_tags": (
                            r.get("license_tags") if "license_tags" in r else r.get("licenze_tag")
                        ),
                        "gated": r.get("gated"),
                        "gib": r.get("gib"),
                    }
            break
    return out


def v10(device: str, dtype: str) -> dict:
    """jina-embeddings-v3 late chunking: one vector per block of the 6K-token document."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    _chunks, doc6k, queries = load_fixtures()
    doc6k_tokens = doc6k.get("tokens") if "tokens" in doc6k else doc6k["token"]
    doc6k_text = doc6k.get("text") if "text" in doc6k else doc6k["testo"]
    doc6k_blocks = doc6k.get("blocks") if "blocks" in doc6k else doc6k["blocchi"]
    record = {
        "check": "V10",
        "title": "jina-embeddings-v3: late chunking, adapter, context, license",
        "model": JINA,
        "document": {
            "doc_id": doc6k["doc_id"],
            "tokens": doc6k_tokens,
            "blocks": len(doc6k_blocks),
        },
        "license": read_licenses().get(JINA, {}),
        "task_used": TASK_V10,
    }
    tok = AutoTokenizer.from_pretrained(JINA, trust_remote_code=True)
    loaded = None
    for extra in _dtype_variants(torch):
        try:
            loaded = AutoModel.from_pretrained(JINA, trust_remote_code=True, **extra)
            record["load_dtype"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"load_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    model = loaded.to(device)
    model.eval()
    record["max_context"] = int(
        getattr(model.config, "max_position_embeddings", 0)
        or getattr(tok, "model_max_length", 0)
        or 0
    )
    record["required_context"] = 8192
    adaptations = list(getattr(model, "_lora_adaptations", []) or [])
    record["adapters"] = adaptations
    record["adapter_used"] = TASK_V10 if TASK_V10 in adaptations else None
    prefix = (getattr(model, "_task_instructions", {}) or {}).get(TASK_V10, "")
    record["instruction_prefix"] = prefix

    def encode(sentences, task, model=model):
        return model.encode(sentences, task=task, convert_to_numpy=True, batch_size=1)

    # Verify adapter actually takes effect: same sentence with vs without task -> different vectors
    probe = "Pluto is a dwarf planet in the Kuiper belt."
    with_task, without_task = encode([probe], TASK_V10)[0], encode([probe], None)[0]
    record["adapter_cos_with_vs_without"] = round(float(np.dot(with_task, without_task)), 4)
    record["adapter_applied"] = record["adapter_cos_with_vs_without"] < 0.999

    # Late chunking: token embeddings of the full document (with adapter and task prefix,
    # BEFORE pooling), then average tokens per block; blocks are matched by character span
    # (token_start/end in the fixture are Qwen tokens, not XLM-R).
    enc = tok(prefix + doc6k_text, return_offsets_mapping=True, add_special_tokens=True)
    offsets = np.asarray(enc["offset_mapping"])
    record["jina_tokens"] = int(len(offsets))
    record["within_8192_context"] = bool(len(offsets) <= 8192)
    # `encode(output_value="token_embeddings")` is not implemented in jina remote code
    # (NotImplementedError): run the underlying forward pass directly with adapter_mask.
    inputs = tok(
        prefix + doc6k_text, return_tensors="pt", truncation=True, max_length=8192
    ).to(device)
    mask = torch.full(
        (1,), model._adaptation_map[TASK_V10], dtype=torch.int32, device=device
    )
    with torch.inference_mode():
        token_emb = model(**inputs, adapter_mask=mask)[0][0].float().cpu().numpy()
    record["token_embedding_shape"] = list(token_emb.shape)
    record["token_embeddings_aligned"] = bool(token_emb.shape[0] == len(offsets))
    vectors, missing, pos = [], 0, 0
    for b in doc6k_blocks:
        start = doc6k_text.find(b["text"], pos)
        if start < 0:
            start = doc6k_text.find(b["text"])
        if start < 0:
            missing += 1
            vectors.append(np.zeros(token_emb.shape[1], dtype="float32"))
            continue
        pos = start + len(b["text"])
        a, z = start + len(prefix), start + len(prefix) + len(b["text"])
        # Tokens with at least one character in the block (special tokens have offset 0,0)
        inside = (offsets[:, 1] > a) & (offsets[:, 0] < z) & (offsets[:, 1] > offsets[:, 0])
        vectors.append(
            token_emb[: len(offsets)][inside].mean(axis=0)
            if inside.any()
            else np.zeros(token_emb.shape[1], dtype="float32")
        )
    record["missing_blocks"] = missing
    record["encoding_used"] = (
        "late chunking: full-document forward with adapter retrieval.passage "
        "(adapter_mask) and task prefix, BEFORE pooling, + token mean per "
        "block (character span)"
    )
    vectors = [np.asarray(v, dtype="float32") for v in vectors]
    n_blocks = len(doc6k_blocks)
    record["n_vectors"] = len(vectors)
    record["blocks"] = n_blocks
    record["vectors_per_block"] = len(vectors) == n_blocks and missing == 0
    record["dim"] = list(vectors[0].shape) if vectors else None
    mat = np.stack(vectors)
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    sim = mat @ mat.T
    n = sim.shape[0]
    record["mean_block_similarity"] = round(
        float((sim.sum() - np.trace(sim)) / max(1, n * n - n)), 4
    )

    # Retrieval sanity check: query (retrieval.query adapter) should retrieve the expected block
    block_ids = [b["block_id"] for b in doc6k_blocks]
    ranks = []
    for q in queries:
        if q.get("doc_id") != doc6k["doc_id"] or q.get("block_id") not in block_ids:
            continue
        v = encode([q["query"]], "retrieval.query")[0]
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        order = np.argsort(-(mat @ v))
        ranks.append(int([block_ids[i] for i in order].index(q["block_id"])))
    record["queries_evaluated"] = len(ranks)
    record["expected_block_ranks"] = ranks
    record["expected_in_top3"] = sum(r < 3 for r in ranks)
    record["query_tokens"] = len(tok(queries[0]["query"]).input_ids)
    record["context_ok"] = record["max_context"] >= 8192
    record["status"] = (
        "CLOSED"
        if record["vectors_per_block"]
        and record["context_ok"]
        and record["adapter_applied"]
        and record["token_embeddings_aligned"]
        and record["within_8192_context"]
        else "OPEN"
    )
    record["outcome"] = (
        f"late chunking over {doc6k_tokens:,} tokens: {len(vectors)} vectors for {n_blocks} "
        f"blocks ({record['encoding_used']}); context {record['max_context']} tokens "
        f"(required 8,192: {record['context_ok']}); license "
        f"{record['license'].get('license')}; adapter {record['adapter_used']} applied: "
        f"{record['adapter_applied']} (cos with/without {record['adapter_cos_with_vs_without']}); "
        f"queries with expected block in top-3: {record['expected_in_top3']}/{record['queries_evaluated']}"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def _dtype_variants(torch) -> list[dict]:
    """transformers 5 uses `dtype`; older remote code expects `torch_dtype` (V10)."""
    fp16 = getattr(torch, "float16", torch.float32)
    return [{"dtype": fp16}, {"torch_dtype": fp16}, {}]


def _maxsim(q_mat, p_mat) -> float:
    """ColBERT MaxSim: sum over query tokens of the maximum dot product."""
    import torch

    def cpu(x):
        return x.cpu() if hasattr(x, "cpu") else x

    q = torch.as_tensor(cpu(q_mat), dtype=torch.float32)
    p = torch.as_tensor(cpu(p_mat), dtype=torch.float32)
    if q.dim() == 3:
        q = q[0]
    if p.dim() == 3:
        p = p[0]
    return float((q @ p.T).max(dim=1).values.sum())


def v11(device: str) -> dict:
    """PyLate + GTE-ModernColBERT on 100 chunks: indexing and search."""
    import numpy as np
    import torch
    from pylate import models as pylate_models

    chunks, _doc6k, queries = load_fixtures()
    record = {
        "check": "V11",
        "title": "PyLate with GTE-ModernColBERT",
        "model": GTE,
        "licenses": {GTE: read_licenses().get(GTE, {})},
    }
    t0 = time.perf_counter()
    model = None
    for extra in _dtype_variants(torch):
        try:
            model = pylate_models.ColBERT(
                GTE, device=device, model_kwargs={**extra} if extra else None
            )
            record["load_dtype"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"load_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    texts = [c["text"] for c in chunks]
    reps = model.encode(
        texts, is_query=False, batch_size=16, convert_to_numpy=False, output_value="token_embeddings"
    )
    q_reps = model.encode(
        [q["query"] for q in queries],
        is_query=True,
        batch_size=16,
        convert_to_numpy=False,
        output_value="token_embeddings",
    )
    seconds = round(time.perf_counter() - t0, 1)

    scores = [_maxsim(q_reps[0], r) for r in reps]
    scoring_via = "manual maxsim (token-wise dot product)"
    record["top3_query0"] = [
        [chunks[i]["doc_id"], chunks[i]["block_id"]] for i in np.argsort(scores)[::-1][:3]
    ]
    record["chunks_indexed"] = len(reps)
    record["pylate_api"] = (
        "pylate 1.6 exposes pylate.models.ColBERT/Dense and .encode(is_query=...); "
        ".score is absent: MaxSim computed manually"
    )

    hits = []
    for i, q in enumerate(queries[:5]):
        scores_q = [_maxsim(q_reps[i], r) for r in reps]
        top = int(np.argmax(scores_q))
        hits.append(
            {
                "query": q["query"][:60],
                "expected": [q["doc_id"], q["block_id"]],
                "got": [chunks[top]["doc_id"], chunks[top]["block_id"]],
                "at_top": (chunks[top]["doc_id"], chunks[top]["block_id"])
                == (q["doc_id"], q["block_id"]),
                "score": round(float(scores_q[top]), 3),
            }
        )
    record.update(
        {
            "chunks_indexed": len(reps),
            "queries": len(q_reps),
            "seconds": seconds,
            "scoring_via": scoring_via,
            "token_dim": list(reps[0].shape),
            "hits": hits,
            "at_top_count": sum(1 for c in hits if c["at_top"]),
            "note": (
                "in-memory MaxSim search over 100 chunks; the real index (PLAID) requires "
                "pylate-custard, which is M2 work"
            ),
            "status": "CLOSED" if len(reps) >= 100 and any(c["at_top"] for c in hits) else "OPEN",
        }
    )
    record["outcome"] = (
        f"{len(reps)} chunks indexed in {seconds} s; MaxSim search "
        f"({scoring_via}); known example on top in {record['at_top_count']}/{len(hits)} queries"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def v12(device: str, dtype: str) -> dict:
    """Qwen3-Embedding + Qwen3-Reranker: documented prompts, search + rerank on 100 chunks."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    chunks, _doc6k, queries = load_fixtures()
    q0 = queries[0]
    record = {
        "check": "V12",
        "title": "Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B: prompt, search, rerank",
        "models": [QWEN_EMB, QWEN_RERANK],
        "licenses": {m: read_licenses().get(m, {}) for m in (QWEN_EMB, QWEN_RERANK)},
        "chunks_examined": len(chunks),
    }

    tok_emb = AutoTokenizer.from_pretrained(QWEN_EMB)
    tok_emb.padding_side = "left"
    for extra in _dtype_variants(torch):
        try:
            emb = AutoModel.from_pretrained(QWEN_EMB, **extra).to(device)
            record["embedding_dtype"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"load_emb_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    emb.eval()

    def last_nonpad(hidden, mask):
        flipped = mask.flip(1)
        offset = torch.argmax(flipped, dim=1)
        indices = mask.size(1) - 1 - offset
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), indices]

    def encode(texts: list[str], as_query: bool):
        if as_query:
            texts = [f"Instruct: {INSTRUCT}\nQuery: {t}" for t in texts]
        data = tok_emb(
            texts, padding=True, truncation=True, max_length=8192, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            out = emb(**data, output_hidden_states=True)
        v = last_nonpad(out.last_hidden_state, data["attention_mask"])
        return torch.nn.functional.normalize(v, dim=-1)

    q_vec = encode([q0["query"]], True)
    p_vecs = encode([c["text"] for c in chunks], False)
    sim = (p_vecs @ q_vec.T).squeeze(1).float().cpu().tolist()
    ranking = np.argsort(sim)[::-1].tolist()
    expected_pos = next(
        (
            i
            for i, idx in enumerate(ranking)
            if (chunks[idx]["doc_id"], chunks[idx]["block_id"]) == (q0["doc_id"], q0["block_id"])
        ),
        None,
    )
    top_k = [chunks[i] for i in ranking[:10]]

    tok_r = AutoTokenizer.from_pretrained(QWEN_RERANK)
    for extra in _dtype_variants(torch):
        try:
            rr = AutoModelForCausalLM.from_pretrained(QWEN_RERANK, **extra).to(device)
            record["reranker_dtype"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"load_rerank_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    rr.eval()
    id_yes = tok_r.convert_tokens_to_ids("yes")
    id_no = tok_r.convert_tokens_to_ids("no")

    def rerank_score(text: str) -> float:
        body = f"Instruct: {INSTRUCT}\nQuery: {q0['query']}\nPassage: {text}"
        message = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
        data = tok_r(message, return_tensors="pt", truncation=True, max_length=8192).to(device)
        with torch.no_grad():
            logit = rr(**data).logits[0, -1]
        vals = torch.stack([logit[id_yes], logit[id_no]])
        return float(torch.softmax(vals.float(), dim=0)[0])

    scores = [rerank_score(c["text"]) for c in top_k]
    rerank_order = list(np.argsort(scores)[::-1])
    reranked = [top_k[i] for i in rerank_order]

    record["prompt_query"] = f"Instruct: {INSTRUCT}\\nQuery: <query>"
    record["prompt_passage"] = "<passage without instruction>"
    record["prompt_rerank"] = "Instruct: ...\\nQuery: <query>\\nPassage: <passage> (yes/no logit)"
    record["pooling"] = "last token (last-token), L2-normalized"
    record["yes_no_token_ids"] = [int(id_yes), int(id_no)]
    record["embedding_top1"] = top_k[0]["text"][:80]
    record["embedding_expected_rank"] = expected_pos
    record["rerank_top1"] = reranked[0]["text"][:80]
    record["rerank_scores"] = [round(p, 4) for p in scores]
    record["known_example_top_embedding"] = expected_pos == 0
    record["known_example_top_rerank"] = (
        reranked[0]["doc_id"],
        reranked[0]["block_id"],
    ) == (q0["doc_id"], q0["block_id"])
    at_top = record["known_example_top_embedding"] or record["known_example_top_rerank"]
    record["status"] = "CLOSED" if at_top else "OPEN (known example not on top: review prompt)"
    record["outcome"] = (
        f"100 chunks: embedding search (known example at rank {expected_pos}), "
        f"yes/no logit rerank (on top: {record['known_example_top_rerank']}); "
        f"query prompt: {record['prompt_query']}"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def _section(r: dict) -> str:
    """Format a REPORT.md section for one check with its main numeric fields."""
    skip = ("outcome", "status", "title", "check", "seconds", "device")
    data = {k: v for k, v in r.items() if k not in skip}
    return "\n".join(
        [
            f"## {r.get('check')} — {r.get('title', '')}",
            f"- outcome: {r.get('outcome')}",
            f"- status: **{r.get('status')}** | seconds: {r.get('seconds')} | device: {r.get('device')}",
            f"- data: `{json.dumps(data, ensure_ascii=False)[:700]}`",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="v10,v11,v12")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=5.0,
        help="minimum free VRAM on GPU; exits with 3 below threshold",
    )
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("check_embeddings.py")  # Strata occupies the GPU: no parallel jobs

    for name in ("chunk100.jsonl", "doc6k.json", "query.jsonl"):
        if not (FIXTURES / name).is_file():
            print(
                f"missing fixture: data/fixtures/{name} (run scripts/prepare_queue.py)",
                file=sys.stderr,
            )
            return 2

    import torch

    device = a.device
    if device == "cuda":
        if not torch.cuda.is_available():
            device = "cpu"
        else:
            free = torch.cuda.mem_get_info()[0] / 2**30
            if free < a.min_free_gib:
                print(
                    f"GPU busy: {free:.1f} GiB free, need {a.min_free_gib} GiB "
                    "(rerun when GPU is free, or pass --device cpu)",
                    file=sys.stderr,
                )
                return 3

    selected = {x.strip().lower() for x in a.only.split(",") if x.strip()}
    results: list[dict] = []
    runners = {
        "v10": lambda: v10(device, a.dtype),
        "v11": lambda: v11(device),
        "v12": lambda: v12(device, a.dtype),
    }
    for name in ("v10", "v11", "v12"):
        if name not in selected:
            continue
        t0 = time.perf_counter()
        try:
            record = runners[name]()
        except Exception as e:
            record = {
                "check": name.upper(),
                "status": "OPEN",
                "outcome": f"{type(e).__name__}: {str(e)[:200]}",
            }
        record["seconds"] = round(time.perf_counter() - t0, 1)
        record["device"] = device
        results.append(record)
        print(f"{name.upper()}: {record['status']} — {record['outcome'][:120]}")

    import new_run

    run_dir = new_run.create_run("embeddings", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "embeddings.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Checks V10, V11, V12 (embedding baselines)",
                "",
                f"- command: `python scripts/check_embeddings.py --only {a.only} "
                f"--device {device} --dtype {a.dtype}`",
                f"- commit `{new_run.git_commit(ROOT)}` | fixtures in `data/fixtures/` "
                "(100 chunks, ~6K-token document, queries with expected block)",
                "",
            ]
            + [_section(r) for r in results]
            + ["Model licenses are recorded in the `licenses`/`license` field of each record.", ""]
        ),
        encoding="utf-8",
    )

    v_dir = new_run.create_run("checks", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    report = v_dir / "REPORT.md"
    text = report.read_text("utf-8") if report.is_file() else "# M0 Checks\n"
    for r in results:
        key = MARKERS.get(str(r.get("check", "")).upper())
        if not key:
            continue
        lines = [
            key,
            "",
            f"## {r.get('check')} ({r.get('title', '')})",
            "",
            f"- command: `python scripts/check_embeddings.py --only "
            f"{str(r.get('check')).lower()} --device {device}`",
            f"- outcome: {r.get('outcome')}",
            f"- status: **{r.get('status')}** | details: `runs/<date>-embeddings/REPORT.md`",
            "",
        ]
        text = new_run.replace_section(text, key, lines)
    report.write_text(text, encoding="utf-8")

    print(f"report: {run_dir / 'REPORT.md'}")
    closed = [r for r in results if str(r.get("status", "")).startswith("CLOSED")]
    return 0 if results and len(closed) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
