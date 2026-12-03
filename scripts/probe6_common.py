"""Shared utilities for probes 6 (query-side logit lens) and 4 (causal likelihood).

Ref: ``runs/2026-11-27-sonde-meccanismi/PREREG.md`` §2-§4 and addendum §8.

* frozen training pairs (SHA-256 verified before computing metrics), mapping global coordinates to
  document-local token IDs with verified character offsets;
* 96-token view around any window (clipped to document bounds);
* full 24-layer Qwen3.5-0.8B LM with tied ``lm_head``, sharing the probe-3 GPU guard;
* pairwise accuracy (0.5 on ties) and cluster bootstrap over documents.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PAIRS = ROOT / "runs/2026-11-27-sonde-meccanismi/coppie.jsonl"
PAIRS_META = ROOT / "runs/2026-11-27-sonde-meccanismi/coppie.meta.json"
PAIR_SHAS = "450c6eab562437696b8cd4d539d355f1a565fd7db968b83337d227d299cf1f7f"
NEGATIVES = ("neg_bm25", "neg_head", "neg_casuale", "neg_altro_doc")
WINDOW = 96
LOW_OVERLAP_THRESHOLD = 0.25
N_BOOT = 2000


def verify_sha() -> str:
    sha = hashlib.sha256(PAIRS.read_bytes()).hexdigest()
    if sha != PAIR_SHAS:
        raise SystemExit(f"coppie.jsonl modified: {sha}")
    return sha


def load_pairs() -> tuple[list[dict], dict]:
    verify_sha()
    rows = [json.loads(r) for r in PAIRS.read_text("utf-8").splitlines() if r.strip()]
    meta = json.loads(PAIRS_META.read_text("utf-8"))
    assert meta["sha256_coppie_jsonl"] == PAIR_SHAS and len(rows) == 300
    return rows, meta


def overlaps(x: dict | None, pos: dict) -> bool:
    """Return True if window ``x`` overlaps ``pos`` in token coordinates on the same doc."""
    return bool(x and x["doc"] == pos["doc"] and x["a"] < pos["b"] and pos["a"] < x["b"])


class Documents:
    """In-memory cache of document token IDs and character offsets via ``cr.train.data``."""

    def __init__(self, tok):
        self.tok = tok
        self._c: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, doc_id: str) -> tuple[np.ndarray, np.ndarray]:
        if doc_id not in self._c:
            from cr.train import data as D

            self._c[doc_id] = D.tokenize_document(self.tok, D.read_text(doc_id))
        return self._c[doc_id]

    def ids(self, doc_id: str) -> np.ndarray:
        return self.get(doc_id)[0]


def view(a: int, b: int, n_doc: int, length: int = WINDOW) -> tuple[int, int]:
    """Expand/shift local window ``[a, b)`` to ``length`` tokens centered around its midpoint."""
    if n_doc <= length:
        return 0, n_doc
    c = (a + b) / 2.0
    s = int(round(c - length / 2.0))
    s = max(0, min(s, n_doc - length))
    return s, s + length


def pair_window_ids(docs: Documents, meta: dict, w: dict) -> np.ndarray:
    """Slice local token IDs for global pair window ``w`` after verifying char offsets."""
    i = meta["doc_ids"].index(w["doc"])
    bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    s = bounds[i]
    a, b = w["a"] - s, w["b"] - s
    ids, off = docs.get(w["doc"])
    assert 0 <= a < b <= len(ids) and b - a == WINDOW, (w, a, b, len(ids))
    assert int(off[a, 0]) == w["c0"] and int(off[b - 1, 1]) == w["c1"], f"offset mismatch: {w}"
    return ids[a:b]


def pair_acc(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """1.0 if positive beats negative, 0.5 on tie, 0.0 otherwise."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return (pos > neg).astype(float) + 0.5 * (pos == neg)


def cluster_bootstrap(values, cluster, seed: int = 0, n_boot: int = N_BOOT):
    """Mean and 95% cluster-bootstrap percentile CI grouped by document."""
    values = np.asarray(values, float)
    if len(values) == 0:
        return None
    ud, inv = np.unique(np.asarray(cluster), return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(values.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(x, scale: float = 100.0) -> str:
    if x is None:
        return "-"
    return f"{scale * x[0]:6.2f} [{scale * x[1]:6.2f};{scale * x[2]:6.2f}]"


def stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def gpu_guard(caller: str) -> None:
    """Share probe-3 GPU guard (ignores port 8080 when used by an idle file server)."""
    from probe3_states import gpu_guard as _guard

    _guard(caller)


def load_lm():
    """Return ``(24-layer CausalLM with tied lm_head, tokenizer)``, bf16, CUDA, sdpa, offline."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import cr

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(
        cfg.backbone.model,
        revision=cfg.backbone.revision,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    assert len(m.model.layers) == 24, len(m.model.layers)
    return m, tok


def tied(m) -> bool:
    return m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()


def read_priority() -> str:
    from final_system import _process_priority

    return _process_priority()


class Log:
    """Print to stdout and append to log file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()
