"""Strumenti comuni alle sonde 6 (logit lens lato domanda) e 4 (likelihood causale): PREREG
``runs/2026-11-27-sonde-meccanismi/PREREG.md`` §2-§4 e addendum §8 (nome ``sonda6_`` solo per il glob richiesto).

* coppie di train congelate (SHA-256 verificato prima di ogni numero), ricostruzione degli ID token delle finestre
  dal testo del documento (coordinate globali -> locali con ``coppie.meta.json``, offset di carattere verificati);
* vista di 96 token di una finestra qualsiasi (le finestre RRF di dev1 sono spesso piu' corte: 50% < 96);
* modello Qwen3.5-0.8B a 24 layer CON testa tied (il ``Backbone`` del repo la scarta), guardia GPU come nella sonda 3;
* statistiche (accuratezza a coppie con pareggi 0,5, bootstrap per documento).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

COPPIE = RADICE / "runs/2026-11-27-sonde-meccanismi/coppie.jsonl"
COPPIE_META = RADICE / "runs/2026-11-27-sonde-meccanismi/coppie.meta.json"
SHA_COPPIE = "450c6eab562437696b8cd4d539d355f1a565fd7db968b83337d227d299cf1f7f"
NEGATIVI = ("neg_bm25", "neg_head", "neg_casuale", "neg_altro_doc")
FINESTRA = 96
SOGLIA_BASSA_SOVRAPPOSIZIONE = 0.25  # sovrapposizione_lessicale (domanda, finestra positiva) <= 0,25: 39% delle coppie
N_BOOT = 2000


# ------------------------------------------------------------------------------------------- coppie


def verifica_sha() -> str:
    sha = hashlib.sha256(COPPIE.read_bytes()).hexdigest()
    if sha != SHA_COPPIE:
        raise SystemExit(f"coppie.jsonl modificato: {sha}")
    return sha


def carica_coppie() -> tuple[list[dict], dict]:
    verifica_sha()
    righe = [json.loads(r) for r in COPPIE.read_text("utf-8").splitlines() if r.strip()]
    meta = json.loads(COPPIE_META.read_text("utf-8"))
    assert meta["sha256_coppie_jsonl"] == SHA_COPPIE and len(righe) == 300
    return righe, meta


def sovrapposta(x: dict | None, pos: dict) -> bool:
    """La finestra ``x`` si sovrappone (in token) alla finestra positiva, stesso documento."""
    return bool(x and x["doc"] == pos["doc"] and x["a"] < pos["b"] and pos["a"] < x["b"])


class Documenti:
    """Token di documenti interi (tokenizzazione del repo, ``tokenizza_documento``), con cache in memoria."""

    def __init__(self, tok):
        self.tok = tok
        self._c: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, doc_id: str) -> tuple[np.ndarray, np.ndarray]:
        if doc_id not in self._c:
            from ar.train import data as D

            self._c[doc_id] = D.tokenizza_documento(self.tok, D.leggi_testo(doc_id))
        return self._c[doc_id]

    def ids(self, doc_id: str) -> np.ndarray:
        return self.get(doc_id)[0]


def vista(a: int, b: int, n_doc: int, lung: int = FINESTRA) -> tuple[int, int]:
    """Finestra locale ``[a, b)`` portata a ``lung`` token centrati sul centro (clip ai bordi del documento).

    Le finestre di 96 token restano invariate; quelle piu' corte (pezzi BM25 delle liste RRF) si estendono
    attorno al loro centro, come le finestre delle coppie.
    """
    if n_doc <= lung:
        return 0, n_doc
    c = (a + b) / 2.0
    s = int(round(c - lung / 2.0))
    s = max(0, min(s, n_doc - lung))
    return s, s + lung


def ids_finestra_coppia(docs: Documenti, meta: dict, w: dict) -> np.ndarray:
    """ID token della finestra ``w`` di una coppia (``a``/``b`` globali -> locali), con controllo dei caratteri."""
    i = meta["doc_ids"].index(w["doc"])
    s = meta["limiti"][i]
    a, b = w["a"] - s, w["b"] - s
    ids, off = docs.get(w["doc"])
    assert 0 <= a < b <= len(ids) and b - a == FINESTRA, (w, a, b, len(ids))
    assert int(off[a, 0]) == w["c0"] and int(off[b - 1, 1]) == w["c1"], f"offset diversi: {w}"
    return ids[a:b]


# ------------------------------------------------------------------------------------------- statistiche


def acc_coppia(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """1 se il positivo batte il negativo, 0,5 se pari, 0 altrimenti."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return (pos > neg).astype(float) + 0.5 * (pos == neg)


def bootstrap_cluster(valori, cluster, seed: int = 0, n_boot: int = N_BOOT):
    """Media e IC 95% (percentile), ricampionamento dei cluster (documenti)."""
    valori = np.asarray(valori, float)
    if len(valori) == 0:
        return None
    ud, inv = np.unique(np.asarray(cluster), return_inverse=True)
    s = np.bincount(inv, weights=valori, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(valori.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(x, scala: float = 100.0) -> str:
    if x is None:
        return "-"
    return f"{scala * x[0]:6.2f} [{scala * x[1]:6.2f};{scala * x[2]:6.2f}]"


def hash_stabile(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


# ------------------------------------------------------------------------------------------- modello e GPU


def guardia_gpu(chi: str) -> None:
    """Come nella sonda 3 (``rifiuta_se_strata`` darebbe un falso positivo per la porta 8080 di un server di file)."""
    from sonda3_stati import guardia_gpu as g

    g(chi)


def carica_lm():
    """``(modello a 24 layer con lm_head tied, tokenizer)``, bf16, GPU, sdpa. Offline."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import ar

    cfg = ar.config.load(RADICE / "configs", verbose=False)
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


def priorita_letta() -> str:
    from sistema_finale import _priorita_processo

    return _priorita_processo()


class Log:
    """Stampa e scrive su file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()
