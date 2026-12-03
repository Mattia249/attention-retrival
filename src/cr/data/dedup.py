"""Near-duplicate detection across documents: MinHash signatures over word shingles.

Used prior to splitting (docs/02 §Document Splits): two copies of the same text
(aside from translations) in different splits leak dev questions into training,
and two contracts generated from the same template act as false negatives for InfoNCE.
No dependencies beyond numpy.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

N_PERM = 128
SHINGLE = 5
_PRIME = np.uint64((1 << 61) - 1)


def normalize_text(text: str) -> list[str]:
    """Lowercase words stripped of accents and punctuation: extraction varies, text does not."""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", t)


def _permutations(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_PRIME) - 1, size=N_PERM, dtype=np.uint64)
    b = rng.integers(0, int(_PRIME) - 1, size=N_PERM, dtype=np.uint64)
    return a, b


_A, _B = _permutations()


def signature(text: str) -> np.ndarray | None:
    """MinHash signature [N_PERM] uint64, or ``None`` if text is too short for shingles."""
    words = normalize_text(text)
    if len(words) < SHINGLE + 5:
        return None
    hashes = {
        int.from_bytes(
            hashlib.blake2b(" ".join(words[i : i + SHINGLE]).encode(), digest_size=8).digest(),
            "little",
        )
        for i in range(len(words) - SHINGLE + 1)
    }
    h = np.fromiter(hashes, dtype=np.uint64)
    # (a*h + b) mod 2^64: numpy overflow gives a sufficient universal hash here
    with np.errstate(over="ignore"):
        raw = h[:, None] * _A[None, :] + _B[None, :]
    return raw.min(axis=0)


def similarity(sigs: list[np.ndarray | None]) -> np.ndarray:
    """Matrix [n, n] of estimated Jaccard similarities; 0 where signature is missing."""
    n = len(sigs)
    sim = np.zeros((n, n), dtype=np.float32)
    ok = [i for i, f in enumerate(sigs) if f is not None]
    if not ok:
        return sim
    m = np.stack([sigs[i] for i in ok])  # [k, N_PERM]
    for r, i in enumerate(ok):
        sim[i, ok] = (m == m[r]).mean(axis=1)
    np.fill_diagonal(sim, 1.0)
    return sim


def similar_pairs(
    sigs: list[np.ndarray | None], threshold: float = 0.6
) -> list[tuple[int, int, float]]:
    """Pairs (i, j, estimated_jaccard) with i < j above threshold."""
    sim = similarity(sigs)
    n = len(sigs)
    return [
        (i, j, float(sim[i, j])) for i in range(n) for j in range(i + 1, n) if sim[i, j] >= threshold
    ]
