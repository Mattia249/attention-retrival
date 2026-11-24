"""Quasi-duplicati tra documenti: firme MinHash su shingle di parole.

Serve prima dello split (docs/02 §Split per documento): due copie dello stesso testo
(traduzioni a parte) in split diversi fanno trapelare le domande del dev nel training,
e due contratti nati dallo stesso modello sono falsi negativi per l'InfoNCE.
Nessuna dipendenza oltre numpy.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

N_PERM = 128
SHINGLE = 5
_PRIMO = np.uint64((1 << 61) - 1)


def normalizza_testo(testo: str) -> list[str]:
    """Parole minuscole senza accenti né punteggiatura: l'estrazione cambia, il testo no."""
    t = unicodedata.normalize("NFKD", testo).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", t)


def _permutazioni(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_PRIMO) - 1, size=N_PERM, dtype=np.uint64)
    b = rng.integers(0, int(_PRIMO) - 1, size=N_PERM, dtype=np.uint64)
    return a, b


_A, _B = _permutazioni()


def firma(testo: str) -> np.ndarray | None:
    """Firma MinHash [N_PERM] uint64, o ``None`` se il testo è troppo corto per gli shingle."""
    parole = normalizza_testo(testo)
    if len(parole) < SHINGLE + 5:
        return None
    hashes = {
        int.from_bytes(
            hashlib.blake2b(" ".join(parole[i : i + SHINGLE]).encode(), digest_size=8).digest(),
            "little",
        )
        for i in range(len(parole) - SHINGLE + 1)
    }
    h = np.fromiter(hashes, dtype=np.uint64)
    # (a*h + b) mod 2^64: l'overflow di numpy è un hash universale sufficiente per questo uso
    with np.errstate(over="ignore"):
        grezzo = h[:, None] * _A[None, :] + _B[None, :]
    return grezzo.min(axis=0)


def similarita(firme: list[np.ndarray | None]) -> np.ndarray:
    """Matrice [n, n] della stima di Jaccard; 0 dove manca la firma."""
    n = len(firme)
    sim = np.zeros((n, n), dtype=np.float32)
    ok = [i for i, f in enumerate(firme) if f is not None]
    if not ok:
        return sim
    m = np.stack([firme[i] for i in ok])  # [k, N_PERM]
    for r, i in enumerate(ok):
        sim[i, ok] = (m == m[r]).mean(axis=1)
    np.fill_diagonal(sim, 1.0)
    return sim


def coppie_simili(
    firme: list[np.ndarray | None], soglia: float = 0.6
) -> list[tuple[int, int, float]]:
    """Coppie (i, j, j_stimato) con i < j sopra la soglia."""
    sim = similarita(firme)
    n = len(firme)
    return [
        (i, j, float(sim[i, j])) for i in range(n) for j in range(i + 1, n) if sim[i, j] >= soglia
    ]
