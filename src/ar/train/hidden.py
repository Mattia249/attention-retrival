"""Hidden state del layer L salvati su disco per la valutazione rapida (M3-S10-T4).

Formato (``data/hidden/<backbone>-L<L>/``)::

    <doc_id>.npy           uint16 [N, 1024]: i BIT di bfloat16 (numpy non ha bf16)
    <doc_id>.offsets.npy   int32  [N, 2]: caratteri [inizio, fine) di ogni token in text.txt
    manifest.json          revisione, L, dtype, finestre, n_token e sha256 per documento

I token sono quelli della tokenizzazione del documento INTERO (``ar.train.data.tokenizza_
documento``); per i documenti piu' lunghi di una finestra il forward si fa a finestre con
sovrapposizione e nel file resta una sola copia di ogni token: quella della finestra
precedente (ha piu' contesto a sinistra, l'attenzione e' causale).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HIDDEN = 1024
DTYPE_SU_DISCO = "uint16 (bit di bfloat16), forma [n_token, 1024]; torch: view(torch.bfloat16)"


def piano_finestre(n: int, finestra: int, sovrapposizione: int) -> list[tuple[int, int, int]]:
    """``[(inizio, fine, tieni_da)]``: finestre del forward; si tiene ``[tieni_da, fine)``.

    Una sola finestra se ``n <= finestra``. Altrimenti la successiva comincia
    ``sovrapposizione`` token prima della fine della precedente e tiene solo i token nuovi.
    Le parti tenute coprono ``[0, n)`` senza buchi ne' duplicati.
    """
    if finestra <= sovrapposizione:
        raise ValueError("la finestra deve superare la sovrapposizione")
    if n <= 0:
        return []
    out = [(0, min(finestra, n), 0)]
    while out[-1][1] < n:
        fine_prec = out[-1][1]
        inizio = fine_prec - sovrapposizione
        out.append((inizio, min(inizio + finestra, n), fine_prec))
    return out


def sha256_file(p: str | Path, blocco: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        while chunk := f.read(blocco):
            h.update(chunk)
    return h.hexdigest()


def scrivi_npy_atomico(destinazione: Path, array: np.ndarray) -> None:
    tmp = destinazione.with_name(destinazione.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, array)
    tmp.replace(destinazione)


def leggi_manifest(cartella: str | Path) -> dict:
    p = Path(cartella) / "manifest.json"
    return json.loads(p.read_text("utf-8")) if p.is_file() else {}


def scrivi_manifest(cartella: str | Path, manifest: dict) -> None:
    p = Path(cartella) / "manifest.json"
    tmp = p.with_name("manifest.json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(p)


def leggi_offsets(cartella: str | Path, doc_id: str) -> np.ndarray:
    """``int32 [N, 2]`` caratteri di ogni token del documento."""
    return np.load(Path(cartella) / f"{doc_id}.offsets.npy")


def leggi_hidden(cartella: str | Path, doc_id: str, *, mmap: bool = True):
    """``uint16 [N, 1024]`` (memory-map se ``mmap``); ``a_torch_bf16`` lo converte."""
    return np.load(Path(cartella) / f"{doc_id}.npy", mmap_mode="r" if mmap else None)


def a_torch_bf16(bit: np.ndarray, device=None):
    """Tensore bfloat16 [N, 1024] dai bit uint16 (copia: la memory-map non e' scrivibile)."""
    import torch

    t = torch.from_numpy(np.array(bit, dtype=np.uint16)).view(torch.bfloat16)
    return t.to(device) if device is not None else t


def da_torch_bf16(h) -> np.ndarray:
    """Bit uint16 [N, 1024] da un tensore bfloat16 (CPU o GPU)."""
    import torch

    assert h.dtype == torch.bfloat16, h.dtype
    return h.detach().contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
