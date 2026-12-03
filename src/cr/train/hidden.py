"""Layer-L hidden states saved to disk for fast evaluation (M3-S10-T4).

Format (``data/hidden/<backbone>-L<L>/``)::

    <doc_id>.npy           uint16 [N, 1024]: raw bfloat16 bits (numpy lacks bf16)
    <doc_id>.offsets.npy   int32  [N, 2]: character [start, end) of each token in text.txt
    manifest.json          revision, L, dtype, windows, n_token, and per-doc sha256

Tokens match full-document tokenization (``cr.train.data.tokenize_document``);
for documents longer than one window, the forward pass uses overlapping windows
and keeps one copy per token (from the earlier window, which has more left context
under causal attention).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HIDDEN = 1024
ON_DISK_DTYPE = "uint16 (bfloat16 bits), shape [n_token, 1024]; torch: view(torch.bfloat16)"


def window_plan(n: int, window: int, overlap: int) -> list[tuple[int, int, int]]:
    """``[(start, end, keep_from)]``: forward windows; keep ``[keep_from, end)``.

    Single window when ``n <= window``. Otherwise each subsequent window starts
    ``overlap`` tokens before the previous end and keeps only newly seen tokens.
    Kept slices partition ``[0, n)`` with no gaps or duplicates.
    """
    if window <= overlap:
        raise ValueError("window must exceed overlap")
    if n <= 0:
        return []
    out = [(0, min(window, n), 0)]
    while out[-1][1] < n:
        prev_end = out[-1][1]
        start = prev_end - overlap
        out.append((start, min(start + window, n), prev_end))
    return out


def sha256_file(p: str | Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def write_npy_atomic(dest: Path, array: np.ndarray) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, array)
    tmp.replace(dest)


def read_manifest(directory: str | Path) -> dict:
    p = Path(directory) / "manifest.json"
    return json.loads(p.read_text("utf-8")) if p.is_file() else {}


def write_manifest(directory: str | Path, manifest: dict) -> None:
    p = Path(directory) / "manifest.json"
    tmp = p.with_name("manifest.json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(p)


def read_offsets(directory: str | Path, doc_id: str) -> np.ndarray:
    """``int32 [N, 2]`` character offsets for each document token."""
    return np.load(Path(directory) / f"{doc_id}.offsets.npy")


def read_hidden(directory: str | Path, doc_id: str, *, mmap: bool = True):
    """``uint16 [N, 1024]`` (memory-mapped when ``mmap``); convert with ``to_torch_bf16``."""
    return np.load(Path(directory) / f"{doc_id}.npy", mmap_mode="r" if mmap else None)


def to_torch_bf16(bits: np.ndarray, device=None):
    """bfloat16 tensor [N, 1024] from uint16 bits (copied because mmap is read-only)."""
    import torch

    t = torch.from_numpy(np.array(bits, dtype=np.uint16)).view(torch.bfloat16)
    return t.to(device) if device is not None else t


def from_torch_bf16(h) -> np.ndarray:
    """uint16 bits [N, 1024] from a bfloat16 tensor (CPU or GPU)."""
    import torch

    assert h.dtype == torch.bfloat16, h.dtype
    return h.detach().contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
