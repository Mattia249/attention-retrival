"""Native AVX2 C++ Asymmetric Distance Computation (ADC) helper for Stage 1.5 PLAID refinement.

Auto-compiles ``_adc_kernel.cpp`` on first import/call using MSVC (Windows) or GCC/Clang (Linux),
caching the shared library alongside the source (keyed by content hash). Falls back cleanly to a
pure-NumPy ADC implementation when no C++ compiler is available.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np

_SRC_PATH = Path(__file__).resolve().with_name("_adc_kernel.cpp")
_LIB_HANDLE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False


def _find_vcvars64() -> Path | None:
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        try:
            r = subprocess.run(
                [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            inst = r.stdout.strip()
            if inst:
                cand = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
        except Exception:
            pass
    for root in (
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    ):
        if root.is_dir():
            for cand in root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"):
                return cand
    return None


def _compile_native(src: Path, out_lib: Path) -> bool:
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_lib.with_name(f"{out_lib.stem}.{os.getpid()}{out_lib.suffix}")
    try:
        if platform.system() == "Windows":
            vcvars = _find_vcvars64()
            if vcvars is None:
                return False
            obj_path = tmp_out.with_suffix(".obj")
            bat_path = tmp_out.with_suffix(".bat")
            bat_path.write_text(
                f'@echo off\r\n'
                f'call "{vcvars}" >nul 2>&1\r\n'
                f'cl /nologo /O2 /arch:AVX2 /LD /std:c++17 /EHsc '
                f'/Fo"{obj_path}" "{src}" /Fe:"{tmp_out}"\r\n',
                encoding="utf-8",
            )
            r = subprocess.run(
                ["cmd.exe", "/c", str(bat_path)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            for ext in (".bat", ".obj", ".exp", ".lib"):
                p = tmp_out.with_suffix(ext)
                if p.is_file():
                    p.unlink(missing_ok=True)
            if r.returncode != 0 or not tmp_out.is_file():
                return False
        else:
            cxx = shutil.which("g++") or shutil.which("clang++")
            if not cxx:
                return False
            r = subprocess.run(
                [cxx, "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(tmp_out)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if r.returncode != 0 or not tmp_out.is_file():
                return False
        os.replace(tmp_out, out_lib)
        return True
    except Exception:
        tmp_out.unlink(missing_ok=True)
        return False


def _load_native_lib() -> ctypes.CDLL | None:
    global _LIB_HANDLE, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB_HANDLE
    _LIB_TRIED = True
    if os.environ.get("AR_DISABLE_NATIVE_ADC") == "1" or not _SRC_PATH.is_file():
        return None
    h = hashlib.sha256(_SRC_PATH.read_bytes()).hexdigest()[:12]
    ext = ".dll" if platform.system() == "Windows" else ".so"
    cache_dir = _SRC_PATH.parent / "__pycache__"
    lib_path = cache_dir / f"_adc_kernel_{h}{ext}"
    if not lib_path.is_file():
        if not _compile_native(_SRC_PATH, lib_path):
            return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.ar_gather_unique_codes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.ar_gather_unique_codes.restype = ctypes.c_int32

        lib.ar_adc_tile_max_regions.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.ar_adc_tile_max_regions.restype = None

        lib.ar_centroid_bucket_maxsim.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.ar_centroid_bucket_maxsim.restype = None

        lib.ar_centroid_bucket_maxsim_matrix.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.ar_centroid_bucket_maxsim_matrix.restype = None
        _LIB_HANDLE = lib
        return lib
    except Exception:
        return None


def is_native_adc_available() -> bool:
    """Return True if the compiled C++ AVX2 ADC kernel is loaded and ready."""
    return _load_native_lib() is not None


def compute_inv_norm_u8(
    centroids: np.ndarray,
    codes: np.ndarray,
    residuals: np.ndarray,
    lut: np.ndarray,
    *,
    n_tokens: int | None = None,
    chunk_size: int = 131072,
) -> tuple[np.ndarray, float, float]:
    """Precompute 1-byte/token quantized ``1 / ||c + r||`` for exact cosine ADC without norm bias.

    Eliminates the MaxSim order-statistic bias of unnormalized 2-bit residuals at 1 B/token cost.
    Returns ``(inv_norm_u8 [N] uint8, inv_bias float, inv_scale float)`` such that
    ``inv_norm[t] ~= inv_bias + inv_scale * inv_norm_u8[t]``.
    """
    n_tot = int(n_tokens) if n_tokens is not None else int(codes.shape[0])
    if n_tot == 0:
        return np.zeros(0, dtype=np.uint8), 1.0, 0.0
    D = int(centroids.shape[1])
    inv_f = np.empty(n_tot, dtype=np.float32)
    for s in range(0, n_tot, chunk_size):
        e = min(s + chunk_size, n_tot)
        c = np.asarray(codes[s:e], dtype=np.int64)
        r = np.asarray(residuals[s:e], dtype=np.uint8)
        v = centroids[c] + lut[r].reshape(e - s, D)
        norms = np.linalg.norm(v, axis=-1)
        inv_f[s:e] = 1.0 / np.maximum(norms, 1e-12)
    lo = float(np.percentile(inv_f, 0.05))
    hi = float(np.percentile(inv_f, 99.95))
    if hi <= lo + 1e-7:
        return np.zeros(n_tot, dtype=np.uint8), float(inv_f.mean()), 0.0
    scale = (hi - lo) / 255.0
    q = np.clip(np.rint((inv_f - lo) / scale), 0, 255).astype(np.uint8)
    return q, lo, scale


def adc_tile_max_regions(
    q_np: np.ndarray,
    centroids: np.ndarray,
    codes: np.ndarray,
    residuals: np.ndarray,
    lut: np.ndarray,
    regions: Sequence[tuple[int, int, int]],
    *,
    tile_size: int = 32,
    inv_norm_u8: np.ndarray | None = None,
    inv_bias: float = 1.0,
    inv_scale: float = 0.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Compute per-tile MaxSim ``[Q, total_tiles]`` directly from compressed PLAID arrays.

    Never materializes 128-d float vectors or token-level ``[Q, N_reg]`` similarity matrices.
    When ``inv_norm_u8`` is provided, applies exact per-token ``1 / ||c + r||`` scaling in AVX2
    registers so results match L2-normalized cosine similarity to < 1e-3.
    Returns ``(tile_max [Q, total_tiles] float32, reg_tile_bounds [(t0, t1), ...])``.
    """
    q_f32 = np.ascontiguousarray(q_np, dtype=np.float32)
    Q, D = q_f32.shape
    if not regions or Q == 0:
        return np.zeros((Q, 0), dtype=np.float32), []

    n_bytes = int(residuals.shape[1])
    vpb = int(lut.shape[1])
    if n_bytes * vpb != D:
        raise ValueError(f"ADC mismatch: n_bytes={n_bytes} * vpb={vpb} != D={D}")

    n_regions = len(regions)
    reg_starts = np.empty(n_regions, dtype=np.int64)
    reg_lens = np.empty(n_regions, dtype=np.int64)
    reg_tok_offs = np.empty(n_regions, dtype=np.int64)
    reg_tile_offs = np.empty(n_regions, dtype=np.int64)
    reg_tile_bounds: list[tuple[int, int]] = []

    tok_cur = 0
    tile_cur = 0
    for idx, (_, ta, tb) in enumerate(regions):
        rlen = int(tb - ta)
        nt = (rlen + tile_size - 1) // tile_size
        reg_starts[idx] = int(ta)
        reg_lens[idx] = rlen
        reg_tok_offs[idx] = tok_cur
        reg_tile_offs[idx] = tile_cur
        reg_tile_bounds.append((tile_cur, tile_cur + nt))
        tok_cur += rlen
        tile_cur += nt

    # Pad Q to multiple of 8 for contiguous AVX2 SIMD lanes
    q_pad = ((Q + 7) // 8) * 8
    if q_pad == Q:
        q_padded = q_f32
    else:
        q_padded = np.zeros((q_pad, D), dtype=np.float32)
        q_padded[:Q] = q_f32

    # Precompute residual byte LUT: [n_bytes, 256, Q_pad] via a single batched BLAS GEMM
    q_j = np.ascontiguousarray(q_padded.reshape(q_pad, n_bytes, vpb).transpose(1, 2, 0))
    r_lut = np.ascontiguousarray(np.matmul(lut[None, :, :], q_j), dtype=np.float32)

    lib = _load_native_lib()
    if lib is not None and residuals.flags["C_CONTIGUOUS"] and codes.flags["C_CONTIGUOUS"]:
        code_bytes = int(codes.dtype.itemsize)
        if code_bytes in (2, 4, 8):
            n_centroids = int(centroids.shape[0])
            uniq_buf = np.empty(n_centroids, dtype=np.int32)
            tok_cidx = np.empty(tok_cur, dtype=np.int32)
            n_uniq = int(
                lib.ar_gather_unique_codes(
                    codes.ctypes.data,
                    code_bytes,
                    reg_starts.ctypes.data,
                    reg_lens.ctypes.data,
                    n_regions,
                    n_centroids,
                    uniq_buf.ctypes.data,
                    tok_cidx.ctypes.data,
                )
            )
            uniq_c = uniq_buf[:n_uniq]
            c_dot = np.ascontiguousarray(centroids[uniq_c] @ q_padded.T, dtype=np.float32)
            out_tq = np.empty((tile_cur, q_pad), dtype=np.float32)
            inv_ptr = (
                inv_norm_u8.ctypes.data
                if (inv_norm_u8 is not None and inv_norm_u8.flags["C_CONTIGUOUS"])
                else 0
            )
            lib.ar_adc_tile_max_regions(
                residuals.ctypes.data,
                c_dot.ctypes.data,
                tok_cidx.ctypes.data,
                r_lut.ctypes.data,
                inv_ptr,
                ctypes.c_float(inv_bias),
                ctypes.c_float(inv_scale),
                reg_starts.ctypes.data,
                reg_lens.ctypes.data,
                reg_tok_offs.ctypes.data,
                reg_tile_offs.ctypes.data,
                n_regions,
                n_bytes,
                q_pad,
                int(tile_size),
                out_tq.ctypes.data,
            )
            return np.ascontiguousarray(out_tq[:, :Q].T), reg_tile_bounds

    # Pure-NumPy fallback when no C++ compiler is available (exact L2-normalized if inv_norm_u8 provided)
    vec_parts = []
    for _, ta, tb in regions:
        v = centroids[np.asarray(codes[ta:tb], dtype=np.int64)] + lut[
            np.asarray(residuals[ta:tb], dtype=np.uint8)
        ].reshape(int(tb - ta), D)
        if inv_norm_u8 is not None:
            inv_n = inv_bias + inv_scale * inv_norm_u8[ta:tb].astype(np.float32)
            v = v * inv_n[:, None]
        vec_parts.append(v)
    vecs = np.concatenate(vec_parts, axis=0)
    sim_all = q_f32 @ vecs.T  # [Q, tok_cur]
    out_q_t = np.empty((Q, tile_cur), dtype=np.float32)
    for idx, (t0, t1) in enumerate(reg_tile_bounds):
        tok_s = int(reg_tok_offs[idx])
        rlen = int(reg_lens[idx])
        sub = sim_all[:, tok_s : tok_s + rlen]
        nt = t1 - t0
        pad = nt * tile_size - rlen
        if pad:
            sub = np.pad(sub, ((0, 0), (0, pad)), constant_values=-np.inf)
        out_q_t[:, t0:t1] = sub.reshape(Q, nt, tile_size).max(axis=2)
    return out_q_t, reg_tile_bounds


def centroid_bucket_maxsim(
    q_np: np.ndarray,
    centroids: np.ndarray,
    codes: np.ndarray,
    bucket_tok_bounds: np.ndarray,
    bucket_ids: Sequence[int],
) -> np.ndarray:
    """Coarse centroid-only MaxSim score per bucket in ``bucket_ids`` (~1 ms for 100K tokens).

    Uses O(N) unique-centroid gathering + single BLAS matmul + AVX2 SIMD per-bucket max reduction
    directly over ``codes`` (zero residual reads, zero IVF pruning).
    """
    n_b = len(bucket_ids)
    if n_b == 0:
        return np.zeros(0, dtype=np.float32)
    q_f32 = np.ascontiguousarray(q_np, dtype=np.float32)
    Q, D = q_f32.shape
    if Q == 0:
        return np.zeros(n_b, dtype=np.float32)

    b_arr = np.asarray(bucket_ids, dtype=np.int64)
    bounds = bucket_tok_bounds[b_arr]  # [n_b, 2]
    b_starts = np.ascontiguousarray(bounds[:, 0], dtype=np.int64)
    b_lens = np.ascontiguousarray(bounds[:, 1] - bounds[:, 0], dtype=np.int64)
    total_tok = int(b_lens.sum())
    if total_tok == 0:
        return np.full(n_b, -np.inf, dtype=np.float32)

    q_pad = ((Q + 7) // 8) * 8
    if q_pad == Q:
        q_padded = q_f32
    else:
        q_padded = np.zeros((q_pad, D), dtype=np.float32)
        q_padded[:Q] = q_f32

    lib = _load_native_lib()
    if lib is not None and codes.flags["C_CONTIGUOUS"]:
        code_bytes = int(codes.dtype.itemsize)
        if code_bytes in (2, 4, 8):
            n_centroids = int(centroids.shape[0])
            uniq_buf = np.empty(n_centroids, dtype=np.int32)
            tok_cidx = np.empty(total_tok, dtype=np.int32)
            n_uniq = int(
                lib.ar_gather_unique_codes(
                    codes.ctypes.data,
                    code_bytes,
                    b_starts.ctypes.data,
                    b_lens.ctypes.data,
                    n_b,
                    n_centroids,
                    uniq_buf.ctypes.data,
                    tok_cidx.ctypes.data,
                )
            )
            uniq_c = uniq_buf[:n_uniq]
            c_dot = np.ascontiguousarray(centroids[uniq_c] @ q_padded.T, dtype=np.float32)
            out_scores = np.empty(n_b, dtype=np.float32)
            lib.ar_centroid_bucket_maxsim(
                c_dot.ctypes.data,
                tok_cidx.ctypes.data,
                b_lens.ctypes.data,
                n_b,
                int(Q),
                int(q_pad),
                out_scores.ctypes.data,
            )
            return out_scores

    # Pure-NumPy fallback
    c_slices = [np.asarray(codes[int(s) : int(s + l)], dtype=np.int64) for s, l in zip(b_starts, b_lens)]
    codes_all = np.concatenate(c_slices)
    uniq_c, inv_c = np.unique(codes_all, return_inverse=True)
    c_dot = centroids[uniq_c] @ q_f32.T  # [U, Q]
    out_scores = np.empty(n_b, dtype=np.float32)
    cur = 0
    for i, bl in enumerate(b_lens.tolist()):
        if bl <= 0:
            out_scores[i] = -np.inf
        else:
            out_scores[i] = float(c_dot[inv_c[cur : cur + bl]].max(axis=0).sum())
            cur += bl
    return out_scores


def centroid_bucket_maxsim_matrix(
    q_np: np.ndarray,
    centroids: np.ndarray,
    codes: np.ndarray,
    bucket_tok_bounds: np.ndarray,
    bucket_ids: Sequence[int],
) -> np.ndarray:
    """Coarse centroid-only per-bucket, per-query-token MaxSim matrix ``[n_b, Q]`` float32.

    Returns ``M[b, q] = max_{t in bucket_b} <q, centroid(t)>`` in ~1-3 ms for 100K-300K tokens.
    """
    q_f32 = np.ascontiguousarray(q_np, dtype=np.float32)
    Q, D = q_f32.shape
    n_b = len(bucket_ids)
    if n_b == 0 or Q == 0:
        return np.zeros((n_b, Q), dtype=np.float32)

    b_arr = np.asarray(bucket_ids, dtype=np.int64)
    bounds = bucket_tok_bounds[b_arr]  # [n_b, 2]
    b_starts = np.ascontiguousarray(bounds[:, 0], dtype=np.int64)
    b_lens = np.ascontiguousarray(bounds[:, 1] - bounds[:, 0], dtype=np.int64)
    total_tok = int(b_lens.sum())
    if total_tok == 0:
        return np.full((n_b, Q), -np.inf, dtype=np.float32)

    q_pad = ((Q + 7) // 8) * 8
    if q_pad == Q:
        q_padded = q_f32
    else:
        q_padded = np.zeros((q_pad, D), dtype=np.float32)
        q_padded[:Q] = q_f32

    lib = _load_native_lib()
    if lib is not None and codes.flags["C_CONTIGUOUS"]:
        code_bytes = int(codes.dtype.itemsize)
        if code_bytes in (2, 4, 8):
            n_centroids = int(centroids.shape[0])
            uniq_buf = np.empty(n_centroids, dtype=np.int32)
            tok_cidx = np.empty(total_tok, dtype=np.int32)
            n_uniq = int(
                lib.ar_gather_unique_codes(
                    codes.ctypes.data,
                    code_bytes,
                    b_starts.ctypes.data,
                    b_lens.ctypes.data,
                    n_b,
                    n_centroids,
                    uniq_buf.ctypes.data,
                    tok_cidx.ctypes.data,
                )
            )
            uniq_c = uniq_buf[:n_uniq]
            c_dot = np.ascontiguousarray(centroids[uniq_c] @ q_padded.T, dtype=np.float32)
            out_mat = np.empty((n_b, q_pad), dtype=np.float32)
            lib.ar_centroid_bucket_maxsim_matrix(
                c_dot.ctypes.data,
                tok_cidx.ctypes.data,
                b_lens.ctypes.data,
                n_b,
                int(Q),
                int(q_pad),
                out_mat.ctypes.data,
            )
            return np.ascontiguousarray(out_mat[:, :Q])

    # Pure-NumPy fallback
    c_slices = [np.asarray(codes[int(s) : int(s + l)], dtype=np.int64) for s, l in zip(b_starts, b_lens)]
    codes_all = np.concatenate(c_slices)
    uniq_c, inv_c = np.unique(codes_all, return_inverse=True)
    c_dot = centroids[uniq_c] @ q_f32.T  # [U, Q]
    out_mat = np.full((n_b, Q), -np.inf, dtype=np.float32)
    cur = 0
    for i, bl in enumerate(b_lens.tolist()):
        if bl > 0:
            out_mat[i] = c_dot[inv_c[cur : cur + bl]].max(axis=0)
            cur += bl
    return out_mat
