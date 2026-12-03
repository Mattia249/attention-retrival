#!/usr/bin/env python
"""Profile the backbone forward pass (Qwen3.5-0.8B truncated at L = 12) across lengths.

For each length in ``--tokens`` (default 32768 131072), on ``torch.randint(0, 1000, (1, n))``:
  1. a synchronized warmup forward pass (wall time, includes first-call cost);
  2. a profiled forward pass with ``torch.profiler`` (CPU + CUDA). Its wall time
     INCLUDES profiler overhead and is not comparable to an unprofiled benchmark.

From the profile, two views, each with its own total:
  * CUDA kernels (``DeviceType.CUDA`` rows): GPU time without double counting;
  * CPU ops (``DeviceType.CPU`` rows): ``self_device_time_total``, i.e. kernels
    attributed to that op excluding children. This shows aten ops (matmul, sdpa,
    cumsum, ...). Unattributed kernels make up the difference between the two totals.
For each level: top 25 rows by time, operator families (substring rules), and actual
attention kernel/op names; the SDPA backend (flash, mem-efficient, cudnn, math) is
inferred from those names.
Without ``fla`` and ``causal_conv1d``, Gated DeltaNet runs in the PyTorch fallback
(Python loop over 64-token chunks): its matmuls appear under ``matmul``, cumsum under
``gated_deltanet``, and the rest under ``other``, so its share is understated and
should be read at the op level.

Writes ``runs/2026-11-26-<name>/profile.json`` after each length.

Usage (free GPU, high priority)::

    .venv/Scripts/python.exe -X utf8 scripts/profile_backbone.py --tokens 32768 131072

Aborts if Strata/llama-server is active (``cr.gpu_guard``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

_COPY_NAME = "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
COPY_L12 = (
    ROOT / "resources" / "truncated" / _COPY_NAME
    if (ROOT / "resources" / "truncated" / _COPY_NAME).is_file()
    else ROOT / "resources" / "troncati" / _COPY_NAME
)
MEMORY_FRACTION = 0.9  # match hidden_dev.py: fail-fast, never spill to WDDM RAM
DATE = "2026-11-26"
TOP = 25
# Lowercase substring rules: first matching family wins, remainder goes to "other"
FAMILIES = (
    ("sdpa_attention", ("flash", "efficient", "cudnn", "scaled_dot_product", "fmha")),
    ("gated_deltanet", ("chunk", "delta", "gated", "recurrent", "cumsum", "causal_conv")),
    ("matmul", ("gemm", "matmul", "cutlass", "mm")),
)
ATTENTION_WORDS = ("scaled_dot_product", "attention", "flash", "efficient", "fmha", "cudnn")
N_ATTENTION_JSON = 12


def _process_priority() -> str:
    """Raise own process priority to HIGH (Windows) and return the observed class.

    ``SetPriorityClass`` can fail without privileges: always read back via
    ``GetPriorityClass`` and record the observed value rather than the requested one.
    """
    if os.name != "nt":
        return "not measured (non-Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        # Handle typed as HANDLE: without restype/argtypes ctypes truncates pseudo-handle (-1) to int
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00000080)  # HIGH_PRIORITY_CLASS
        observed = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"not measured ({type(e).__name__})"
    if observed == 0:
        return "unread"
    if observed == 0x00000080:
        return "high"
    if observed == 0x00000020:  # NORMAL_PRIORITY_CLASS
        return "normal"
    return f"other ({observed:#x})"


def strata_processes() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def classify_family(name: str) -> str:
    lower = name.lower()
    for label, keywords in FAMILIES:
        if any(p in lower for p in keywords):
            return label
    return "other"


def _by_name(averages, dev_type) -> list[tuple[str, float, int]]:
    """``(name, time_ms, calls)`` aggregated by op/kernel name for one device type."""
    totals: dict[str, list] = {}
    for e in averages:
        if e.device_type != dev_type or e.is_user_annotation:
            continue
        r = totals.setdefault(e.key, [0.0, 0])
        r[0] += e.self_device_time_total / 1000.0
        r[1] += e.count
    return [(name, v[0], v[1]) for name, v in totals.items()]


def _row(name: str, ms: float, n: int, total_ms: float) -> dict:
    return {
        "name": name,
        "cuda_ms": round(ms, 3),
        "pct": round(100.0 * ms / total_ms, 2) if total_ms else 0.0,
        "calls": n,
    }


def analyze_level(rows: list[tuple[str, float, int]]) -> dict:
    """Total, top 25 rows, families, and attention names for one level (kernels or ops)."""
    total_ms = sum(ms for _, ms, _ in rows)
    ordered = sorted(rows, key=lambda r: r[1], reverse=True)
    sums = {label: 0.0 for label, _ in FAMILIES}
    sums["other"] = 0.0
    for name, ms, _ in ordered:
        sums[classify_family(name)] += ms
    attention = [r for r in ordered if any(p in r[0].lower() for p in ATTENTION_WORDS)]
    return {
        "total_cuda_ms": round(total_ms, 3),
        "top": [_row(*r, total_ms) for r in ordered[:TOP]],
        "families": {
            k: {"cuda_ms": round(v, 3), "pct": round(100.0 * v / total_ms, 2) if total_ms else 0.0}
            for k, v in sums.items()
        },
        "attention": [_row(*r, total_ms) for r in attention[:N_ATTENTION_JSON]],
    }


def sdpa_backend(kernels: list, ops: list) -> str:
    """Infer SDPA backend from executed attention kernel/op names."""
    names = " ".join(
        name.lower() for name, _, _ in kernels + ops if any(p in name.lower() for p in ATTENTION_WORDS)
    )
    if "flash" in names:
        return "flash"
    if "fmha" in names or "efficient" in names:
        return "mem-efficient"
    if "cudnn" in names:
        return "cudnn"
    if "math" in names:
        return "math"
    return "undetermined (no attention name matched)"


def analyze_profile(prof) -> dict:
    from torch.autograd import DeviceType

    averages = prof.key_averages()
    kernels = _by_name(averages, DeviceType.CUDA)
    ops = _by_name(averages, DeviceType.CPU)
    return {
        "kernels": analyze_level(kernels),
        "ops": analyze_level(ops),
        "sdpa_backend": sdpa_backend(kernels, ops),
    }


def print_summary(n: int, warmup_s: float, wall_s: float, an: dict) -> None:
    k, o = an["kernels"], an["ops"]
    print(
        f"\n== n={n}: profiled wall {wall_s:.2f} s ({n / wall_s:.0f} tok/s, incl. profiler overhead); "
        f"warmup {warmup_s:.2f} s",
        flush=True,
    )
    print(
        f"   total CUDA kernels {k['total_cuda_ms']:.1f} ms | "
        f"total attributed CPU ops {o['total_cuda_ms']:.1f} ms",
        flush=True,
    )
    if k["total_cuda_ms"] == 0:
        print("   WARNING: zero CUDA time, CUPTI recorded no kernels", flush=True)
    for title, lvl in (("CUDA kernels", k), ("CPU ops", o)):
        print(f"   top {TOP} by time, {title}:")
        for i, r in enumerate(lvl["top"], 1):
            print(
                f"  {i:2d}. {r['cuda_ms']:10.2f} ms {r['pct']:6.2f}%  x{r['calls']:<6d} "
                f"{r['name'][:100]}"
            )
        print(
            f"   families ({title}): "
            + "  ".join(f"{f} {v['pct']:.1f}%" for f, v in lvl["families"].items())
        )
    for title, lvl in (("kernels", k), ("ops", o)):
        print(f"   executed attention names ({title}):")
        for r in lvl["attention"][:10]:
            print(f"     {r['cuda_ms']:10.2f} ms  x{r['calls']:<6d} {r['name'][:100]}")
    print(f"   SDPA backend: {an['sdpa_backend']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", default="profile-backbone")
    p.add_argument("--tokens", type=int, nargs="+", default=[32768, 131072])
    p.add_argument("--copy", default=str(COPY_L12), help="truncated backbone copy")
    a = p.parse_args(argv)
    priority = _process_priority()  # before loading any model
    print("process priority (observed):", priority, flush=True)
    if priority != "high":
        print("WARNING: timing under non-high priority", flush=True)

    import torch
    from torch.profiler import ProfilerActivity, profile

    from cr.gpu_guard import reject_if_strata_active
    from cr.model.backbone import Backbone

    found = strata_processes()
    if found:
        print("Strata/llama-server running: no GPU jobs allowed.\n" + "\n".join(found))
        return 3
    reject_if_strata_active("profile_backbone.py")

    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    t0 = time.perf_counter()
    bb = Backbone.from_copy(a.copy, device="cuda", attn_impl="sdpa")
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != "sdpa":
        print(f"WARNING: attn_implementation={impl}, expected sdpa", file=sys.stderr)
        return 4
    print(f"backbone L={bb.L} attn={impl} loaded in {time.perf_counter() - t0:.1f} s", flush=True)

    out_dir = ROOT / "runs" / f"{DATE}-{a.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths: dict[str, dict] = {}
    data = {
        "name": a.name,
        "date": DATE,
        "process_priority": priority,
        "copy": Path(a.copy).name,
        "attn_impl": impl,
        "torch": torch.__version__,
        "memory_fraction": MEMORY_FRACTION,
        "lengths": lengths,
    }
    for n in a.tokens:
        x = torch.randint(0, 1000, (1, n)).cuda()
        t0 = time.perf_counter()
        bb.encode(x)  # warmup: unprofiled
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - t0
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False
        ) as prof:
            t0 = time.perf_counter()
            bb.encode(x)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
        an = analyze_profile(prof)
        lengths[str(n)] = {
            "n_tokens": n,
            "warmup_wall_s": round(warmup_s, 3),
            "profiled_wall_s": round(wall_s, 3),
            "profiled_tok_per_s": round(n / wall_s),
            **an,
        }
        print_summary(n, warmup_s, wall_s, an)
        (out_dir / "profile.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
        del x
    print(f"\nwrote {out_dir / 'profile.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
