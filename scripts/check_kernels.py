#!/usr/bin/env python
"""V4, V5, V6, V7, V8: kernels, fallbacks, and microbenchmarks (docs/fasi/M0-fondamenta.md).

Each check records **outcome + number + fallback**. The section is appended to
``runs/<date>-checks/REPORT.md`` (after ``scripts/verify_v1_v3.py``).

Usage::

    python scripts/check_kernels.py
    python scripts/check_kernels.py --no-gpu     # CPU-only checks
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

MARKER = "<!-- checks-kernels -->"


def _import(name: str):
    try:
        mod = importlib.import_module(name)
        return mod, getattr(mod, "__version__", "?")
    except Exception as e:  # ImportError/BuildError/RuntimeError
        return None, f"{type(e).__name__}: {str(e)[:110]}"


def v4() -> dict:
    """V4: Gated DeltaNet kernels (flash-linear-attention + causal_conv1d)."""
    fla, fla_v = _import("fla")
    cc, cc_v = _import("causal_conv1d")
    import inspect

    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    using_fla = "fla" in inspect.getsource(Qwen3_5GatedDeltaNet)
    return {
        "check": "V4",
        "title": "Gated DeltaNet kernels",
        "flash_linear_attention": {"version": fla_v, "installed": fla is not None},
        "causal_conv1d": {"version": cc_v, "installed": cc is not None},
        "model_path": "FLA kernel" if (fla and cc) else "PyTorch fallback",
        "model_uses_kernel": using_fla,
        "fallback": (
            "reference PyTorch implementation inside transformers "
            "(`chunk_gated_delta_rule` / `causal_conv1d_fn` in PyTorch)"
        ),
        "status": "OPEN (fallback recorded)" if not (fla and cc) else "CLOSED",
        "fallback_used": "PyTorch reference: ~3-5x slower than CUDA kernel",
        "note": (
            "packages do not build on Windows: causal_conv1d expects "
            "`bare_metal_version` (CUDA 12.x toolkit missing), flash-attn requires CUDA "
            "12.8 while the host has CUDA 13.0. transformers logs the fallback explicitly: "
            "`chunk_gated_delta_rule is falling back to its reference PyTorch implementation`."
        ),
        "torch": torch.__version__,
    }


def v5(gpu: bool) -> dict:
    """V5: FlashAttention 2 on sm_86; what breaks and what is used instead."""
    fa, fa_v = _import("flash_attn")
    out = {
        "check": "V5",
        "title": "FlashAttention 2 on sm_86",
        "flash_attn": {"version": fa_v, "installed": fa is not None},
        "status": "OPEN (fallback recorded)" if fa is None else "CLOSED",
        "fallback_used": "sdpa (torch efficient backend), then eager",
    }
    if not gpu:
        out["note"] = "--no-gpu: throughput check deferred"
        return out

    from dataclasses import replace

    import torch

    import cr
    from cr.model.backbone import Backbone

    cfg = cr.config.load(ROOT / "configs", verbose=False).backbone
    runs: dict[str, dict] = {}
    outputs: dict[str, object] = {}

    torch.manual_seed(0)
    x = torch.randint(0, 50000, (1, 512), device="cuda")  # SAME input for sdpa and eager
    for impl in ("sdpa", "eager"):
        bb = Backbone(replace(cfg, attn_impl=impl), device="cuda")
        meas = {str(n): bb.throughput(n, device="cuda", reps=2) for n in (2048, 8192)}
        runs[impl] = {
            "tokens_per_s": {k: v["tokens_per_s"] for k, v in meas.items()},
            "peak_MiB": max(v.get("peak_MiB", 0) for v in meas.values()),
        }
        outputs[impl] = bb.encode(x).float()
        bb.model.to("meta")
        del bb
        torch.cuda.empty_cache()
    delta = float((outputs["sdpa"] - outputs["eager"]).abs().max())
    out["measurements"] = runs
    # Provisional: in bf16, divergence between two implementations is ~2-3e-2 on |h| <= 1.4
    out["sdpa_eager_threshold"] = 5e-2
    out["sdpa_matches_eager"] = delta < out["sdpa_eager_threshold"]
    out["max_delta_sdpa_eager"] = round(delta, 5)

    # SDPA backends actually usable with head_dim 256 on this build
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(1, 8, 1024, 256, device="cuda", dtype=torch.bfloat16)
    backends: dict[str, bool] = {}
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        try:
            with sdpa_kernel([getattr(SDPBackend, name)]):
                torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            backends[name] = True
        except Exception:
            backends[name] = False
    out["sdpa_backends"] = backends

    # Max length: read from the latest bench/throughput_encode.py record
    max_ok, row262 = None, None
    for folder in sorted((ROOT / "runs").glob("*-throughput-encode"), reverse=True):
        f = folder / "throughput.json"
        if not f.is_file():
            continue
        data = json.loads(f.read_text("utf-8"))
        raw_rows = data.get("rows") if "rows" in data else data.get("righe", [])
        rows = [r for r in raw_rows if r.get("L") == 16 and r.get("attn") == "sdpa"]
        ok = [r for r in rows if (r.get("status") or r.get("esito")) == "ok"]
        if ok:
            top = max(ok, key=lambda r: r.get("tokens") if "tokens" in r else r["token"])
            max_ok = {
                "tokens": top.get("tokens") if "tokens" in top else top.get("token"),
                "tokens_per_s": (
                    top.get("tokens_per_s") if "tokens_per_s" in top else top.get("token_s")
                ),
                "peak_MiB": top.get("peak_MiB") if "peak_MiB" in top else top.get("picco_MiB"),
            }
        row262 = next(
            (r for r in rows if (r.get("tokens") if "tokens" in r else r.get("token")) == 262144),
            None,
        )
        break
    out["max_single_pass_L16_sdpa"] = max_ok
    row262_status = (row262 or {}).get("status") if row262 and "status" in row262 else (row262 or {}).get("esito")
    out["row_262144"] = row262_status
    failed_262 = bool(row262) and str(row262_status or "").startswith("OutOfMemory")
    if failed_262:
        out["status"] = "FAILED at 262,144 tokens (mitigation recorded)"
        out["fallback_used"] = (
            "sdpa (efficient backend) up to ~131K tokens in a single pass; 262K runs "
            "blockwise with cache (M1-S4-T2) or with fla + flash-attn on Linux/WSL2"
        )
    out["outcome"] = (
        "flash-attn does not install (system CUDA 13.0 vs torch cu128 binaries); SDPA "
        f"FLASH backend is unavailable with head_dim 256 on sm_86 (backends: {backends}); "
        "uses EFFICIENT (requires expanded KV: `sdpa_without_native_gqa`, otherwise torch "
        "falls back to MATH, O(n^2)). sdpa vs eager on identical input: max delta "
        f"{out['max_delta_sdpa_eager']} (provisional threshold {out['sdpa_eager_threshold']}): "
        f"{'within tolerance' if out['sdpa_matches_eager'] else 'OUT OF TOLERANCE'}. "
        f"Single-pass forward at L = 16: max measured {max_ok}; 262,144 tokens: {out['row_262144']}"
    )
    return out


def v6(gpu: bool) -> dict:
    """V6: actual int8 TOPS (torch._int_mm) and fp16."""
    out = {"check": "V6", "title": "actual int8/fp16 TOPS", "status": "OPEN"}
    if not gpu:
        out["note"] = "--no-gpu: deferred"
        return out
    import torch

    def benchmark(fn, reps=20):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    n, k, m = 8192, 8192, 8192
    a8 = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
    b8 = torch.randint(-127, 128, (k, m), dtype=torch.int8, device="cuda").contiguous()
    t8 = benchmark(lambda: torch._int_mm(a8, b8))
    tops8 = 2 * n * k * m / t8 / 1e12
    ah = torch.randn(n, k, dtype=torch.float16, device="cuda")
    bh = torch.randn(k, m, dtype=torch.float16, device="cuda")
    th = benchmark(lambda: ah @ bh)
    tops16 = 2 * n * k * m / th / 1e12
    name = torch.cuda.get_device_name(0)
    out.update(
        {
            "device": name,
            "int8_TOPS": round(tops8, 1),
            "fp16_TFLOPS": round(tops16, 1),
            "shape": f"_int_mm {n}x{k}x{m}",
            "plan_threshold": "int8 above ~130 TOPS on 3090",
            "outcome": (
                f"int8 = {tops8:.1f} TOPS, fp16 = {tops16:.1f} TFLOPS -> ratio "
                f"{tops8 / max(tops16, 1e-9):.2f}x: "
                + ("int8 path pays off" if tops8 > 1.3 * tops16 else "int8 path does NOT pay off")
            ),
            "status": "CLOSED",
        }
    )
    return out


def v7(gpu: bool) -> dict:
    """V7: Triton int8 kernel compilation/execution on Windows."""
    triton_mod, ver = _import("triton")
    out = {
        "check": "V7",
        "title": "Triton int8 check on Windows",
        "triton": {"version": ver, "installed": triton_mod is not None},
        "platform": platform.system(),
    }
    if triton_mod is None:
        out.update({"status": "OPEN", "fallback_used": "torch._int_mm (V6)"})
        return out
    if not gpu:
        out["note"] = "--no-gpu: kernel deferred"
        return out
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _add(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        mask = off < n
        tl.store(
            c_ptr + off,
            tl.load(a_ptr + off, mask=mask).to(tl.int32) + tl.load(b_ptr + off, mask=mask).to(tl.int32),
            mask=mask,
        )

    n = 1 << 20
    a = torch.randint(-100, 100, (n,), dtype=torch.int8, device="cuda")
    b = torch.randint(-100, 100, (n,), dtype=torch.int8, device="cuda")
    c = torch.empty(n, dtype=torch.int32, device="cuda")
    _add[(triton.cdiv(n, 1024),)](a, b, c, n, BLOCK=1024)
    ok = bool(torch.equal(c, a.to(torch.int32) + b.to(torch.int32)))
    out.update(
        {
            "kernel_compiled": ok,
            "int8_TOPS_with_triton": "not measured (addition kernel, not matmul)",
            "status": "OPEN (Triton runs on Windows: int8 matmul is M4-S10)",
            "fallback_used": "torch._int_mm",
            "outcome": f"triton {ver} compiles and runs on {platform.system()} (correct output: {ok})",
        }
    )
    return out


def v8(gpu: bool) -> dict:
    """V8: PCIe link width/generation + host -> device copy from pinned memory."""
    out = {"check": "V8", "title": "PCIe: gen/width and host -> device copy"}
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,"
                "pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        gen, width, gen_max, width_max = res.stdout.strip().split(", ")
        out.update({"current_gen": gen, "current_width": width, "max_gen": gen_max, "max_width": width_max})
    except Exception as e:
        out["nvidia_smi"] = f"{type(e).__name__}: {str(e)[:80]}"
        out["status"] = "OPEN"
        return out
    if not gpu:
        out["note"] = "--no-gpu: pinned copy deferred"
        out["status"] = "OPEN (link recorded)"
        return out
    import torch

    n = 1 << 30  # 1 GiB
    host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    host.zero_()
    warmup = torch.empty(1 << 20, dtype=torch.uint8, pin_memory=True).to("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dev_buf = host.to("cuda")
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    gib_s = n / 2**30 / seconds
    out.update(
        {
            "pinned_copy_GiB_s": round(gib_s, 1),
            "pinned_copy_seconds": round(seconds, 3),
            "plan_threshold": "pinned copy above ~10 GB/s on PCIe 4.0 x16",
            "outcome": (
                f"link gen {gen} x{width} (max {gen_max} x{width_max}); 1 GiB pinned copy at "
                f"{gib_s:.1f} GiB/s. Baseline recorded prior to motherboard swap: "
                "re-verify after swap"
            ),
            "status": "OPEN (baseline recorded)",
            "fallback_used": "unpinned copy (slower) if link width is reduced",
        }
    )
    del warmup, host, dev_buf
    torch.cuda.empty_cache()
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("check_kernels.py")  # Strata occupies the GPU: no parallel jobs

    gpu = not a.no_gpu
    results = [v4(), v5(gpu), v6(gpu), v7(gpu), v8(gpu)]

    sys.path.insert(0, str(ROOT / "scripts"))
    import new_run

    run_dir = new_run.create_run("checks", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "kernel.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [MARKER, "", "## V4, V5, V6, V7, V8 (kernels, fallbacks, TOPS)", ""]
    for r in results:
        lines.append(f"### {r['check']} — {r['title']}")
        lines.append(f"- outcome: **{r.get('outcome', r.get('status'))}**")
        if r.get("flash_linear_attention"):
            lines.append(
                f"- flash-linear-attention: {r['flash_linear_attention']['version']} | "
                f"causal_conv1d: {r['causal_conv1d']['version']}"
            )
            lines.append(f"- model uses kernel: {r['model_uses_kernel']}")
            lines.append(f"- note: {r['note']}")
        if r.get("measurements"):
            for impl, v in r["measurements"].items():
                lines.append(
                    f"- `{impl}`: "
                    + ", ".join(f"{k} tok/s = {x}" for k, x in v.get("tokens_per_s", {}).items())
                    + f" | peak {v.get('peak_MiB')} MiB"
                )
        if r.get("int8_TOPS"):
            lines.append(f"- int8 {r['int8_TOPS']} TOPS, fp16 {r['fp16_TFLOPS']} TFLOPS ({r['shape']})")
        if r.get("pinned_copy_GiB_s"):
            lines.append(
                f"- link: gen {r.get('current_gen')} x{r.get('current_width')} "
                f"(max {r.get('max_gen')} x{r.get('max_width')}); pinned copy "
                f"{r['pinned_copy_GiB_s']} GiB/s ({r['pinned_copy_seconds']} s for 1 GiB)"
            )
        if r.get("triton"):
            lines.append(f"- triton: {r['triton']['version']} on {r['platform']}")
        if r.get("fallback_used"):
            lines.append(f"- fallback: {r['fallback_used']}")
        lines.append(f"- status: {r['status']}")
        lines.append("")

    report = run_dir / "REPORT.md"
    text = report.read_text("utf-8") if report.is_file() else "# M0 Checks\n"
    text = new_run.replace_section(text, MARKER, lines)
    report.write_text(text, encoding="utf-8")

    for r in results:
        print(f"{r['check']}: {r['status']} — {r.get('outcome', '')[:110]}")
    print(f"report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
