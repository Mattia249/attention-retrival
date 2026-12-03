#!/usr/bin/env python
"""Throughput of the backbone forward pass truncated at L (M0-S1-T2 criterion).

Criterion: "record throughput in tokens/s at 8K, 32K, 128K, and 262K tokens for
L in {8, 12, 16}" (docs/fasi/M0-fondamenta.md). Rows that do not run are logged
with an explicit reason rather than silently skipped: ``--min-free-gib`` gates the
measurement when the GPU is busy (to avoid noisy numbers).

Usage::

    python bench/throughput_encode.py --plan          # print plan without touching the GPU
    python bench/throughput_encode.py --device cuda --attn sdpa,eager \\
        --sizes 8192,32768,131072,262144 --L 8,12,16 --min-free-gib 20

Writes ``runs/<date>-throughput-encode/`` (``config.yaml``, ``meta.json``,
``throughput.csv``, ``throughput.json``, ``REPORT.md``). Exits **3** if any row
was deferred due to insufficient free GPU memory.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import new_run  # noqa: E402

# Table sizes required by M0-S1-T2.
PLAN_SIZES = (8192, 32768, 131072, 262144)
MEMORY_FRACTION = 0.9  # per-process VRAM cap: fail with OOM immediately instead of spilling to RAM
UNFEASIBLE_FACTOR = 2.0  # estimate > 2x total VRAM: do not even attempt
SKIPPED_LONG_REASON = (
    "not measured: requires a free GPU (see --min-free-gib) and V4 kernels; "
    "the reference implementation is slow and consumes too much memory"
)


def estimate_gib(n_tokens: int, L: int, hidden: int, n_q: int, head_dim: int, impl: str) -> float:
    """Rough forward-pass memory estimate in GiB (used by the gate and plan).

    - **eager**: the ``n_q * n^2`` fp16 matrix (explodes past ~32K tokens) plus
      activations ``n * hidden * 2`` bytes;
    - **sdpa** (efficient backend, without ``enable_gqa``: ``cr.model.backbone``):
      **linear** memory, ~0.115 MiB per token plus weights (0.47 GiB embeddings +
      ~0.04 GiB per layer). **Empirical** coefficient from 2026-11-23 probe at L = 16:
      8K = 2.0 GiB, 32K = 4.7, 64K = 8.3, 128K = 15.6 GiB. So 262K does not fit in a
      single forward pass.
    """
    active = n_tokens * hidden * 2 / 2**30
    if impl == "eager":
        weights = L * hidden * hidden * 12 * 2 / 2**30  # ~12*hidden^2 params/layer, bf16
        attn = n_q * n_tokens * n_tokens * 2 / 2**30
        return round(active + weights + attn, 2)
    weights = 0.47 + 0.04 * L
    return round(weights + n_tokens * 0.115 / 1024, 2)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--L", default="12", help="comma-separated truncation layers, e.g. 8,12,16")
    p.add_argument(
        "--sizes",
        default="2048,8192",
        help="token lengths (the S1 table uses 8192,32768,131072,262144)",
    )
    p.add_argument("--attn", default="eager", help="attention implementations, e.g. sdpa,eager")
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=0.0,
        help="minimum free VRAM required to measure (0 = no gate); rows below threshold "
        "are recorded as deferred",
    )
    p.add_argument(
        "--plan",
        action="store_true",
        help="print the measurement plan with memory estimates without touching the GPU",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("throughput_encode.py")  # Strata occupies the GPU: no parallel jobs

    import torch

    import cr
    from cr.model.backbone import Backbone

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    sizes = [int(x) for x in a.sizes.split(",") if x.strip()]
    layers = [int(x) for x in a.L.split(",") if x.strip()]
    requested_impls = [x.strip() for x in a.attn.split(",") if x.strip()]
    hidden = int(getattr(cfg.backbone, "hidden_size", 1024) or 1024)
    n_q = cfg.backbone.attention.n_query_heads
    head_dim = cfg.backbone.attention.head_dim

    if a.plan:
        print(f"plan: L {layers} x sizes {sizes} x attn {requested_impls}")
        print("| L | tokens | attn | est. GiB |")
        print("| --- | --- | --- | --- |")
        for L in layers:
            for n in sizes:
                for impl in requested_impls:
                    print(
                        f"| {L} | {n} | {impl} | "
                        f"{estimate_gib(n, L, hidden, n_q, head_dim, impl)} |"
                    )
        print(f"gate: {a.min_free_gib} GiB minimum free VRAM")
        return 0

    device = a.device
    if device == "auto":
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 1e9 > 10:
            device = "cuda"
        else:
            device = "cpu"
    total_gib = 0.0
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        # Fail-fast: on Windows (WDDM) without a cap the driver can spill into system RAM,
        # making measurements arbitrarily slow and meaningless instead of raising OOM.
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
        total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30

    run_dir = new_run.create_run(
        "throughput-encode", config_dir=ROOT / "configs", runs_dir=a.runs_dir
    )
    rows: list[dict] = []
    deferred = 0
    for L in layers:
        for impl in requested_impls:
            cfg_L = dataclasses.replace(cfg.backbone, layer=L, attn_impl=impl)
            t0 = time.perf_counter()
            try:
                bb = Backbone(cfg_L, device=None if device == "cpu" else "cuda")
            except Exception as e:
                rows.append(
                    {"L": L, "attn": impl, "tokens": None, "status": f"load failed: {e}"}
                )
                continue
            if device == "cpu":
                bb.model = bb.model.to("cpu")
            load_s = round(time.perf_counter() - t0, 1)
            for n in sizes:
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                    free_gib = torch.cuda.mem_get_info()[0] / 2**30
                    required = estimate_gib(n, L, hidden, n_q, head_dim, impl)
                    if required > UNFEASIBLE_FACTOR * total_gib:
                        rows.append(
                            {
                                "L": L,
                                "attn": impl,
                                "tokens": n,
                                "device": device,
                                "status": (
                                    f"unfeasible: ~{required} GiB estimated vs "
                                    f"{total_gib:.0f} GiB VRAM (not deferred)"
                                ),
                            }
                        )
                        print(f"L={L} {impl} {n} tokens: UNFEASIBLE (~{required} GiB)")
                        continue
                    # The gate only checks whether another workload occupies the GPU (--min-free-gib).
                    # If the estimate exceeds free VRAM we still try: the 90% cap turns it into a
                    # recorded OOM rather than a deferral that hides the measurement.
                    if free_gib < a.min_free_gib:
                        deferred += 1
                        rows.append(
                            {
                                "L": L,
                                "attn": impl,
                                "tokens": n,
                                "device": device,
                                "status": (
                                    f"deferred: {free_gib:.1f} GiB free, requires "
                                    f"~{required} (gate {a.min_free_gib})"
                                ),
                            }
                        )
                        print(f"L={L} {impl} {n} tokens: DEFERRED ({free_gib:.1f} GiB free)")
                        continue
                try:
                    meas = bb.throughput(n, device=device, reps=a.reps)
                    meas.update(
                        {
                            "L": L,
                            "attn": impl,
                            "load_seconds": load_s,
                            "device": device,
                            "status": "ok",
                        }
                    )
                    rows.append(meas)
                    print(
                        f"L={L} {impl} {n} tokens: {meas['tokens_per_s']:,} tokens/s "
                        f"({meas['seconds']} s, {meas.get('peak_MiB', 0)} MiB)"
                    )
                except Exception as e:
                    rows.append(
                        {
                            "L": L,
                            "attn": impl,
                            "tokens": n,
                            "device": device,
                            "status": f"{type(e).__name__}: {str(e)[:160]}",
                        }
                    )
                    print(f"L={L} {impl} {n} tokens: FAILED {type(e).__name__}")
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
            bb.model.to("meta")
            del bb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    skipped = [
        {
            "L": L,
            "attn": impl,
            "tokens": n,
            "device": device,
            "status": SKIPPED_LONG_REASON,
        }
        for L in layers
        for impl in requested_impls
        for n in PLAN_SIZES
        if n not in sizes
    ]
    all_rows = rows + skipped

    (run_dir / "throughput.json").write_text(
        json.dumps(
            {
                "device": device,
                "L": layers,
                "requested_sizes": sizes,
                "plan_sizes": list(PLAN_SIZES),
                "reps": a.reps,
                "rows": all_rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    columns = ["L", "attn", "tokens", "device", "seconds", "tokens_per_s", "peak_MiB", "status"]
    csv_lines = [",".join(columns)]
    for r in all_rows:
        csv_lines.append(",".join(str(r.get(c, "")) for c in columns))
    (run_dir / "throughput.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    ok = [r for r in rows if r.get("status") == "ok"]
    best = max(ok, key=lambda r: r["tokens_per_s"]) if ok else None
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Truncated forward-pass throughput (M0-S1-T2)",
                "",
                f"- command: `python bench/throughput_encode.py --L {a.L} --sizes {a.sizes} "
                f"--attn {a.attn} --min-free-gib {a.min_free_gib}`",
                f"- commit `{new_run.git_commit(ROOT)}` | device: {device} | reps: {a.reps}",
                f"- GPU: {new_run.gpu_description()}",
                f"- attn_impl: {a.attn} (Gated DeltaNet kernels = V4, not installed)",
                f"- successful runs: {len(ok)} of {len(all_rows)} rows; deferred due to GPU: {deferred}",
                "",
                "| L | attn | tokens | tokens/s | seconds | peak MiB | status |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {r.get('L')} | {r.get('attn', '')} | {r.get('tokens')} | {r.get('tokens_per_s', '')} "
                f"| {r.get('seconds', '')} | {r.get('peak_MiB', '')} | {r.get('status')} |"
                for r in all_rows
            ]
            + [
                "",
                "Notes: `unfeasible` = estimate exceeds 2x VRAM (eager at >= 128K: the "
                "attention matrix alone is hundreds of GiB). A row with "
                "`OutOfMemoryError` is a real attempt stopped by the "
                f"{int(MEMORY_FRACTION * 100)}% VRAM cap. Gated DeltaNet kernels: "
                "reference PyTorch implementation (V4).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    if best:
        print(
            f"best: L={best['L']} {best.get('attn', '')} {best['tokens']} tokens "
            f"-> {best['tokens_per_s']:,} tokens/s"
        )
    if deferred:
        print(f"deferred due to busy GPU: {deferred} rows (rerun when GPU is free)")
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
