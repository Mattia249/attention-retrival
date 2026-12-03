"""High-priority GPU NMS benchmark with equivalence verification before timing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from cr.search.peaks import peak_windows  # noqa: E402
from dump_candidates import select_radius_windows  # noqa: E402
from final_system import _process_priority  # noqa: E402


def measure(fn, scores, corpus) -> list[float]:
    timings = []
    for _ in range(16):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(scores, corpus, 96, 48, 300)
        torch.cuda.synchronize()
        timings.append(1000 * (time.perf_counter() - t0))
    return np.percentile(timings[3:], [50, 95]).tolist()


def main() -> None:
    priority = _process_priority()
    print(priority, flush=True)
    torch.manual_seed(20261128)
    results: dict = {"priority": priority, "measurements": {}}
    for n in (1_000_000, 10_000_000):
        corpus = np.arange(0, n + 1, 20_000)
        outcome = {}
        for name, scores in (
            ("continuous", torch.randn(n, device="cuda")),
            ("many_ties", torch.randint(0, 4, (n,), device="cuda").float()),
        ):
            assert select_radius_windows(scores, corpus, 96, 48, 300) == peak_windows(
                scores, corpus, 96, 48, 300
            )
            outcome[name] = {
                "legacy": measure(select_radius_windows, scores, corpus),
                "topk": measure(peak_windows, scores, corpus),
            }
        results["measurements"][str(n)] = outcome
        print(n, outcome, flush=True)
    out = ROOT / "runs/2026-11-28-audit-studente"
    (out / "peak_latency.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
