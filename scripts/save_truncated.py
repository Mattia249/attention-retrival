#!/usr/bin/env python
"""Save the truncated copy of the backbone (M0-S1-T2 acceptance).

docs/01 §Structure: ``data/models`` = *"truncated copy of the model used by jobs
running on another GPU machine"*. docs/fasi/M0-fondamenta.md (S1-T2):
*"truncated model copy saved locally"*.

Usage::

    python scripts/save_truncated.py                  # L = layer from configs/backbone.yaml
    python scripts/save_truncated.py --layers 8,12,16 --device cuda

Each copy is saved under ``resources/truncated/<model>-L<n>-<dtype>.pt`` (or legacy
``resources/troncati/`` if present) with weights, config, and metadata, and reloads
offline via ``Backbone.from_copy`` (V12).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

import cr  # noqa: E402
from cr.model.backbone import Backbone  # noqa: E402
from cr.paths import truncated_dir  # noqa: E402


def copy_filename(cfg, layer: int) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", cfg.model).strip("-").lower()
    return f"{slug}-L{layer}-{cfg.dtype}.pt"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", default="", help="default: layer from configs/backbone.yaml")
    p.add_argument("--out-dir", default="", help="default: resources/truncated (or legacy resources/troncati)")
    p.add_argument("--device", default="cpu", help="device used when loading the full model")
    p.add_argument("--verify", action="store_true", help="reload each copy and run encode sanity check")
    a = p.parse_args(argv)
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("save_truncated.py")  # Strata occupies the GPU: no parallel jobs

    cfg = cr.config.load(ROOT / "configs", verbose=False).backbone
    layers = [int(x) for x in a.layers.split(",")] if a.layers else [cfg.layer]
    out_dir = Path(a.out_dir) if a.out_dir else truncated_dir()

    import torch

    for layer in layers:
        cfg_L = replace(cfg, layer=layer)
        local_path = out_dir / copy_filename(cfg, layer)
        if not local_path.is_file():
            bb = Backbone(cfg_L, device=a.device)
            bb.save_copy(local_path)
            print(f"L={layer}: saved {local_path.name} ({local_path.stat().st_size / 2**20:.0f} MiB)")
        else:
            print(f"L={layer}: copy already exists ({local_path.name})")

        if a.verify:
            import numpy as np

            loaded = Backbone.from_copy(local_path, device=a.device)
            ids = torch.randint(0, 1000, (1, 256))
            h = loaded.encode(ids).float().numpy()
            hidden_dim = int(np.array(h).shape[-1])
            print(
                f"  reload ok: encode {h.shape} (hidden {hidden_dim}, "
                f"params {loaded.params:,}, L={loaded.L})"
            )
            del loaded
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
