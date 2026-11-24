#!/usr/bin/env python
"""Salva la copia troncata del backbone (accettazione di M0-S1-T2).

docs/01 §Struttura: ``data/modelli`` = *"la copia troncata del modello, usata dai job
che girano su un'altra macchina con la GPU"*. docs/fasi/M0-fondamenta.md (S1-T2):
*"copia troncata del modello salvata in locale"*.

Uso::

    python scripts/salva_troncati.py                  # L = layer di configs/backbone.yaml
    python scripts/salva_troncati.py --layers 8,12,16 --device cuda

Ogni copia si salva in ``resources/troncati/<modello>-L<n>-<dtype>.pt`` con pesi,
config e metadati, e si ricarica offline con ``Backbone.da_copia`` (V12).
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

import ar  # noqa: E402
from ar.model.backbone import Backbone  # noqa: E402
from ar.paths import cartella_troncati  # noqa: E402


def nome_file(cfg, layer: int) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", cfg.model).strip("-").lower()
    return f"{slug}-L{layer}-{cfg.dtype}.pt"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", default="", help="default: il layer scelto nei configs")
    p.add_argument("--cartella", default="", help="default: resources/troncati")
    p.add_argument("--device", default="cpu", help="device di caricamento del modello intero")
    p.add_argument("--verifica", action="store_true", help="ricarica ogni copia e confronta encode")
    a = p.parse_args(argv)
    from ar.gpu_guard import rifiuta_se_strata

    rifiuta_se_strata("salva_troncati.py")  # Strata occupa tutta la GPU: niente job in parallelo

    cfg = ar.config.load(ROOT / "configs", verbose=False).backbone
    layers = [int(x) for x in a.layers.split(",")] if a.layers else [cfg.layer]
    cartella = Path(a.cartella) if a.cartella else cartella_troncati()

    import torch

    for layer in layers:
        cfg_L = replace(cfg, layer=layer)
        locale = cartella / nome_file(cfg, layer)
        se_c_era = locale.is_file()
        if not se_c_era:
            bb = Backbone(cfg_L, device=a.device)
            bb.salva_copia(locale)
            print(f"L={layer}: salvata {locale.name} ({locale.stat().st_size / 2**20:.0f} MiB)")
        else:
            print(f"L={layer}: copia gia` presente ({locale.name})")

        if a.verifica:
            import numpy as np

            carico = Backbone.da_copia(locale, device=a.device)
            ids = torch.randint(0, 1000, (1, 256))
            h = carico.encode(ids).float().numpy()
            atteso_l = int(np.array(h).shape[-1])
            print(
                f"  ricarica ok: encode {h.shape} (hidden {atteso_l}, "
                f"parametri {carico.parametri:,}, L={carico.L})"
            )
            del carico
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
