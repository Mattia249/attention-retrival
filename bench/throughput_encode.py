#!/usr/bin/env python
"""Throughput del forward troncato a L (criterio di M0-S1-T2).

Criterio: "si registra il throughput in token/s a 8K, 32K, 128K e 262K token per
L in {8, 12, 16}" (docs/fasi/M0-fondamenta.md). La tabella completa chiede la GPU
libera e i kernel veloci di Gated DeltaNet (V4): le righe che non girano vengono
registrate con il perche', non saltate in silenzio.

Uso::

    python bench/throughput_encode.py                      # CPU/GPU auto, taglie corte
    python bench/throughput_encode.py --device cuda --sizes 8192,32768,131072,262144
    python bench/throughput_encode.py --L 8,12,16 --sizes 32768

Scrive ``runs/<data>-throughput-encode/`` (config.yaml, meta.json, throughput.csv,
throughput.json, REPORT.md).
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

# Taglie della tabella di M0-S1-T2; le lunghe necessitano i kernel FLA (V4).
TAGLIE_PIANO = (8192, 32768, 131072, 262144)
MOTIVO_LUNGHE = (
    "richiede GPU libera e i kernel veloci di Gated DeltaNet (V4): l'implementazione "
    "di riferimento e` troppo lenta e consuma troppa memoria"
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--L", default="12", help="elenco dei layer da troncare, es. 8,12,16")
    p.add_argument(
        "--sizes",
        default="2048,8192",
        help="lunghezze in token (la tabella di S1 e` 8192,32768,131072,262144)",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)

    import torch

    import ar
    from ar.model.backbone import Backbone

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    taglie = [int(x) for x in a.sizes.split(",") if x.strip()]
    livelli = [int(x) for x in a.L.split(",") if x.strip()]

    device = a.device
    if device == "auto":
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 1e9 > 10:
            device = "cuda"
        else:
            device = "cpu"

    run_dir = new_run.create_run(
        "throughput-encode", config_dir=ROOT / "configs", runs_dir=a.runs_dir
    )
    righe: list[dict] = []
    for L in livelli:
        cfg_L = dataclasses.replace(cfg.backbone, layer=L, attn_impl="eager")
        t0 = time.perf_counter()
        try:
            bb = Backbone(cfg_L, device=None if device == "cpu" else "cuda")
        except Exception as e:
            righe.append({"L": L, "token": None, "esito": f"caricamento fallito: {e}"})
            continue
        if device == "cpu":
            bb.model = bb.model.to("cpu")
        carico = round(time.perf_counter() - t0, 1)
        for n in taglie:
            try:
                mis = bb.throughput(n, device=device, reps=a.reps)
                mis.update({"L": L, "secondi_caricamento": carico, "device": device, "esito": "ok"})
                righe.append(mis)
                print(f"L={L} {n} token: {mis['token_s']:,} token/s ({mis['secondi']} s)")
            except Exception as e:
                righe.append(
                    {
                        "L": L,
                        "token": n,
                        "device": device,
                        "esito": f"{type(e).__name__}: {str(e)[:160]}",
                    }
                )
                print(f"L={L} {n} token: FALLITO {type(e).__name__}")
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

    saltate = [
        {
            "L": L,
            "token": n,
            "device": device,
            "esito": "non misurata: " + MOTIVO_LUNGHE,
        }
        for L in livelli
        for n in TAGLIE_PIANO
        if n not in taglie
    ]
    tutte = righe + saltate

    (run_dir / "throughput.json").write_text(
        json.dumps(
            {
                "device": device,
                "L": livelli,
                "taglie_richieste": taglie,
                "taglie_piano": list(TAGLIE_PIANO),
                "reps": a.reps,
                "righe": tutte,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    colonne = ["L", "token", "device", "secondi", "token_s", "picco_MiB", "esito"]
    csv = [",".join(colonne)]
    for r in tutte:
        csv.append(",".join(str(r.get(c, "")) for c in colonne))
    (run_dir / "throughput.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")

    ok = [r for r in righe if r.get("esito") == "ok"]
    best = max(ok, key=lambda r: r["token_s"]) if ok else None
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Throughput del forward troncato (M0-S1-T2)",
                "",
                f"- comando: `python bench/throughput_encode.py --L {a.L} --sizes {a.sizes}`",
                f"- commit `{new_run.git_commit(ROOT)}` | device: {device} | reps: {a.reps}",
                f"- GPU: {new_run.gpu_description()}",
                "- attn_impl: eager (i kernel veloci di Gated DeltaNet sono V4, non installati)",
                f"- misure riuscite: {len(ok)} su {len(tutte)} righe",
                "",
                "| L | token | token/s | secondi | picco MiB | esito |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {r.get('L')} | {r.get('token')} | {r.get('token_s', '')} | "
                f"{r.get('secondi', '')} | {r.get('picco_MiB', '')} | {r.get('esito')} |"
                for r in tutte
            ]
            + [
                "",
                "Nota: la tabella completa di M0-S1-T2 (8K, 32K, 128K, 262K per L in "
                "{8, 12, 16}) va misurata con la GPU libera e i kernel di V4; le righe "
                "non misurate sono elencate qui sopra con il motivo.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    if best:
        print(f"migliore: L={best['L']} {best['token']} token -> {best['token_s']:,} token/s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
