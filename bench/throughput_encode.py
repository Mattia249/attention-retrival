#!/usr/bin/env python
"""Throughput del forward troncato a L (criterio di M0-S1-T2).

Criterio: "si registra il throughput in token/s a 8K, 32K, 128K e 262K token per
L in {8, 12, 16}" (docs/fasi/M0-fondamenta.md). Le righe che non girano vengono
registrate con il perche', non saltate in silenzio: `--min-free-gib` ferma la
misura se la GPU e` occupata (altrimenti si misurano numeri sporchi).

Uso::

    python bench/throughput_encode.py --pianifica      # il piano, senza toccare la GPU
    python bench/throughput_encode.py --device cuda --attn sdpa,eager \
        --sizes 8192,32768,131072,262144 --L 8,12,16 --min-free-gib 20

Scrive ``runs/<data>-throughput-encode/`` (config.yaml, meta.json, throughput.csv,
throughput.json, REPORT.md). Esce **3** se alcune righe sono state rinviate per
mancanza di GPU libera.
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

# Taglie della tabella di M0-S1-T2.
TAGLIE_PIANO = (8192, 32768, 131072, 262144)
FRAZIONE_MEMORIA = 0.9  # tetto di memoria del processo: OOM subito, mai spill in RAM
FATTORE_NON_FATTIBILE = 2.0  # stima > 2x la VRAM totale: non si tenta nemmeno
MOTIVO_LUNGHE = (
    "non misurata: richiede la GPU libera (vedi --min-free-gib) e i kernel di V4; "
    "l'implementazione di riferimento e` lenta e consuma troppa memoria"
)


def stima_gib(n_token: int, L: int, hidden: int, n_q: int, head_dim: int, impl: str) -> float:
    """Stima grezza della memoria del forward, in GiB (per il gate e il piano).

    - **eager**: la matrice ``n_q * n^2`` in fp16 (esplode oltre ~32K token) piu` lo
      stato attivo ``n * hidden * 2`` byte;
    - **sdpa** (backend efficient, senza ``enable_gqa``: ``ar.model.backbone``): memoria
      **lineare**, ~0,115 MiB per token piu` i pesi (embedding 0,47 GiB + ~0,04 GiB per
      layer). Coefficiente **empirico**, sonda del 2026-11-23 a L = 16: 8K = 2,0 GiB,
      32K = 4,7, 64K = 8,3, 128K = 15,6 GiB. Quindi 262K non sta in un forward unico.
    """
    attivo = n_token * hidden * 2 / 2**30
    if impl == "eager":
        pesi = L * hidden * hidden * 12 * 2 / 2**30  # ~12*hidden^2 parametri/layer, bf16
        att = n_q * n_token * n_token * 2 / 2**30
        return round(attivo + pesi + att, 2)
    pesi = 0.47 + 0.04 * L
    return round(pesi + n_token * 0.115 / 1024, 2)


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
    p.add_argument("--attn", default="eager", help="impl di attenzione, es. sdpa,eager")
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=0.0,
        help="minimo di VRAM libera per misurare (0 = senza gate); le righe sotto soglia "
        "vengono registrate come rinviate",
    )
    p.add_argument(
        "--pianifica",
        action="store_true",
        help="stampa il piano con le stime di memoria e non tocca la GPU",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from ar.gpu_guard import rifiuta_se_strata

    rifiuta_se_strata("throughput_encode.py")  # Strata occupa tutta la GPU: niente job in parallelo

    import torch

    import ar
    from ar.model.backbone import Backbone

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    taglie = [int(x) for x in a.sizes.split(",") if x.strip()]
    livelli = [int(x) for x in a.L.split(",") if x.strip()]
    impl_richieste = [x.strip() for x in a.attn.split(",") if x.strip()]
    hidden = int(getattr(cfg.backbone, "hidden_size", 1024) or 1024)
    n_q = cfg.backbone.attention.n_query_heads
    head_dim = cfg.backbone.attention.head_dim

    if a.pianifica:
        print(f"piano: L {livelli} x taglie {taglie} x attn {impl_richieste}")
        print("| L | token | attn | stima GiB |")
        print("| --- | --- | --- | --- |")
        for L in livelli:
            for n in taglie:
                for impl in impl_richieste:
                    print(
                        f"| {L} | {n} | {impl} | "
                        f"{stima_gib(n, L, hidden, n_q, head_dim, impl)} |"
                    )
        print(f"gate: {a.min_free_gib} GiB di VRAM libera minima")
        return 0

    device = a.device
    if device == "auto":
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 1e9 > 10:
            device = "cuda"
        else:
            device = "cpu"
    totale_gib = 0.0
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        # fail-fast: su Windows (WDDM) senza un tetto il driver puo` riversare la memoria
        # in RAM di sistema e la misura diventa lentissima e senza senso invece di un OOM
        torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)
        totale_gib = torch.cuda.get_device_properties(0).total_memory / 2**30

    run_dir = new_run.create_run(
        "throughput-encode", config_dir=ROOT / "configs", runs_dir=a.runs_dir
    )
    righe: list[dict] = []
    rinviate = 0
    for L in livelli:
        for impl in impl_richieste:
            cfg_L = dataclasses.replace(cfg.backbone, layer=L, attn_impl=impl)
            t0 = time.perf_counter()
            try:
                bb = Backbone(cfg_L, device=None if device == "cpu" else "cuda")
            except Exception as e:
                righe.append(
                    {"L": L, "attn": impl, "token": None, "esito": f"caricamento fallito: {e}"}
                )
                continue
            if device == "cpu":
                bb.model = bb.model.to("cpu")
            carico = round(time.perf_counter() - t0, 1)
            for n in taglie:
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                    libera_gib = torch.cuda.mem_get_info()[0] / 2**30
                    richiesta = stima_gib(n, L, hidden, n_q, head_dim, impl)
                    if richiesta > FATTORE_NON_FATTIBILE * totale_gib:
                        righe.append(
                            {
                                "L": L,
                                "attn": impl,
                                "token": n,
                                "device": device,
                                "esito": (
                                    f"non fattibile: ~{richiesta} GiB stimati contro "
                                    f"{totale_gib:.0f} GiB di VRAM (non e` un rinvio)"
                                ),
                            }
                        )
                        print(f"L={L} {impl} {n} token: NON FATTIBILE (~{richiesta} GiB)")
                        continue
                    # Il gate dice solo "la GPU e` occupata da altro" (--min-free-gib). Se la
                    # stima supera la VRAM libera si tenta comunque: il tetto del 90% la
                    # trasforma in un OOM registrato, non in un rinvio che nasconde il dato.
                    if libera_gib < a.min_free_gib:
                        rinviate += 1
                        righe.append(
                            {
                                "L": L,
                                "attn": impl,
                                "token": n,
                                "device": device,
                                "esito": (
                                    f"rinviata: {libera_gib:.1f} GiB liberi, ne servono "
                                    f"~{richiesta} (gate {a.min_free_gib})"
                                ),
                            }
                        )
                        print(f"L={L} {impl} {n} token: RINVIATA ({libera_gib:.1f} GiB liberi)")
                        continue
                try:
                    mis = bb.throughput(n, device=device, reps=a.reps)
                    mis.update(
                        {
                            "L": L,
                            "attn": impl,
                            "secondi_caricamento": carico,
                            "device": device,
                            "esito": "ok",
                        }
                    )
                    righe.append(mis)
                    print(
                        f"L={L} {impl} {n} token: {mis['token_s']:,} token/s "
                        f"({mis['secondi']} s, {mis.get('picco_MiB', 0)} MiB)"
                    )
                except Exception as e:
                    righe.append(
                        {
                            "L": L,
                            "attn": impl,
                            "token": n,
                            "device": device,
                            "esito": f"{type(e).__name__}: {str(e)[:160]}",
                        }
                    )
                    print(f"L={L} {impl} {n} token: FALLITO {type(e).__name__}")
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
            bb.model.to("meta")
            del bb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    saltate = [
        {
            "L": L,
            "attn": impl,
            "token": n,
            "device": device,
            "esito": MOTIVO_LUNGHE,
        }
        for L in livelli
        for impl in impl_richieste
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
    colonne = ["L", "attn", "token", "device", "secondi", "token_s", "picco_MiB", "esito"]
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
                f"- comando: `python bench/throughput_encode.py --L {a.L} --sizes {a.sizes} "
                f"--attn {a.attn} --min-free-gib {a.min_free_gib}`",
                f"- commit `{new_run.git_commit(ROOT)}` | device: {device} | reps: {a.reps}",
                f"- GPU: {new_run.gpu_description()}",
                f"- attn_impl: {a.attn} (kernel Gated DeltaNet = V4, non installati)",
                f"- misure riuscite: {len(ok)} su {len(tutte)} righe; rinviate per GPU: {rinviate}",
                "",
                "| L | attn | token | token/s | secondi | picco MiB | esito |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {r.get('L')} | {r.get('attn', '')} | {r.get('token')} | {r.get('token_s', '')} "
                f"| {r.get('secondi', '')} | {r.get('picco_MiB', '')} | {r.get('esito')} |"
                for r in tutte
            ]
            + [
                "",
                "Note: `non fattibile` = la stima supera 2x la VRAM (eager a >= 128K: la "
                "matrice di attenzione da sola e` centinaia di GiB). Una riga con "
                "`OutOfMemoryError` e` un tentativo reale fermato dal tetto del "
                f"{int(FRAZIONE_MEMORIA * 100)}% della VRAM. Kernel Gated DeltaNet: "
                "implementazione PyTorch di riferimento (V4).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    if best:
        print(
            f"migliore: L={best['L']} {best.get('attn', '')} {best['token']} token "
            f"-> {best['token_s']:,} token/s"
        )
    if rinviate:
        print(f"rinviate per GPU occupata: {rinviate} righe (ripetere nella finestra libera)")
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
