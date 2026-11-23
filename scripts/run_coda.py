#!/usr/bin/env python
"""Coda dei job che chiedono la GPU libera (M0-S1-T2, V5, V10-V12).

Uso::

    python scripts/run_coda.py                    # tutta la coda
    python scripts/run_coda.py --solo throughput,kernel
    python scripts/run_coda.py --lascia --min-free-gib 20

Ogni job e` un subprocess con il proprio record in ``runs/``; la coda non si ferma se
un job fallisce e **rinvia** (non esegue a meta`) i job che non hanno VRAM sufficiente,
perche' un numero misurato a GPU occupata non e` un numero di riferimento.

Alla fine scrive ``runs/<data>-coda-gpu/REPORT.md`` e ``coda.json`` e, se il job
``throughput`` misura i 262.144 token a L = 16, aggiorna la riga di **V5** nel report
delle verifiche. Exit: 0 tutto ok, 3 alcune righe rinviate, 1 job falliti.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

PYTHON = Path(sys.executable).name
V5_L = 16
V5_TOKEN = 262144


def job(nomi: str) -> dict:
    """Definizione dei job: comando, serving GPU, chiave del record."""
    return {
        "throughput": {
            "cmd": [
                sys.executable,
                "bench/throughput_encode.py",
                "--device",
                "cuda",
                "--attn",
                "sdpa,eager",
                "--L",
                "8,12,16",
                "--sizes",
                "8192,32768,131072,262144",
                "--min-free-gib",
                "20",
                "--reps",
                "2",
            ],
            "gpu": 20.0,
            "chiude": "tabella di throughput M0-S1-T2 + V5 (262K token, L = 16)",
            "perche": "misura la tabella 8K/32K/128K/262K per L in {8,12,16}",
        },
        "kernel": {
            "cmd": [sys.executable, "scripts/verifiche_kernel.py"],
            "gpu": 8.0,
            "chiude": "V4, V5, V6, V7, V8 (con GPU libera)",
            "perche": "righe di confronto sdpa/eager, TOPS int8, PCIe sotto carico",
        },
        "embeddings": {
            "cmd": [sys.executable, "scripts/verifiche_embeddings.py", "--device", "cuda"],
            "gpu": 6.0,
            "chiude": "V10, V11, V12",
            "perche": "late chunking jina, PyLate/MaxSim, Qwen embedding+rerank",
        },
        "norme": {
            "cmd": [
                sys.executable,
                "bench/norme_hidden_state.py",
                "--tokens",
                "1000000",
                "--layers",
                "8,12,16",
                "--chunk",
                "8192",
            ],
            "gpu": 12.0,
            "chiude": "T4 con chunk 8.192 (tempo e memoria a chunk grande)",
            "perche": "riga di throughput per 1M di token con chunk 8.192",
        },
        "visivo": {
            "cmd": [sys.executable, "scripts/verifiche_visivo.py"],
            "gpu": 0.0,
            "chiude": "V13",
            "perche": "processor e token per pagina (gira su CPU)",
        },
        "bm25": {
            "cmd": [sys.executable, "scripts/verifiche_bm25.py"],
            "gpu": 0.0,
            "chiude": "V9",
            "perche": "bm25s + stemming italiano (gira su CPU)",
        },
    }


def vram_libera_gib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.mem_get_info()[0] / 2**30, 1)
    except Exception:
        pass
    return 999.0


def aggiorna_v5(run_root: Path) -> dict | None:
    """Se il job throughput ha misurato 262.144 token a L = 16, chiude la riga di V5."""
    import new_run

    cartelle = sorted(run_root.glob("*-throughput-encode"), reverse=True)
    if not cartelle:
        return None
    dati = json.loads((cartelle[0] / "throughput.json").read_text("utf-8"))
    riga = next(
        (
            r
            for r in dati.get("righe", [])
            if r.get("L") == V5_L and r.get("token") == V5_TOKEN and r.get("esito") == "ok"
        ),
        None,
    )
    if riga is None:
        return None
    esito = (
        f"forward di {V5_TOKEN:,} token a L = {V5_L} con sdpa: **ok**, "
        f"{riga['token_s']:,} token/s in {riga['secondi']} s, picco {riga.get('picco_MiB')} MiB"
    )
    dir_v = new_run.create_run("verifiche", config_dir=ROOT / "configs", runs_dir=run_root)
    report = dir_v / "REPORT.md"
    testo = report.read_text("utf-8") if report.is_file() else "# Verifiche M0\n"
    marcatore = "<!-- verifiche-v5-262k -->"
    sezione = "\n".join(
        [
            marcatore,
            "",
            "## V5: forward a 262.144 token (chiusura)",
            "",
            "- comando: `python bench/throughput_encode.py --device cuda --attn sdpa,eager "
            "--L 8,12,16 --sizes 8192,32768,131072,262144 --min-free-gib 20`",
            f"- esito: {esito}",
            "- FlashAttention 2 non e` installabile su questa macchina (CUDA 13.0 vs torch "
            "cu128): **si usa sdpa**, che regge i 262.144 token; eager a 262K chiede "
            "~1.025 GiB di sola matrice di attenzione e non sta nei 24 GiB (vedi piano "
            "`--pianifica`)",
            "- stato: **CHIUSA** (memoria e tempo registrati)",
            "",
        ]
    )
    if marcatore in testo:
        inizio = testo.index(marcatore)
        resto = testo[inizio:]
        tag = resto.find("## ", len(marcatore))
        fine = inizio + len(marcatore) + tag if tag > 0 else len(testo)
        testo = testo[:inizio] + sezione + "\n" + testo[fine:]
    else:
        testo = testo.rstrip() + "\n\n" + sezione + "\n"
    report.write_text(testo, encoding="utf-8")
    return {"esito": esito, "report": str(report)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solo", default="", help="esegge solo questi job, es. throughput,kernel")
    p.add_argument("--saltare", default="", help="non eseguire questi job")
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=0.0,
        help="soglia globale aggiuntiva: la coda si ferma se la GPU e` sotto questa soglia",
    )
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--timeout", type=int, default=7200, help="timeout per job, secondi")
    a = p.parse_args(argv)

    definizioni = job("")
    scelti = [x.strip() for x in a.solo.split(",") if x.strip()] or list(definizioni)
    saltati = {x.strip() for x in a.saltare.split(",") if x.strip()}

    import new_run

    run_dir = new_run.create_run("coda-gpu", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    esiti: list[dict] = []
    for nome in scelti:
        if nome not in definizioni:
            print(f"job sconosciuto: {nome}", file=sys.stderr)
            continue
        if nome in saltati:
            esiti.append({"job": nome, "esito": "saltato per richiesta"})
            continue
        definizione = definizioni[nome]
        liberi = vram_libera_gib()
        soglia = max(definizione["gpu"], a.min_free_gib)
        if liberi < soglia:
            esiti.append(
                {
                    "job": nome,
                    "esito": f"rinviata: {liberi} GiB liberi, servono {soglia} GiB",
                    "comando": " ".join(definizione["cmd"]),
                }
            )
            print(f"[{nome}] RINVIATA ({liberi} GiB liberi / {soglia} richiesti)")
            continue
        t0 = time.perf_counter()
        print(f"[{nome}] avvio: {' '.join(definizione['cmd'])}")
        try:
            processo = subprocess.run(
                definizione["cmd"], cwd=str(ROOT), timeout=a.timeout, capture_output=True, text=True
            )
            codice = processo.returncode
            uscita = (processo.stdout or "").strip().splitlines()
            errore = (processo.stderr or "").strip().splitlines()
        except Exception as e:
            codice, uscita, errore = -1, [], [f"{type(e).__name__}: {e}"]
        esito = {
            "job": nome,
            "comando": " ".join(definizione["cmd"]),
            "perche": definizione["perche"],
            "chiude": definizione["chiude"],
            "codice": codice,
            "secondi": round(time.perf_counter() - t0, 1),
            "ultima_riga": uscita[-1] if uscita else "",
            "ultima_urlo": errore[-1] if errore else "",
            "esito": "ok"
            if codice == 0
            else ("rinviata (sotto soglia nel job)" if codice == 3 else "fallita"),
        }
        esiti.append(esito)
        print(f"[{nome}] {esito['esito']} in {esito['secondi']} s | {esito['ultima_riga'][:120]}")

    v5 = aggiorna_v5(Path(a.runs_dir))
    (run_dir / "coda.json").write_text(
        json.dumps({"esiti": esiti, "v5": v5, "gpu_libera_all_inizio": vram_libera_gib()}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Coda GPU",
                "",
                f"- comando: `python scripts/run_coda.py{f' --solo {a.solo}' if a.solo else ''}`",
                f"- commit `{new_run.git_commit(ROOT)}` | GPU libera all'inizio: "
                f"{vram_libera_gib()} GiB | python: `{PYTHON}`",
                "",
                "| job | esito | secondi | chiude | ultima riga |",
                "| --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {e['job']} | **{e['esito']}** | {e.get('secondi', '')} | {e.get('chiude', '')} | "
                f"{str(e.get('ultima_riga', ''))[:70]} |"
                for e in esiti
            ]
            + [
                "",
                "Ogni job ha il proprio record in `runs/` (config.yaml, meta.json, numeri).",
                "",
                "## V5 (262.144 token a L = 16)",
                "",
                f"- {(v5 or {}).get('esito', 'non misurata in questa coda')}",
                "",
                "## Da rileggere dopo la coda",
                "",
                "- `runs/<data>-throughput-encode/REPORT.md` (tabella di M0-S1-T2)",
                "- `runs/<data>-verifiche/REPORT.md` (V4-V13)",
                "- `runs/<data>-embeddings/REPORT.md` (V10-V12)",
                "- `docs/fasi/M0-fondamenta.md`: righe V4, V5, V10, V11, V12 da aggiornare",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    rinviata = any(str(e["esito"]).startswith("rinviata") for e in esiti)
    fallita = any(str(e["esito"]).startswith("fallita") for e in esiti)
    if fallita:
        return 1
    return 3 if rinviata else 0


if __name__ == "__main__":
    raise SystemExit(main())
