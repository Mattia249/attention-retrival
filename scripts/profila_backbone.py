#!/usr/bin/env python
"""Profilo del forward del backbone (Qwen3.5-0.8B troncato a L = 12) a piu' lunghezze.

Per ciascuna lunghezza in ``--token`` (default 32768 131072), su ``torch.randint(0, 1000, (1, n))``:
  1. un forward di riscaldamento, a muro e sincronizzato (include il costo della prima chiamata);
  2. un forward profilato con ``torch.profiler`` (CPU + CUDA). Il suo tempo a muro INCLUDE
     l'overhead del profiler: non e' confrontabile col bench senza profiler.

Dal profilo, due livelli, ciascuno con il proprio totale:
  * kernel CUDA (righe ``DeviceType.CUDA``): tempo GPU, senza doppi conteggi;
  * operazioni CPU (righe ``DeviceType.CPU``): ``self_device_time_total``, cioe' i kernel attribuiti
    a quell'operazione, figli esclusi. Qui ci sono le operazioni aten (matmul, sdpa, cumsum, ...).
    I kernel non attribuiti a nessuna operazione non compaiono qui: sono la differenza tra i due
    totali, che la stampa mette a confronto.
Per ciascun livello: prime 25 righe per tempo, famiglie (regole su sottostringhe del nome) e
nomi di attenzione effettivamente eseguiti; il backend SDPA (flash, mem-efficient, cudnn, math)
si deduce da quei nomi.
Senza ``fla`` e ``causal_conv1d`` il gated deltanet gira nel fallback torch (loop Python sui chunk
da 64 token): le sue matmul finiscono in ``matmul``, il cumsum in ``gated_deltanet``, il resto in
``altro``. La sua quota e' quindi sottostimata: va letta a livello operazioni.

Scrive ``runs/2026-11-26-<nome>/profilo.json`` dopo ogni lunghezza.

Uso (GPU libera, priorita' alta)::

    .venv/Scripts/python.exe -X utf8 scripts/profila_backbone.py --token 32768 131072

Nessun job GPU se gira Strata/llama-server (``ar.gpu_guard``).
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

COPIA_L12 = ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
FRAZIONE_MEMORIA = 0.9  # come hidden_dev.py: fail-fast, niente spill WDDM
DATA = "2026-11-26"
TOP = 25
# regole su sottostringhe (minuscole) del nome: vince la prima famiglia che compare, il resto e' "altro"
FAMIGLIE = (
    ("sdpa_attenzione", ("flash", "efficient", "cudnn", "scaled_dot_product", "fmha")),
    ("gated_deltanet", ("chunk", "delta", "gated", "recurrent", "cumsum", "causal_conv")),
    ("matmul", ("gemm", "matmul", "cutlass", "mm")),
)
PAROLE_ATTENZIONE = ("scaled_dot_product", "attention", "flash", "efficient", "fmha", "cudnn")
N_ATTENZIONE_JSON = 12


def _priorita_processo() -> str:
    """Alza la priorita' del PROPRIO processo a ALTA (Windows) e riporta quella LETTA.

    ``SetPriorityClass`` puo' fallire senza privilegi: si rilegge sempre con ``GetPriorityClass``,
    e nei tempi va il valore letto, non quello richiesto.
    """
    if os.name != "nt":
        return "non misurata (non Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        # handle come HANDLE: senza restype/argtypes ctypes tronca la pseudo-handle (-1) a int
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00000080)  # HIGH_PRIORITY_CLASS
        letta = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"non misurata ({type(e).__name__})"
    if letta == 0:
        return "non letta"
    if letta == 0x00000080:
        return "alta"
    if letta == 0x00000020:  # NORMAL_PRIORITY_CLASS
        return "normale"
    return f"altra ({letta:#x})"


def processi_strata() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def famiglia(nome: str) -> str:
    basso = nome.lower()
    for etichetta, parole in FAMIGLIE:
        if any(p in basso for p in parole):
            return etichetta
    return "altro"


def _per_nome(medie, tipo) -> list[tuple[str, float, int]]:
    """(nome, tempo ms, chiamate) per nome, sommando le righe di un solo tipo di dispositivo."""
    tot: dict[str, list] = {}
    for e in medie:
        if e.device_type != tipo or e.is_user_annotation:
            continue
        r = tot.setdefault(e.key, [0.0, 0])
        r[0] += e.self_device_time_total / 1000.0
        r[1] += e.count
    return [(nome, v[0], v[1]) for nome, v in tot.items()]


def _riga(nome: str, ms: float, n: int, totale_ms: float) -> dict:
    return {
        "nome": nome,
        "cuda_ms": round(ms, 3),
        "pct": round(100.0 * ms / totale_ms, 2) if totale_ms else 0.0,
        "chiamate": n,
    }


def analizza_livello(righe: list[tuple[str, float, int]]) -> dict:
    """Totale, prime 25 righe, famiglie e nomi di attenzione di un livello (kernel o operazioni)."""
    totale_ms = sum(ms for _, ms, _ in righe)
    ordinate = sorted(righe, key=lambda r: r[1], reverse=True)
    somme = {etichetta: 0.0 for etichetta, _ in FAMIGLIE}
    somme["altro"] = 0.0
    for nome, ms, _ in ordinate:
        somme[famiglia(nome)] += ms
    attenzione = [r for r in ordinate if any(p in r[0].lower() for p in PAROLE_ATTENZIONE)]
    return {
        "totale_cuda_ms": round(totale_ms, 3),
        "top": [_riga(*r, totale_ms) for r in ordinate[:TOP]],
        "famiglie": {
            k: {"cuda_ms": round(v, 3), "pct": round(100.0 * v / totale_ms, 2) if totale_ms else 0.0}
            for k, v in somme.items()
        },
        "attenzione": [_riga(*r, totale_ms) for r in attenzione[:N_ATTENZIONE_JSON]],
    }


def backend_sdpa(kernel: list, operazioni: list) -> str:
    """Backend SDPA dedotto dai nomi di attenzione eseguiti (kernel e operazioni)."""
    nomi = " ".join(
        nome.lower() for nome, _, _ in kernel + operazioni if any(p in nome.lower() for p in PAROLE_ATTENZIONE)
    )
    if "flash" in nomi:
        return "flash"
    if "fmha" in nomi or "efficient" in nomi:
        return "mem-efficient"
    if "cudnn" in nomi:
        return "cudnn"
    if "math" in nomi:
        return "math"
    return "non determinato (nessun nome di attenzione)"


def analizza(prof) -> dict:
    from torch.autograd import DeviceType

    medie = prof.key_averages()
    kernel = _per_nome(medie, DeviceType.CUDA)
    operazioni = _per_nome(medie, DeviceType.CPU)
    return {
        "kernel": analizza_livello(kernel),
        "operazioni": analizza_livello(operazioni),
        "backend_sdpa": backend_sdpa(kernel, operazioni),
    }


def stampa(n: int, riscaldamento: float, muro: float, an: dict) -> None:
    k, o = an["kernel"], an["operazioni"]
    print(
        f"\n== n={n}: muro profilato {muro:.2f} s ({n / muro:.0f} tok/s, con overhead del profiler); "
        f"riscaldamento {riscaldamento:.2f} s",
        flush=True,
    )
    print(
        f"   totale CUDA kernel {k['totale_cuda_ms']:.1f} ms | "
        f"totale operazioni CPU attribuite {o['totale_cuda_ms']:.1f} ms",
        flush=True,
    )
    if k["totale_cuda_ms"] == 0:
        print("   ATTENZIONE: tempo CUDA nullo, CUPTI non ha registrato kernel", flush=True)
    for titolo, liv in (("kernel CUDA", k), ("operazioni CPU", o)):
        print(f"   prime {TOP} per tempo, {titolo}:")
        for i, r in enumerate(liv["top"], 1):
            print(
                f"  {i:2d}. {r['cuda_ms']:10.2f} ms {r['pct']:6.2f}%  x{r['chiamate']:<6d} "
                f"{r['nome'][:100]}"
            )
        print(
            f"   famiglie ({titolo}): "
            + "  ".join(f"{f} {v['pct']:.1f}%" for f, v in liv["famiglie"].items())
        )
    for titolo, liv in (("kernel", k), ("operazioni", o)):
        print(f"   nomi di attenzione eseguiti ({titolo}):")
        for r in liv["attenzione"][:10]:
            print(f"     {r['cuda_ms']:10.2f} ms  x{r['chiamate']:<6d} {r['nome'][:100]}")
    print(f"   backend SDPA: {an['backend_sdpa']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nome", default="profilo-backbone")
    p.add_argument("--token", type=int, nargs="+", default=[32768, 131072])
    p.add_argument("--copia", default=str(COPIA_L12), help="copia troncata del backbone")
    a = p.parse_args(argv)
    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print("ATTENZIONE: tempi a priorita' normale", flush=True)

    import torch
    from torch.profiler import ProfilerActivity, profile

    from ar.gpu_guard import rifiuta_se_strata
    from ar.model.backbone import Backbone

    trovati = processi_strata()
    if trovati:
        print("Strata/llama-server in esecuzione: nessun job GPU.\n" + "\n".join(trovati))
        return 3
    rifiuta_se_strata("profila_backbone.py")

    torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)
    t0 = time.perf_counter()
    bb = Backbone.da_copia(a.copia, device="cuda", attn_impl="sdpa")
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != "sdpa":
        print(f"ATTENZIONE: attn_implementation={impl}, richiesta sdpa", file=sys.stderr)
        return 4
    print(f"backbone L={bb.L} attn={impl} caricato in {time.perf_counter() - t0:.1f} s", flush=True)

    cartella = ROOT / "runs" / f"{DATA}-{a.nome}"
    cartella.mkdir(parents=True, exist_ok=True)
    lunghezze: dict[str, dict] = {}
    dati = {
        "nome": a.nome,
        "data": DATA,
        "priorita_processo": priorita,
        "copia": Path(a.copia).name,
        "attn_impl": impl,
        "torch": torch.__version__,
        "frazione_memoria": FRAZIONE_MEMORIA,
        "lunghezze": lunghezze,
    }
    for n in a.token:
        x = torch.randint(0, 1000, (1, n)).cuda()
        t0 = time.perf_counter()
        bb.encode(x)  # riscaldamento: non profilato
        torch.cuda.synchronize()
        riscaldamento = time.perf_counter() - t0
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False
        ) as prof:
            t0 = time.perf_counter()
            bb.encode(x)
            torch.cuda.synchronize()
            muro = time.perf_counter() - t0
        an = analizza(prof)
        lunghezze[str(n)] = {
            "n_token": n,
            "riscaldamento_muro_s": round(riscaldamento, 3),
            "profilato_muro_s": round(muro, 3),
            "profilato_tok_per_s": round(n / muro),
            **an,
        }
        stampa(n, riscaldamento, muro, an)
        (cartella / "profilo.json").write_text(json.dumps(dati, ensure_ascii=False, indent=1), "utf-8")
        del x
    print(f"\nscritto {cartella / 'profilo.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
