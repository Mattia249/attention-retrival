"""Guardia sulla GPU condivisa con Strata (il generatore locale).

Strata occupa tutta la GPU e tutta la RAM possibili: mentre gira non si lanciano job GPU
(benchmark, test lenti, kernel in WSL) e WSL resta spenta. Questo modulo è il controllo
unico, usato dai job GPU del repo e dall'orchestratore di Strata.

Nota: ``nvidia-smi --query-compute-apps`` su Windows (WDDM) elenca anche explorer, Edge e
l'overlay NVIDIA, con memoria ``[N/A]``. Quindi non si guarda "c'è un processo", ma la
memoria usata e i nomi dei processi che davvero calcolano.
"""

from __future__ import annotations

import re
import socket
import subprocess
import sys

PORTA_STRATA = 8080
SOGLIA_MIB_LIBERA = 4096  # il desktop (DWM, Edge, overlay) usa 1-3 GiB senza job in corso
PROCESSI_DI_CALCOLO = re.compile(
    r"(strata|llama|ollama|lmstudio|lm studio|python|torch|vllm|koboldcpp|comfy)", re.IGNORECASE
)


class GpuOccupata(RuntimeError):
    """La GPU non è libera: Strata attivo, o un altro job di calcolo."""


def porta_aperta(porta: int = PORTA_STRATA, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, porta)) == 0


def _nvidia_smi(*argomenti: str) -> str:
    return subprocess.run(
        ["nvidia-smi", *argomenti], capture_output=True, text=True, timeout=30, check=False
    ).stdout


def memoria_gpu_usata_mib() -> int | None:
    """MiB usati sulla GPU 0, o ``None`` senza nvidia-smi."""
    try:
        riga = (
            _nvidia_smi("--query-gpu=memory.used", "--format=csv,noheader,nounits")
            .strip()
            .splitlines()
        )
        return int(riga[0]) if riga else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def processi_gpu_di_calcolo() -> list[str]:
    """Nomi dei processi sulla GPU che sembrano calcolo (non il desktop)."""
    try:
        out = _nvidia_smi("--query-compute-apps=pid,process_name", "--format=csv,noheader")
    except (OSError, subprocess.SubprocessError):
        return []
    trovati = []
    for riga in out.splitlines():
        nome = riga.split(",", 1)[-1].strip().replace("\\", "/").rsplit("/", 1)[-1]
        if PROCESSI_DI_CALCOLO.search(nome):
            trovati.append(riga.strip())
    return trovati


def wsl_attiva() -> bool:
    """``True`` se una distribuzione WSL è in esecuzione (Windows)."""
    if not sys.platform.startswith("win"):
        return False
    try:
        out = subprocess.run(
            ["wsl", "-l", "-v"], capture_output=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "running" in out.decode("utf-16-le", errors="ignore").lower().replace("\x00", "")


def stato() -> dict:
    return {
        "strata_in_ascolto": porta_aperta(),
        "gpu_usata_mib": memoria_gpu_usata_mib(),
        "processi_di_calcolo": processi_gpu_di_calcolo(),
        "wsl_attiva": wsl_attiva(),
    }


def problemi_per_strata() -> list[str]:
    """Cosa impedisce di avviare Strata ora (lista vuota = via libera)."""
    s = stato()
    p = []
    if s["strata_in_ascolto"]:
        p.append(f"la porta {PORTA_STRATA} è già in ascolto (Strata o altro server già attivo)")
    if s["gpu_usata_mib"] is not None and s["gpu_usata_mib"] > SOGLIA_MIB_LIBERA:
        p.append(f"GPU già in uso: {s['gpu_usata_mib']} MiB (soglia {SOGLIA_MIB_LIBERA})")
    if s["processi_di_calcolo"]:
        p.append(f"processi di calcolo sulla GPU: {s['processi_di_calcolo']}")
    if s["wsl_attiva"]:
        p.append("WSL è in esecuzione (wsl --shutdown)")
    return p


def rifiuta_se_strata(chi: str = "job GPU") -> None:
    """Da chiamare all'inizio di ogni job GPU: ferma se Strata è attivo."""
    s = stato()
    if s["strata_in_ascolto"] or any("strata" in x.lower() for x in s["processi_di_calcolo"]):
        raise GpuOccupata(
            f"{chi}: Strata è attivo (porta {PORTA_STRATA}). Aspetta la fine della sintesi "
            "(data/synth/*.stato.json) o ferma il server; non lanciare job GPU in parallelo."
        )
