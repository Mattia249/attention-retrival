"""Guard for the GPU shared with Strata (the local synthetic generator).

Strata consumes as much GPU memory and system RAM as possible: while it is running,
do not launch GPU jobs (benchmarks, slow tests, WSL kernels) and keep WSL shut down.
This module provides the single shared check used by repo GPU jobs and the Strata
orchestrator.

Note: on Windows (WDDM), ``nvidia-smi --query-compute-apps`` also lists Explorer,
Edge, and the NVIDIA overlay with ``[N/A]`` memory. Therefore we check memory used
and the names of processes that actually perform compute.
"""

from __future__ import annotations

import re
import socket
import subprocess
import sys

STRATA_PORT = 8080
FREE_MIB_THRESHOLD = 4096  # desktop (DWM, Edge, overlay) uses 1-3 GiB when idle
COMPUTE_PROCESSES = re.compile(
    r"(strata|llama|ollama|lmstudio|lm studio|python|torch|vllm|koboldcpp|comfy)",
    re.IGNORECASE,
)


class GpuBusyError(RuntimeError):
    """Raised when the GPU is not free: Strata or another compute job is active."""


def is_port_open(port: int = STRATA_PORT, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def _nvidia_smi(*args: str) -> str:
    return subprocess.run(
        ["nvidia-smi", *args], capture_output=True, text=True, timeout=30, check=False
    ).stdout


def gpu_memory_used_mib() -> int | None:
    """MiB used on GPU 0, or ``None`` if nvidia-smi is unavailable."""
    try:
        lines = (
            _nvidia_smi("--query-gpu=memory.used", "--format=csv,noheader,nounits")
            .strip()
            .splitlines()
        )
        return int(lines[0]) if lines else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def gpu_compute_processes() -> list[str]:
    """GPU process entries that look like compute workloads (not the desktop)."""
    try:
        out = _nvidia_smi("--query-compute-apps=pid,process_name", "--format=csv,noheader")
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.splitlines():
        name = line.split(",", 1)[-1].strip().replace("\\", "/").rsplit("/", 1)[-1]
        if COMPUTE_PROCESSES.search(name):
            found.append(line.strip())
    return found


def is_wsl_active() -> bool:
    """``True`` if a WSL distribution is currently running (Windows)."""
    if not sys.platform.startswith("win"):
        return False
    try:
        out = subprocess.run(
            ["wsl", "-l", "-v"], capture_output=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "running" in out.decode("utf-16-le", errors="ignore").lower().replace("\x00", "")


def status() -> dict:
    return {
        "strata_listening": is_port_open(),
        "gpu_used_mib": gpu_memory_used_mib(),
        "compute_processes": gpu_compute_processes(),
        "wsl_active": is_wsl_active(),
    }


def strata_blockers() -> list[str]:
    """What prevents starting Strata right now (empty list = clear to start)."""
    s = status()
    problems = []
    if s["strata_listening"]:
        problems.append(
            f"port {STRATA_PORT} is already listening (Strata or another server is active)"
        )
    if s["gpu_used_mib"] is not None and s["gpu_used_mib"] > FREE_MIB_THRESHOLD:
        problems.append(
            f"GPU already in use: {s['gpu_used_mib']} MiB (threshold {FREE_MIB_THRESHOLD})"
        )
    if s["compute_processes"]:
        problems.append(f"compute processes on GPU: {s['compute_processes']}")
    if s["wsl_active"]:
        problems.append("WSL is running (wsl --shutdown)")
    return problems


def reject_if_strata_active(caller: str = "GPU job") -> None:
    """Call at the start of every GPU job: aborts if Strata is active."""
    s = status()
    if s["strata_listening"] or any("strata" in x.lower() for x in s["compute_processes"]):
        raise GpuBusyError(
            f"{caller}: Strata is active (port {STRATA_PORT}). Wait for synthesis to finish "
            "(data/synth/*.stato.json) or stop the server; do not run GPU jobs in parallel."
        )
