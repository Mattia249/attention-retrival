"""GPU guard: no jobs in parallel with Strata, and desktop processes do not count as compute."""

from __future__ import annotations

import pytest

from cr import gpu_guard


def _status(**kw):
    base = {
        "strata_listening": False,
        "gpu_used_mib": 1000,
        "compute_processes": [],
        "wsl_active": False,
    }
    return {**base, **kw}


def test_clear_when_only_desktop_is_running(monkeypatch):
    monkeypatch.setattr(gpu_guard, "status", lambda: _status())
    assert gpu_guard.strata_blockers() == []
    gpu_guard.reject_if_strata_active("test")


def test_port_gpu_wsl_and_compute_block_launch(monkeypatch):
    monkeypatch.setattr(
        gpu_guard,
        "status",
        lambda: _status(
            strata_listening=True,
            gpu_used_mib=20000,
            compute_processes=["123, C:/x/python.exe"],
            wsl_active=True,
        ),
    )
    msg = " | ".join(gpu_guard.strata_blockers())
    assert "8080" in msg and "20000" in msg and "python" in msg and "WSL" in msg


def test_gpu_job_rejects_when_strata_is_active(monkeypatch):
    monkeypatch.setattr(gpu_guard, "status", lambda: _status(strata_listening=True))
    with pytest.raises(gpu_guard.GpuBusyError):
        gpu_guard.reject_if_strata_active("bench")
    monkeypatch.setattr(
        gpu_guard, "status", lambda: _status(compute_processes=["9, C:/s/engine/strata.exe"])
    )
    with pytest.raises(gpu_guard.GpuBusyError):
        gpu_guard.reject_if_strata_active("bench")


def test_desktop_processes_are_not_treated_as_compute(monkeypatch):
    output = (
        "11748, C:/Windows/explorer.exe\n"
        "24104, C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe\n"
        "9, C:/Users/M/.venv/Scripts/python.exe\n"
    )
    monkeypatch.setattr(gpu_guard, "_nvidia_smi", lambda *a: output)
    assert gpu_guard.gpu_compute_processes() == ["9, C:/Users/M/.venv/Scripts/python.exe"]
