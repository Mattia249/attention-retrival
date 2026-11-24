"""Guardia sulla GPU: nessun job in parallelo a Strata, e il desktop non conta come calcolo."""

from __future__ import annotations

import pytest

from ar import gpu_guard


def _stato(**kw):
    base = {
        "strata_in_ascolto": False,
        "gpu_usata_mib": 1000,
        "processi_di_calcolo": [],
        "wsl_attiva": False,
    }
    return {**base, **kw}


def test_via_libera_con_il_solo_desktop(monkeypatch):
    monkeypatch.setattr(gpu_guard, "stato", lambda: _stato())
    assert gpu_guard.problemi_per_strata() == []
    gpu_guard.rifiuta_se_strata("test")


def test_porta_gpu_wsl_e_calcolo_bloccano_l_avvio(monkeypatch):
    monkeypatch.setattr(
        gpu_guard,
        "stato",
        lambda: _stato(
            strata_in_ascolto=True,
            gpu_usata_mib=20000,
            processi_di_calcolo=["123, C:/x/python.exe"],
            wsl_attiva=True,
        ),
    )
    p = " | ".join(gpu_guard.problemi_per_strata())
    assert "8080" in p and "20000" in p and "python" in p and "WSL" in p


def test_un_job_gpu_si_rifiuta_se_strata_e_attivo(monkeypatch):
    monkeypatch.setattr(gpu_guard, "stato", lambda: _stato(strata_in_ascolto=True))
    with pytest.raises(gpu_guard.GpuOccupata):
        gpu_guard.rifiuta_se_strata("bench")
    monkeypatch.setattr(
        gpu_guard, "stato", lambda: _stato(processi_di_calcolo=["9, C:/s/engine/strata.exe"])
    )
    with pytest.raises(gpu_guard.GpuOccupata):
        gpu_guard.rifiuta_se_strata("bench")


def test_i_processi_del_desktop_non_sono_calcolo(monkeypatch):
    uscita = (
        "11748, C:/Windows/explorer.exe\n"
        "24104, C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe\n"
        "9, C:/Users/M/.venv/Scripts/python.exe\n"
    )
    monkeypatch.setattr(gpu_guard, "_nvidia_smi", lambda *a: uscita)
    assert gpu_guard.processi_gpu_di_calcolo() == ["9, C:/Users/M/.venv/Scripts/python.exe"]
