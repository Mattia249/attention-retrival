"""Tests for technical checks V1-V3 (docs/phases/M0-foundations.md).

Two levels:
- **model facts** measured in V1/V3 live in the config and are mutually consistent
  (an inconsistent fact signals that the config was hand-written rather than measured);
- the **record** in ``runs/<date>-verifiche/`` (or ``runs/<date>-checks/``) must report
  PASS and cover V1-V13 (docs/README.md convention: an unrecorded result does not count).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cr

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
ALL_CHECKS = [f"V{i}" for i in range(1, 14)]


@pytest.fixture(scope="module")
def cfg() -> cr.config.ResolvedConfig:
    return cr.config.load(CONFIG_DIR, verbose=False)


def latest_checks_record() -> Path | None:
    candidates = sorted((ROOT / "runs").glob("*-*/v1_v2_v3.json"))
    return candidates[-1].parent if candidates else None


# --- model facts (V1, V2, V3) -----------------------------------------------------


def test_layers_path_is_measured_not_guessed(cfg):
    """V1: truncated backbone runs on the measured layer path, not the hypothesized one."""
    assert cfg.backbone.layers_attr == "model.layers"
    assert cfg.backbone.layers_attr_multimodal == "model.language_model.layers"
    assert cfg.backbone.vision_tower == "model.visual"
    assert len(cfg.backbone.revision) == 40, "HF checkpoint revision, recorded in manifest"


def test_measured_attention_facts(cfg):
    att = cfg.backbone.attention
    assert att.head_dim == 256
    assert (att.n_query_heads, att.n_kv_heads) == (8, 2), "GQA 8Q / 2KV as in the plan"
    assert att.gqa_groups == 4, "Q head h uses KV head h // 4 (M1-S4-T1)"
    assert att.o_proj_in == att.head_dim * att.n_query_heads
    assert att.partial_rotary_factor == 0.25, "partial RoPE"
    assert att.rope_rotated_channels == 64
    assert att.output_gate is True, "output gate present (sigmoid), before o_proj"
    assert att.qkv_fused_gate is True, "q_proj emits q and gate together"
    assert att.norm_weight_one_plus is True, "RMSNorm with (1 + w) weight: V3 details"
    assert (cfg.backbone.hidden_size, cfg.backbone.long_doc_overlap) == (1024, 4096)


def test_full_attention_layers_below_L(cfg):
    """Below L=12 there is full attention at layers 3, 7, 11 (0-based): three head layers."""
    assert cfg.full_attention_layers_upto_L == (3, 7, 11)
    assert len(cfg.backbone.full_attention_layers) == 6, "4, 8, 12, 16, 20, 24 (1-based)"


# --- run records ------------------------------------------------------------------


def test_checks_record_reports_pass():
    record = latest_checks_record()
    if record is None:
        pytest.skip("runs/*-checks/ not present: run `python scripts/verify_v1_v3.py`")
    d = json.loads((record / "v1_v2_v3.json").read_text("utf-8"))
    status = d.get("overall_status") or d.get("esito_generale")
    assert status in ("PASS", "PASSA"), f"unexpected status in {record}: {status}"
    v2_full = d["V2"].get("full_attention_1_based") or d["V2"].get("attenzione_piena_da_1")
    assert v2_full == [4, 8, 12, 16, 20, 24]
    n_lin = d["V2"].get("n_linear") if "n_linear" in d["V2"] else d["V2"].get("n_lineari")
    n_lay = d["V1"].get("n_layers") if "n_layers" in d["V1"] else d["V1"].get("n_layer")
    assert n_lin == n_lay - 6, "remaining layers are Gated DeltaNet"
    rows_key = "rows" if "rows" in d["V3"] else "righe"
    thresh_key = "threshold" if "threshold" in d["V3"][rows_key][0] else "soglia"
    thresholds = {r["dtype"]: r[thresh_key] for r in d["V3"][rows_key]}
    for r in d["V3"][rows_key]:
        err_key = "rel_err_postgate" if "rel_err_postgate" in r else "errore_relativo_postgate"
        rope_key = "rope_manual_vs_library" if "rope_manual_vs_library" in r else "rope_manuale_vs_libreria"
        assert r[err_key] <= thresholds[r["dtype"]], r
        assert r[rope_key] <= 1e-2, "manually recomputed RoPE must match"
    assert {r["dtype"] for r in d["V3"][rows_key]} == {"bfloat16", "float32"}
    fwd = d["V1"].get("text_only_forward") or d["V1"].get("forward_solo_testo")
    hidden_L = fwd.get("hidden[12]")
    assert hidden_L is not None, "V1: hidden state at layer L not recorded"
    assert hidden_L[-1] == d["V1"]["hidden_size"]


def test_report_covers_all_checks():
    """S1 acceptance: the report covers V1-V13 (closed, or open with their command)."""
    record = latest_checks_record()
    if record is None:
        pytest.skip("runs/*-checks/ not present")
    text = (record / "REPORT.md").read_text("utf-8")
    for v in ALL_CHECKS:
        assert v in text, f"{v} does not appear in report: check is not recorded"
    assert "## V1" in text and "## V2" in text and "## V3" in text
    for section in ("torch._int_mm", "nvidia-smi"):
        assert section in text, f"missing prerequisite {section} from report"


def test_open_checks_have_a_command():
    record = latest_checks_record()
    if record is None:
        pytest.skip("runs/*-checks/ not present")
    text = (record / "REPORT.md").read_text("utf-8")
    for v in ("V4", "V5", "V6", "V7", "V8"):
        row = next((r for r in text.splitlines() if r.startswith(f"| {v} ")), None)
        assert row is not None, f"{v}: no row in report"
        assert "`" in row, f"{v}: row must contain the closing command"
