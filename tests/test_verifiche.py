"""Test delle verifiche tecniche V1-V3 (docs/fasi/M0-fondamenta.md).

Due livelli:
- i **fatti del modello** misurati in V1/V3 sono nella config e sono coerenti tra loro
  (un fatto incoerente segnala che la config e` stata compilata a mano, non misurata);
- il **record** in ``runs/<data>-verifiche/`` deve dire PASSA e coprire V1-V13
  (convenzione di docs/README.md: un risultato senza record non conta).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ar

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
TUTTE_LE_VERIFICHE = [f"V{i}" for i in range(1, 14)]


@pytest.fixture(scope="module")
def cfg() -> ar.config.ResolvedConfig:
    return ar.config.load(CONFIG_DIR, verbose=False)


def ultimo_record_verifiche() -> Path | None:
    candidati = sorted((ROOT / "runs").glob("*-verifiche/v1_v2_v3.json"))
    return candidati[-1].parent if candidati else None


# --- fatti del modello (V1, V2, V3) -------------------------------------------------

def test_percorso_dei_layer_misurato_non_ipotesi(cfg):
    """V1: il backbone troncato gira sul percorso dei layer misurato, non su quello ipotizzato."""
    assert cfg.backbone.layers_attr == "model.layers"
    assert cfg.backbone.layers_attr_multimodale == "model.language_model.layers"
    assert cfg.backbone.torre_visiva == "model.visual"
    assert len(cfg.backbone.revision) == 40, "revisione HF del checkpoint, da annotare nel manifest"


def test_fatti_attenzione_misurati(cfg):
    att = cfg.backbone.attention
    assert att.head_dim == 256
    assert (att.n_query_heads, att.n_kv_heads) == (8, 2), "GQA 8Q / 2KV come nel piano"
    assert att.gqa_groups == 4, "la testa Q h usa la testa KV h // 4 (M1-S4-T1)"
    assert att.o_proj_in == att.head_dim * att.n_query_heads
    assert att.partial_rotary_factor == 0.25, "RoPE parziale"
    assert att.rope_rotated_channels == 64
    assert att.output_gate is True, "gate di output presente (sigmoid), prima di o_proj"
    assert att.qkv_fused_gate is True, "q_proj emette q e gate insieme"
    assert att.norm_weight_one_plus is True, "RMSNorm con peso (1 + w): dettagli V3"
    assert (cfg.backbone.hidden_size, cfg.backbone.long_doc_overlap) == (1024, 4096)


def test_layer_di_attenzione_piena_sotto_L(cfg):
    """Sotto L=12 c`e attenzione piena nei layer 3, 7, 11 (0-based): tre layer di teste."""
    assert cfg.full_attention_layers_upto_L == (3, 7, 11)
    assert len(cfg.backbone.full_attention_layers) == 6, "4, 8, 12, 16, 20, 24 contati da 1"


# --- record delle esecuzioni ------------------------------------------------------

def test_il_record_delle_verifiche_dice_passa():
    record = ultimo_record_verifiche()
    if record is None:
        pytest.skip("runs/*-verifiche/ non presente: eseguire `python scripts/verify_v1_v3.py`")
    d = json.loads((record / "v1_v2_v3.json").read_text("utf-8"))
    assert d["esito_generale"] == "PASSA", f"esito in {record}"
    assert d["V2"]["attenzione_piena_da_1"] == [4, 8, 12, 16, 20, 24]
    assert d["V2"]["n_lineari"] == d["V1"]["n_layer"] - 6, "il resto e` Gated DeltaNet"
    soglie = {r["dtype"]: r["soglia"] for r in d["V3"]["righe"]}
    for r in d["V3"]["righe"]:
        assert r["errore_relativo_postgate"] <= soglie[r["dtype"]], r
        assert r["rope_manuale_vs_libreria"] <= 1e-2, "RoPE ricalcolata a mano deve coincidere"
    assert {r["dtype"] for r in d["V3"]["righe"]} == {"bfloat16", "float32"}
    hidden_L = d["V1"]["forward_solo_testo"].get("hidden[12]")
    assert hidden_L is not None, "V1: hidden state al layer L non registrato"
    assert hidden_L[-1] == d["V1"]["hidden_size"]


def test_il_report_copre_tutte_le_verifiche():
    """Accettazione di S1: il report copre V1-V13 (chiuse, o aperte con il comando)."""
    record = ultimo_record_verifiche()
    if record is None:
        pytest.skip("runs/*-verifiche/ non presente")
    testo = (record / "REPORT.md").read_text("utf-8")
    for v in TUTTE_LE_VERIFICHE:
        assert v in testo, f"{v} non compare nel report: la verifica non e` registrata"
    assert "## V1" in testo and "## V2" in testo and "## V3" in testo
    for sezione in ("torch._int_mm", "nvidia-smi"):
        assert sezione in testo, f"manca dal report il prerequisito {sezione}"


def test_le_verifiche_aperte_hanno_un_comando():
    record = ultimo_record_verifiche()
    if record is None:
        pytest.skip("runs/*-verifiche/ non presente")
    testo = (record / "REPORT.md").read_text("utf-8")
    for v in ("V4", "V5", "V6", "V7", "V8"):
        riga = next((r for r in testo.splitlines() if r.startswith(f"| {v} ")), None)
        assert riga is not None, f"{v}: nessuna riga nel report"
        assert "`" in riga, f"{v}: la riga deve contenere il comando che la chiude"
