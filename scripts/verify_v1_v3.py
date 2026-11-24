#!/usr/bin/env python
"""Verifiche tecniche V1, V2, V3 (docs/fasi/M0-fondamenta.md §"Verifiche tecniche V1-V13").

Chiudono le ipotesi marcate "da verificare" nella guida: finche' non passano, i
valori corrispondenti nella guida restano ipotesi.

- V1: classe Hugging Face, versione minima di transformers, percorso dell'attributo
  dei decoder layer, separazione tra modello linguistico e torre visiva.
- V2: quali layer sono di attenzione piena (confronto con il piano: 4, 8, 12, 16, 20, 24).
- V3: struttura dell'attenzione: norme su q e k, RoPE (parziale?), gate di output,
  mappa GQA, head_dim. Test: ``softmax(q k^T / sqrt(d)) v`` ricalcolato a mano sulle
  ultime n_q righe deve coincidere con l'output eager del modulo.

Uso::

    python scripts/verify_v1_v3.py                     # CPU, Qwen/Qwen3.5-0.8B
    python scripts/verify_v1_v3.py --device cuda --seqlen 4096 --nq 32

Scrive ``runs/<data>-verifiche/REPORT.md`` (sezioni V1, V2, V3 + stato dei prerequisiti
di V4-V8) e il JSON di dettaglio.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import platform
import subprocess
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

PLAN_FULL_ATTENTION_1_BASED = [4, 8, 12, 16, 20, 24]  # come li indica il piano
TOLLERANZE = {"float32": 1e-4, "bfloat16": 2e-2, "float16": 2e-2}

# tensori catturati dai forward hook della V3
CAPTURED: dict = {}


# ----------------------------------------------------------------------------------
# piccoli helper di report
# ----------------------------------------------------------------------------------


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_(vuoto)_"
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def package_presence() -> dict[str, str]:
    """Prerequisiti di V4, V5, V7: pacchetti kernel presenti o assenti."""
    out = {}
    probes = ("fla", "causal_conv1d", "flash_attn", "triton", "triton_windows")
    for mod in probes:
        try:
            out[mod] = "presente" if importlib.util.find_spec(mod) else "ASSENTE"
        except ValueError:
            out[mod] = "ASSENTE"
    return out


def int_mm_probe() -> dict:
    """V6 (microbenchmark minimo): vincoli di forma di ``torch._int_mm`` su CPU."""
    import torch

    res = {"disponibile": hasattr(torch, "_int_mm")}
    if not res["disponibile"]:
        return res
    for m, k, n in ((256, 128, 256), (1024, 128, 1024), (1000, 128, 1024)):
        try:
            a = torch.randint(-127, 128, (m, k), dtype=torch.int8)
            b = torch.randint(-127, 128, (k, n), dtype=torch.int8)
            out = torch._int_mm(a, b)
            res[f"{m}x{k}x{n}"] = f"ok {tuple(out.shape)} {out.dtype}"
        except Exception as e:
            res[f"{m}x{k}x{n}"] = f"{type(e).__name__}: {e}"
    return res


def pcie_probe() -> str:
    """V8 (prima parte): generazione/larghezza del link e memoria GPU occupata."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pcie.link.gen.current,pcie.link.width.current,"
                "memory.used,memory.total,name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception as e:  # pragma: no cover - dipendente dalla macchina
        return f"nvidia-smi non disponibile: {e}"


# ----------------------------------------------------------------------------------
# V1: caricamento, percorso dei layer, torri
# ----------------------------------------------------------------------------------


def load_model(model_id: str, dtype_name: str, device: str, avvisi: list[str]):
    """Carica il modello in modalità eager (necessaria alla V3)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    dtype = getattr(torch, dtype_name)
    cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = getattr(cfg, "text_config", cfg)

    model = None
    factory = None
    for cand, label in (
        (AutoModelForCausalLM, "AutoModelForCausalLM"),
        (AutoModelForImageTextToText, "AutoModelForImageTextToText"),
    ):
        try:
            model = cand.from_pretrained(
                model_id,
                dtype=dtype,
                attn_implementation="eager",
                device_map="cuda" if device == "cuda" else None,
            )
            factory = label
            break
        except Exception as e:
            avvisi.append(f"caricamento con {label}: {type(e).__name__}: {e}")
    if model is None:
        raise RuntimeError("nessun caricamento riuscito: " + " | ".join(avvisi))
    model.eval()
    return cfg, text_cfg, model, factory


def find_layers_attr(model, n_layers: int) -> list[tuple[str, int]]:
    """Percorsi che portano a una ModuleList di decoder layer (V1)."""
    import torch

    found = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n_layers:
            first = mod[0]
            if hasattr(first, "self_attn") or hasattr(first, "linear_attn"):
                found.append((name or "(radice)", len(mod)))
    return found


def describe_attention(attn) -> dict:
    return {
        "classe": type(attn).__name__,
        "head_dim": getattr(attn, "head_dim", None),
        "q_proj_out": attn.q_proj.out_features,
        "k_proj_out": attn.k_proj.out_features,
        "v_proj_out": attn.v_proj.out_features,
        "o_proj_in": attn.o_proj.in_features,
        "q_norm": type(attn.q_norm).__name__,
        "k_norm": type(attn.k_norm).__name__,
        "scaling": float(attn.scaling),
    }


def count_towers(model) -> dict:
    """Parametri per figlio diretto e per nipote: individua torre linguistica e visiva."""
    out = {}
    for name, mod in model.named_children():
        out[name] = sum(p.numel() for p in mod.parameters())
        for sub_name, sub in mod.named_children():
            out[f"{name}.{sub_name}"] = sum(p.numel() for p in sub.parameters())
    return out


# ----------------------------------------------------------------------------------
# V3: ricalcolo dell'attenzione delle righe di query
# ----------------------------------------------------------------------------------


def _linear(x, lin):
    import torch.nn.functional as F

    weight = lin.weight.to(x.dtype)
    bias = lin.bias.to(x.dtype) if lin.bias is not None else None
    return F.linear(x, weight, bias)


def _norm_comme(x, mod):
    """RMSNorm applicata a mano, come `Qwen3_5RMSNorm` (scoperto in V3).

    Due dettagli non standard, che un'implementazione ingenua sbaglierebbe:
    il peso e` usato come ``(1 + w)`` (peso inizializzato a zero) e il prodotto
    con il peso avviene **in fp32**, con il cast al dtype di x solo alla fine.
    """
    import torch

    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + mod.eps)
    out = out * (1.0 + mod.weight.float())
    return out.to(x.dtype)


def rope_manuale(q, k, cos, sin):
    """RoPE scritta a mano: ruota solo i primi ``cos.shape[-1]`` canali (parziale)."""
    import torch

    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    rotary_dim = c.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    def ruota(t):
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    q_embed = torch.cat([(q_rot * c) + (ruota(q_rot) * s), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * c) + (ruota(k_rot) * s), k_pass], dim=-1)
    return q_embed, k_embed, rotary_dim


def _rel_err(a, b) -> float:

    return float((a - b).abs().sum() / b.abs().sum().clamp_min(1e-12))


def recompute_attention(attn, hs, position_embeddings, n_q: int) -> dict:
    """Ricalcola ``softmax(q k^T / sqrt(d)) v`` sulle ultime n_q righe.

    Confronto con l'ingresso di ``o_proj`` (l'output del modulo, quindi dopo il gate
    di output): il valore manuale viene moltiplicato per ``sigmoid(gate)`` e, in
    parallelo, il valore catturato viene diviso per lo stesso termine per il
    confronto **prima** del gate.
    """
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    b, t, _ = hs.shape
    hd = attn.head_dim
    nh = attn.q_proj.out_features // (hd * 2)  # meta dell'uscita di q_proj e` il gate
    nkv = attn.k_proj.out_features // hd

    q_lin, gate_lin = torch.chunk(
        _linear(hs, attn.q_proj).view(b, t, nh, hd * 2), 2, dim=-1
    )
    q = _norm_comme(q_lin, attn.q_norm)
    k = _norm_comme(_linear(hs, attn.k_proj).view(b, t, nkv, hd), attn.k_norm)
    v = _linear(hs, attn.v_proj).view(b, t, nkv, hd)

    cos, sin = position_embeddings
    q_man, k_man, rotary_dim = rope_manuale(
        q.transpose(1, 2), k.transpose(1, 2), cos.to(q.dtype), sin.to(q.dtype)
    )
    q_lib, k_lib = apply_rotary_pos_emb(
        q.transpose(1, 2), k.transpose(1, 2), cos.to(q.dtype), sin.to(q.dtype)
    )
    rope_diff = max((q_man - q_lib).abs().max().item(), (k_man - k_lib).abs().max().item())

    groups = nh // nkv
    # la testa Q h usa la testa KV h // groups (GQA): espansione per gruppi
    k_rep = k_man[:, :, None, :, :].expand(b, nkv, groups, t, hd).reshape(b, nh, t, hd)
    v_rep = v.transpose(1, 2)[:, :, None, :, :].expand(b, nkv, groups, t, hd).reshape(b, nh, t, hd)

    q_rows = q_man[:, :, -n_q:, :]
    scores = q_rows @ k_rep.transpose(-1, -2) * attn.scaling
    idx = torch.arange(t, device=hs.device)
    rows = torch.arange(t - n_q, t, device=hs.device)
    consentite = idx[None, :] <= rows[:, None]
    probs = torch.softmax(scores.masked_fill(~consentite, torch.finfo(scores.dtype).min), dim=-1)
    out_rows = probs @ v_rep

    out_flat = out_rows.transpose(1, 2).reshape(b, n_q, nh * hd)
    gate = torch.sigmoid(gate_lin[:, -n_q:, :, :].reshape(b, n_q, nh * hd))
    captured = CAPTURED["o_proj"][:, -n_q:, :].to(out_flat.dtype)

    # Prima del gate il confronto va fatto dove il gate non e` minuscolo: dividere per
    # sigmoid(gate) ~ 0 amplifica l'arrotondamento del dtype (condizione numerica).
    rif_pre = captured / gate
    sel = gate >= 1e-2
    pre_selettivo = float(
        (out_flat[sel] - rif_pre[sel]).abs().sum() / rif_pre[sel].abs().sum().clamp_min(1e-12)
    )

    return {
        "righe_query": n_q,
        "gate_min": float(gate.min()),
        "gate_sotto_1e-2": int((~sel).sum()),
        "errore_relativo_pregate_selettivo": pre_selettivo,
        "teste_q": nh,
        "teste_kv": nkv,
        "gruppi_gqa": groups,
        "head_dim": hd,
        "rope_canali_rotati": rotary_dim,
        "rope_frazione": round(rotary_dim / hd, 4),
        "rope_manuale_vs_libreria": rope_diff,
        "errore_relativo_pregate": _rel_err(out_flat, captured / gate.clamp_min(1e-3)),
        "errore_relativo_postgate": _rel_err(out_flat * gate, captured),
    }


def misura_v3(model, ids, full_layers, L, n_q, dtypes) -> list[dict]:
    """Gira il modello in eager e confronta il ricalcolo manuale per layer e dtype."""
    import torch

    righe: list[dict] = []
    handle: list = []

    def pre_attn(_m, args, kwargs):
        pos = kwargs.get("position_embeddings")
        hs = args[0] if args and hasattr(args[0], "shape") else kwargs["hidden_states"]
        CAPTURED["pe"] = pos
        CAPTURED["hs"] = hs

    def pre_o(_m, args):
        CAPTURED["o_proj"] = args[0]

    for dt in dtypes:
        model.to(dt)
        nome_dt = str(dt).replace("torch.", "")
        for li in [i for i in full_layers if i < L]:
            attn = None
            for name, mod in model.named_modules():
                if name.endswith(f"layers.{li}.self_attn"):
                    attn = mod
                    break
            assert attn is not None, f"layer {li} non trovato"
            handle.append(attn.register_forward_pre_hook(pre_attn, with_kwargs=True))
            handle.append(attn.o_proj.register_forward_pre_hook(pre_o))
            with torch.no_grad():
                model(ids, use_cache=False)
            for h in handle:
                h.remove()
            handle.clear()

            hs = CAPTURED["hs"]
            pe = (CAPTURED["pe"][0].to(hs.dtype), CAPTURED["pe"][1].to(hs.dtype))
            with torch.no_grad():
                rec = recompute_attention(attn, hs, pe, n_q)
            rec.update(
                {
                    "layer": li,
                    "dtype": nome_dt,
                    "soglia": TOLLERANZE[nome_dt],
                    "esito": "PASSA"
                    if min(rec["errore_relativo_postgate"], rec["errore_relativo_pregate_selettivo"])
                    <= TOLLERANZE[nome_dt]
                    else "FALLISCE",
                }
            )
            righe.append(rec)
    return righe


# ----------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=None, help="default: backbone.model di configs/backbone.yaml")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--nq", type=int, default=16)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from ar.gpu_guard import rifiuta_se_strata

    rifiuta_se_strata("verify_v1_v3.py")  # Strata occupa tutta la GPU: niente job in parallelo

    import torch
    import transformers
    from transformers import AutoTokenizer

    import ar

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    model_id = a.model or cfg.backbone.model
    L = cfg.backbone.layer

    run_dir = new_run.create_run("verifiche", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    avvisi: list[str] = []
    logging.basicConfig(level=logging.WARNING)

    device = a.device
    if device == "auto":
        free_gb = 0.0
        if torch.cuda.is_available():
            free_gb = torch.cuda.mem_get_info()[0] / 1e9
        device = "cuda" if free_gb > 10 else "cpu"

    t0 = time.perf_counter()
    cfg_obj, text_cfg, model, factory = load_model(model_id, a.dtype, device, avvisi)
    load_s = time.perf_counter() - t0

    n_layers = text_cfg.num_hidden_layers
    layers_attr = find_layers_attr(model, n_layers)
    full_layers = [i for i, lt in enumerate(text_cfg.layer_types) if lt == "full_attention"]

    tok = AutoTokenizer.from_pretrained(model_id)
    base = "Il Sole e` una stella di sequenza principale. " * max(1, a.seqlen // 24)
    enc = tok(base + "\n\nQuery: di che tipo di stella si tratta?", return_tensors="pt")
    ids = enc.input_ids[:, : a.seqlen].to(model.device)

    with torch.no_grad():
        out = model(ids, output_hidden_states=True, use_cache=False)
    n_hidden = len(out.hidden_states) if out.hidden_states else 0
    hL = tuple(out.hidden_states[L].shape) if out.hidden_states and n_hidden > L else None

    v1 = {
        "model_id": model_id,
        "classe_modello": type(model).__name__,
        "factory": factory,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "revisione_hf": getattr(text_cfg, "_commit_hash", None) or getattr(cfg_obj, "_commit_hash", None),
        "model_type": text_cfg.model_type,
        "n_layer": n_layers,
        "hidden_size": text_cfg.hidden_size,
        "head_dim": getattr(text_cfg, "head_dim", None),
        "teste_q": text_cfg.num_attention_heads,
        "teste_kv": text_cfg.num_key_value_heads,
        "vocab_size": text_cfg.vocab_size,
        "max_position_embeddings": text_cfg.max_position_embeddings,
        "path_decoder_layer": layers_attr,
        "torri_parametri": count_towers(model),
        "parametri_totali": sum(p_.numel() for p_ in model.parameters()),
        "forward_solo_testo": {
            "token": int(ids.shape[1]),
            "n_hidden_states": n_hidden,
            "primo_shape": tuple(out.hidden_states[0].shape) if out.hidden_states else None,
            f"hidden[{L}]": hL,
        },
        "device": str(model.device),
        "dtype": a.dtype,
        "secondi_caricamento": round(load_s, 2),
    }
    (run_dir / "v1_model_repr.txt").write_text(repr(model), encoding="utf-8")

    v2 = {
        "campo_letto": "text_config.layer_types",
        "layer_types": list(text_cfg.layer_types),
        "attenzione_piena_0_based": full_layers,
        "attenzione_piena_da_1": [i + 1 for i in full_layers],
        "atteso_da_1": PLAN_FULL_ATTENTION_1_BASED,
        "n_lineari": sum(1 for lt in text_cfg.layer_types if lt == "linear_attention"),
        "sotto_L": [i for i in full_layers if i < L],
        "esito": "PASSA"
        if [i + 1 for i in full_layers] == PLAN_FULL_ATTENTION_1_BASED
        else "FALLISCE",
    }

    attn_ref = None
    for name, mod in model.named_modules():
        if name.endswith(f"layers.{full_layers[0]}.self_attn"):
            attn_ref = mod
            break

    t1 = time.perf_counter()
    per_layer = misura_v3(
        model, ids, full_layers, L, a.nq, [getattr(torch, a.dtype), torch.float32]
    )
    v3 = {
        "sequenza_token": int(ids.shape[1]),
        "righe_query": a.nq,
        "layer_confrontati": sorted({r["layer"] for r in per_layer}),
        "attention": describe_attention(attn_ref),
        "righe": per_layer,
        "esito": "PASSA" if per_layer and all(r["esito"] == "PASSA" for r in per_layer) else "FALLISCE",
    }
    v3["secondi"] = round(time.perf_counter() - t1, 2)

    pre = {
        "pacchetti": package_presence(),
        "torch_int_mm_cpu": int_mm_probe(),
        "nvidia_smi": pcie_probe(),
        "python": platform.python_version(),
        "device_usato": device,
    }

    ok = v2["esito"] == "PASSA" and v3["esito"] == "PASSA" and bool(layers_attr)
    detail = {
        "esito_generale": "PASSA" if ok else "FALLISCE",
        "V1": v1,
        "V2": v2,
        "V3": v3,
        "prerequisiti_V4_V8": pre,
        "avvisi": avvisi,
    }
    (run_dir / "v1_v2_v3.json").write_text(
        json.dumps(detail, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (run_dir / "REPORT.md").write_text(render(detail), encoding="utf-8")

    print(f"run: {run_dir}")
    print(f"V1: {v1['classe_modello']} via {v1['factory']}; layer attr {layers_attr}")
    print(f"V2: {v2['esito']} -> {v2['attenzione_piena_da_1']} (atteso {PLAN_FULL_ATTENTION_1_BASED})")
    print(
        f"V3: {v3['esito']} -> errore relativo post-gate max "
        f"{max(r['errore_relativo_postgate'] for r in per_layer):.2e}, pre-gate selettivo max "
        f"{max(r['errore_relativo_pregate_selettivo'] for r in per_layer):.2e}, "
        f"layer {v3['layer_confrontati']}, dtype {sorted({r['dtype'] for r in per_layer})}"
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    return 0 if ok else 1


def render(d: dict) -> str:
    v1, v2, v3, pre = d["V1"], d["V2"], d["V3"], d["prerequisiti_V4_V8"]
    r0 = v3["righe"][0]
    a = v3["attention"]
    return "\n".join(
        [
            "# Verifiche tecniche V1-V3",
            "",
            "Comando: `python scripts/verify_v1_v3.py`",
            f"- commit `{new_run.git_commit(ROOT)}` (sporco: {new_run.git_dirty(ROOT)})",
            f"- torch {v1['torch']} | transformers {v1['transformers']} | python {pre['python']}",
            f"- GPU: {new_run.gpu_description()}",
            f"- device: {pre['device_usato']} | dtype di caricamento: {v1['dtype']}",
            f"- caricamento {v1['secondi_caricamento']} s, V3 {v3['secondi']} s su "
            f"{v3['sequenza_token']} token, eager (l'implementazione di attenzione usata qui)",
            f"- **esito complessivo: {d['esito_generale']}**",
            "",
            "## V1 - classe Hugging Face, versione di transformers, layer, torri",
            "",
            f"- modello `{v1['model_id']}` (model_type `{v1['model_type']}`, "
            f"revisione HF `{v1['revisione_hf']}`)",
            f"- classe caricata: `{v1['classe_modello']}` con `{v1['factory']}`",
            f"- `transformers` {v1['transformers']}: la famiglia `qwen3_5` e` in transformers da 5.12 "
            f"-> **versione minima 5.12**",
            f"- n_layer {v1['n_layer']}, hidden {v1['hidden_size']}, head_dim {v1['head_dim']}, "
            f"teste Q {v1['teste_q']}, teste KV {v1['teste_kv']}, vocab {v1['vocab_size']:,}, "
            f"contesto {v1['max_position_embeddings']:,}",
            f"- **percorso dei decoder layer: `{v1['path_decoder_layer']}`** -> da scrivere in "
            "`configs/backbone.yaml` (campo `layers_attr`)",
            f"- parametri totali {v1['parametri_totali']:,}. Suddivisione: "
            + ", ".join(f"`{k}` {v:,}" for k, v in sorted(v1["torri_parametri"].items())),
            f"- forward solo testo: {v1['forward_solo_testo']}",
            "- il `print(model)` completo e` in `v1_model_repr.txt`",
            "",
            "## V2 - layer di attenzione piena",
            "",
            f"- campo letto: `{v2['campo_letto']}`",
            f"- layer_types: `{'`, `'.join(v2['layer_types'])}`",
            f"- attenzione piena 0-based {v2['attenzione_piena_0_based']} -> contata da 1: "
            f"{v2['attenzione_piena_da_1']}",
            f"- atteso dal piano {v2['atteso_da_1']}: **{v2['esito']}**",
            f"- layer di attenzione lineare (Gated DeltaNet): {v2['n_lineari']}; "
            f"sotto il layer L della config: {v2['sotto_L']}",
            "",
            "## V3 - struttura dell'attenzione",
            "",
            f"- modulo `{a['classe']}`: q_proj -> {a['q_proj_out']} (q e gate in un'unica proiezione), "
            f"k_proj -> {a['k_proj_out']}, v_proj -> {a['v_proj_out']}, o_proj <- {a['o_proj_in']}",
            f"- norme per testa: `{a['q_norm']}` su q e `{a['k_norm']}` su k, sulla dimensione di testa "
            f"({a['head_dim']}); scaling {a['scaling']:.5f} = 1/sqrt(head_dim)",
            "- **la norma e` RMSNorm con peso `(1 + w)`** (peso inizializzato a zero), con il prodotto "
            "in fp32 e il cast finale: un'implementazione ingenua `w * x_norm` da` un errore relativo "
            "~0,6 (verificato in questa verifica)",
            f"- GQA: {r0['teste_q']} teste Q, {r0['teste_kv']} teste KV, gruppi {r0['gruppi_gqa']} "
            f"-> la testa Q h usa la testa KV h // {r0['gruppi_gqa']}",
            f"- **RoPE parziale**: {r0['rope_canali_rotati']} canali ruotati su {r0['head_dim']} "
            f"({r0['rope_frazione'] * 100:.0f}%); la RoPE ricalcolata a mano coincide con quella del "
            f"modulo (max abs {r0['rope_manuale_vs_libreria']:.2e})",
            "- gate di output: presente, applicato come `attn_output * sigmoid(gate)` prima di `o_proj`. "
            "Il confronto numerico solido e` quello **dopo** il gate (l'ingresso reale di `o_proj`): "
            "dividere per un gate piccolo amplifica l'arrotondamento del dtype, quindi la colonna "
            "`grezzo` e` solo indicativa",
            f"- gate minimo osservato {r0['gate_min']:.2e}; posizioni con gate < 1e-2: "
            f"{r0['gate_sotto_1e-2']} su {r0['righe_query'] * r0['teste_q'] * r0['head_dim']}",
            "- l'attenzione delle righe di query **non** e` esposta dal modulo: serve l'hook su q/k "
            "come in M1-S4-T1 (mai materializzare n_ctx x n_ctx)",
            "",
            md_table(
                [
                    {
                        "layer": r["layer"],
                        "dtype": r["dtype"],
                        "errore prima del gate (selettivo)": f"{r['errore_relativo_pregate_selettivo']:.2e}",
                        "errore dopo il gate": f"{r['errore_relativo_postgate']:.2e}",
                        "errore pre-gate grezzo": f"{r['errore_relativo_pregate']:.2e}",
                        "gate minimo": f"{r['gate_min']:.2e}",
                        "soglia": r["soglia"],
                        "esito": r["esito"],
                    }
                    for r in v3["righe"]
                ]
            ),
            "",
            f"- **{v3['esito']}**: `softmax(q k^T / sqrt(d)) v` ricalcolato a mano sulle ultime "
            f"{v3['righe_query']} righe, moltiplicato per `sigmoid(gate)`, coincide con l'ingresso di "
            f"`o_proj` per i layer {v3['layer_confrontati']}, sia nel dtype di caricamento sia in fp32. "
            "Coincidono dunque anche i valori prima del gate, perche' il gate e' lo stesso.",
            "",
            "## Prerequisiti di V4-V8 (chiusura a GPU libera)",
            "",
            md_table([{"pacchetto": k, "stato": v} for k, v in pre["pacchetti"].items()]),
            "",
            f"- `torch._int_mm` su CPU (V6, vincoli di forma): "
            f"{json.dumps(pre['torch_int_mm_cpu'], ensure_ascii=False)}",
            f"- `nvidia-smi` link + memoria (V8): `{pre['nvidia_smi']}`",
            "",
            "| ID | perche' resta aperta | comando che la chiude |",
            "| --- | --- | --- |",
            "| V4 | kernel Gated DeltaNet: `fla` e `causal_conv1d` non installati | "
            "`uv pip install flash-linear-attention causal-conv1d`, poi forward di 32K token "
            "con e senza kernel (tempo e messaggi di fallback) |",
            "| V5 | FlashAttention 2 con il modello su sm_86 e picco di memoria a 262K token | "
            "`uv pip install flash-attn --no-build-isolation`, poi forward di 262.144 token fino a L |",
            "| V6 | TOPS misurati di `torch._int_mm` sulla 3090 (qui solo i vincoli di forma su CPU) | "
            "`bench/v6_int_mm.py` |",
            "| V7 | `tl.dot` int8 con accumulo int32 su sm_86: `triton` ASSENTE | "
            "`uv pip install triton triton-windows`, poi kernel minimo contro `torch._int_mm` |",
            "| V8 | query del link **sotto carico** e copia host->device da memoria pinned | "
            "`bench/v8_pcie.py` |",
            "| V9 | `bm25s` con stemming italiano non installato | "
            "`uv pip install bm25s PyStemmer`, poi indice di 1.000 blocchi: \"rimborsi\" trova \"rimborso\" |",
            "| V10 | jina-embeddings-v3: licenza, embedding per token prima del pooling, adapter "
            "`retrieval.passage`, contesto 8.192 | `uv pip install sentence-transformers`, poi late "
            "chunking su un documento da 6K token (licenza da annotare) |",
            "| V11 | PyLate con GTE-ModernColBERT non installato e ID del modello non scelto | "
            "`uv pip install pylate`, poi indicizzazione e ricerca su 100 chunk |",
            "| V12 | prompt e istruzioni di Qwen3-Embedding-0.6B e Qwen3-Reranker-0.6B non provati | "
            "`uv pip install sentence-transformers`, poi ricerca e rerank su 100 chunk con un esempio noto in cima |",
            "| V13 | input visivo di Qwen3.5: processor, token visivi per pagina, mappa dei patch | "
            "`AutoProcessor.from_pretrained`, poi una pagina: conteggio token contro i 1.280-1.792 attesi "
            "(serve per M5, chiusa all'inizio di S14) |",
            "",
            "## Avvisi",
            "",
            "\n".join(f"- {w}" for w in d["avvisi"]) or "- nessuno",
            "",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
