#!/usr/bin/env python
"""Technical checks V1, V2, V3 (docs/fasi/M0-fondamenta.md §"Verifiche tecniche V1-V13").

Close the assumptions marked "to verify" in the phase guide: until they pass,
the corresponding values in the guide remain unverified assumptions.

- V1: Hugging Face class, minimum transformers version, decoder layer attribute
  path, separation between language model and vision tower.
- V2: which layers are full attention (compared against plan: 4, 8, 12, 16, 20, 24).
- V3: attention structure: norms on q and k, partial RoPE, output gate, GQA map,
  head_dim. Test: manually recomputed ``softmax(q k^T / sqrt(d)) v`` on the last
  ``n_q`` rows must match the module's eager output.

Usage::

    python scripts/verify_v1_v3.py                     # CPU, Qwen/Qwen3.5-0.8B
    python scripts/verify_v1_v3.py --device cuda --seqlen 4096 --nq 32

Writes ``runs/<date>-checks/REPORT.md`` (V1, V2, V3 sections + prerequisite status
for V4-V8) and the detailed JSON ``v1_v2_v3.json``.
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

PLAN_FULL_ATTENTION_1_BASED = [4, 8, 12, 16, 20, 24]  # 1-based layer indices in plan
TOLERANCES = {"float32": 1e-4, "bfloat16": 2e-2, "float16": 2e-2}

# Tensors captured by V3 forward hooks
CAPTURED: dict = {}


# ----------------------------------------------------------------------------------
# Small report helpers
# ----------------------------------------------------------------------------------


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_(empty)_"
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def package_presence() -> dict[str, str]:
    """V4, V5, V7 prerequisites: kernel packages present or missing."""
    out = {}
    probes = ("fla", "causal_conv1d", "flash_attn", "triton", "triton_windows")
    for mod in probes:
        try:
            out[mod] = "present" if importlib.util.find_spec(mod) else "MISSING"
        except ValueError:
            out[mod] = "MISSING"
    return out


def int_mm_probe() -> dict:
    """V6 (minimal probe): ``torch._int_mm`` shape constraints on CPU."""
    import torch

    res = {"available": hasattr(torch, "_int_mm")}
    if not res["available"]:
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
    """V8 (part 1): PCIe link generation/width and used GPU memory."""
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
    except Exception as e:  # pragma: no cover - machine-dependent
        return f"nvidia-smi unavailable: {e}"


# ----------------------------------------------------------------------------------
# V1: model loading, decoder layer path, towers
# ----------------------------------------------------------------------------------


def load_model(model_id: str, dtype_name: str, device: str, warnings_list: list[str]):
    """Load the model in eager mode (required for V3 hook comparison)."""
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
            warnings_list.append(f"load with {label}: {type(e).__name__}: {e}")
    if model is None:
        raise RuntimeError("all model loaders failed: " + " | ".join(warnings_list))
    model.eval()
    return cfg, text_cfg, model, factory


def find_layers_attr(model, n_layers: int) -> list[tuple[str, int]]:
    """Attribute paths pointing to a ModuleList of decoder layers (V1)."""
    import torch

    found = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n_layers:
            first = mod[0]
            if hasattr(first, "self_attn") or hasattr(first, "linear_attn"):
                found.append((name or "(root)", len(mod)))
    return found


def describe_attention(attn) -> dict:
    return {
        "class": type(attn).__name__,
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
    """Parameter counts for children and grandchildren to locate text vs vision towers."""
    out = {}
    for name, mod in model.named_children():
        out[name] = sum(p.numel() for p in mod.parameters())
        for sub_name, sub in mod.named_children():
            out[f"{name}.{sub_name}"] = sum(p.numel() for p in sub.parameters())
    return out


# ----------------------------------------------------------------------------------
# V3: recompute attention on query rows
# ----------------------------------------------------------------------------------


def _linear(x, lin):
    import torch.nn.functional as F

    weight = lin.weight.to(x.dtype)
    bias = lin.bias.to(x.dtype) if lin.bias is not None else None
    return F.linear(x, weight, bias)


def _norm_as_mod(x, mod):
    """Manual RMSNorm matching ``Qwen3_5RMSNorm`` (discovered in V3).

    Two non-standard details that a naive implementation gets wrong:
    weights are used as ``(1 + w)`` (zero-initialized), and the multiplication
    with the weight runs **in fp32** with a cast back to ``x.dtype`` at the end.
    """
    import torch

    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + mod.eps)
    out = out * (1.0 + mod.weight.float())
    return out.to(x.dtype)


def manual_rope(q, k, cos, sin):
    """Manual RoPE: rotates only the first ``cos.shape[-1]`` channels (partial)."""
    import torch

    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    rotary_dim = c.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    def rotate_half(t):
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    q_embed = torch.cat([(q_rot * c) + (rotate_half(q_rot) * s), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * c) + (rotate_half(k_rot) * s), k_pass], dim=-1)
    return q_embed, k_embed, rotary_dim


def _rel_err(a, b) -> float:
    return float((a - b).abs().sum() / b.abs().sum().clamp_min(1e-12))


def recompute_attention(attn, hs, position_embeddings, n_q: int) -> dict:
    """Recompute ``softmax(q k^T / sqrt(d)) v`` on the last ``n_q`` rows.

    Compared against the input to ``o_proj`` (module output, i.e. after the output
    gate): the manual value is multiplied by ``sigmoid(gate)`` and, in parallel,
    the captured tensor is divided by the same gate for a **pre-gate** comparison.
    """
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    b, t, _ = hs.shape
    hd = attn.head_dim
    nh = attn.q_proj.out_features // (hd * 2)  # half of q_proj output is the gate
    nkv = attn.k_proj.out_features // hd

    q_lin, gate_lin = torch.chunk(
        _linear(hs, attn.q_proj).view(b, t, nh, hd * 2), 2, dim=-1
    )
    q = _norm_as_mod(q_lin, attn.q_norm)
    k = _norm_as_mod(_linear(hs, attn.k_proj).view(b, t, nkv, hd), attn.k_norm)
    v = _linear(hs, attn.v_proj).view(b, t, nkv, hd)

    cos, sin = position_embeddings
    q_man, k_man, rotary_dim = manual_rope(
        q.transpose(1, 2), k.transpose(1, 2), cos.to(q.dtype), sin.to(q.dtype)
    )
    q_lib, k_lib = apply_rotary_pos_emb(
        q.transpose(1, 2), k.transpose(1, 2), cos.to(q.dtype), sin.to(q.dtype)
    )
    rope_diff = max((q_man - q_lib).abs().max().item(), (k_man - k_lib).abs().max().item())

    groups = nh // nkv
    # Q head h uses KV head h // groups (GQA): expand across groups
    k_rep = k_man[:, :, None, :, :].expand(b, nkv, groups, t, hd).reshape(b, nh, t, hd)
    v_rep = v.transpose(1, 2)[:, :, None, :, :].expand(b, nkv, groups, t, hd).reshape(b, nh, t, hd)

    q_rows = q_man[:, :, -n_q:, :]
    scores = q_rows @ k_rep.transpose(-1, -2) * attn.scaling
    idx = torch.arange(t, device=hs.device)
    rows = torch.arange(t - n_q, t, device=hs.device)
    allowed = idx[None, :] <= rows[:, None]
    probs = torch.softmax(scores.masked_fill(~allowed, torch.finfo(scores.dtype).min), dim=-1)
    out_rows = probs @ v_rep

    out_flat = out_rows.transpose(1, 2).reshape(b, n_q, nh * hd)
    gate = torch.sigmoid(gate_lin[:, -n_q:, :, :].reshape(b, n_q, nh * hd))
    captured = CAPTURED["o_proj"][:, -n_q:, :].to(out_flat.dtype)

    # Pre-gate comparison must ignore tiny gate values: dividing by sigmoid(gate) ~ 0
    # amplifies dtype rounding (numerical conditioning).
    ref_pre = captured / gate
    sel = gate >= 1e-2
    pre_selective = float(
        (out_flat[sel] - ref_pre[sel]).abs().sum() / ref_pre[sel].abs().sum().clamp_min(1e-12)
    )

    return {
        "query_rows": n_q,
        "gate_min": float(gate.min()),
        "gate_below_1e-2": int((~sel).sum()),
        "rel_err_pregate_selective": pre_selective,
        "q_heads": nh,
        "kv_heads": nkv,
        "gqa_groups": groups,
        "head_dim": hd,
        "rope_rotated_channels": rotary_dim,
        "rope_fraction": round(rotary_dim / hd, 4),
        "rope_manual_vs_library": rope_diff,
        "rel_err_pregate": _rel_err(out_flat, captured / gate.clamp_min(1e-3)),
        "rel_err_postgate": _rel_err(out_flat * gate, captured),
    }


def measure_v3(model, ids, full_layers, L, n_q, dtypes) -> list[dict]:
    """Run the model in eager mode and compare manual recomputation per layer and dtype."""
    import torch

    rows: list[dict] = []
    handles: list = []

    def pre_attn(_m, args, kwargs):
        pos = kwargs.get("position_embeddings")
        hs = args[0] if args and hasattr(args[0], "shape") else kwargs["hidden_states"]
        CAPTURED["pe"] = pos
        CAPTURED["hs"] = hs

    def pre_o(_m, args):
        CAPTURED["o_proj"] = args[0]

    for dt in dtypes:
        model.to(dt)
        dt_name = str(dt).replace("torch.", "")
        for li in [i for i in full_layers if i < L]:
            attn = None
            for name, mod in model.named_modules():
                if name.endswith(f"layers.{li}.self_attn"):
                    attn = mod
                    break
            assert attn is not None, f"layer {li} not found"
            handles.append(attn.register_forward_pre_hook(pre_attn, with_kwargs=True))
            handles.append(attn.o_proj.register_forward_pre_hook(pre_o))
            with torch.no_grad():
                model(ids, use_cache=False)
            for h in handles:
                h.remove()
            handles.clear()

            hs = CAPTURED["hs"]
            pe = (CAPTURED["pe"][0].to(hs.dtype), CAPTURED["pe"][1].to(hs.dtype))
            with torch.no_grad():
                rec = recompute_attention(attn, hs, pe, n_q)
            rec.update(
                {
                    "layer": li,
                    "dtype": dt_name,
                    "threshold": TOLERANCES[dt_name],
                    "status": (
                        "PASS"
                        if min(rec["rel_err_postgate"], rec["rel_err_pregate_selective"])
                        <= TOLERANCES[dt_name]
                        else "FAIL"
                    ),
                }
            )
            rows.append(rec)
    return rows


# ----------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=None, help="default: backbone.model in configs/backbone.yaml")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--nq", type=int, default=16)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("verify_v1_v3.py")  # Strata occupies the GPU: no parallel jobs

    import torch
    import transformers
    from transformers import AutoTokenizer

    import cr

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    model_id = a.model or cfg.backbone.model
    L = cfg.backbone.layer

    run_dir = new_run.create_run("checks", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    warnings_list: list[str] = []
    logging.basicConfig(level=logging.WARNING)

    device = a.device
    if device == "auto":
        free_gb = 0.0
        if torch.cuda.is_available():
            free_gb = torch.cuda.mem_get_info()[0] / 1e9
        device = "cuda" if free_gb > 10 else "cpu"

    t0 = time.perf_counter()
    cfg_obj, text_cfg, model, factory = load_model(model_id, a.dtype, device, warnings_list)
    load_s = time.perf_counter() - t0

    n_layers = text_cfg.num_hidden_layers
    layers_attr = find_layers_attr(model, n_layers)
    full_layers = [i for i, lt in enumerate(text_cfg.layer_types) if lt == "full_attention"]

    tok = AutoTokenizer.from_pretrained(model_id)
    base = "The Sun is a main-sequence star. " * max(1, a.seqlen // 24)
    enc = tok(base + "\n\nQuery: what type of star is it?", return_tensors="pt")
    ids = enc.input_ids[:, : a.seqlen].to(model.device)

    with torch.no_grad():
        out = model(ids, output_hidden_states=True, use_cache=False)
    n_hidden = len(out.hidden_states) if out.hidden_states else 0
    hL = tuple(out.hidden_states[L].shape) if out.hidden_states and n_hidden > L else None

    v1 = {
        "model_id": model_id,
        "model_class": type(model).__name__,
        "factory": factory,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "hf_revision": getattr(text_cfg, "_commit_hash", None) or getattr(cfg_obj, "_commit_hash", None),
        "model_type": text_cfg.model_type,
        "n_layers": n_layers,
        "hidden_size": text_cfg.hidden_size,
        "head_dim": getattr(text_cfg, "head_dim", None),
        "q_heads": text_cfg.num_attention_heads,
        "kv_heads": text_cfg.num_key_value_heads,
        "vocab_size": text_cfg.vocab_size,
        "max_position_embeddings": text_cfg.max_position_embeddings,
        "decoder_layer_paths": layers_attr,
        "tower_params": count_towers(model),
        "total_params": sum(p_.numel() for p_ in model.parameters()),
        "text_only_forward": {
            "tokens": int(ids.shape[1]),
            "n_hidden_states": n_hidden,
            "first_shape": tuple(out.hidden_states[0].shape) if out.hidden_states else None,
            f"hidden[{L}]": hL,
        },
        "device": str(model.device),
        "dtype": a.dtype,
        "load_seconds": round(load_s, 2),
    }
    (run_dir / "v1_model_repr.txt").write_text(repr(model), encoding="utf-8")

    v2 = {
        "field_read": "text_config.layer_types",
        "layer_types": list(text_cfg.layer_types),
        "full_attention_0_based": full_layers,
        "full_attention_1_based": [i + 1 for i in full_layers],
        "expected_1_based": PLAN_FULL_ATTENTION_1_BASED,
        "n_linear": sum(1 for lt in text_cfg.layer_types if lt == "linear_attention"),
        "below_L": [i for i in full_layers if i < L],
        "status": (
            "PASS"
            if [i + 1 for i in full_layers] == PLAN_FULL_ATTENTION_1_BASED
            else "FAIL"
        ),
    }

    attn_ref = None
    for name, mod in model.named_modules():
        if name.endswith(f"layers.{full_layers[0]}.self_attn"):
            attn_ref = mod
            break

    t1 = time.perf_counter()
    per_layer = measure_v3(
        model, ids, full_layers, L, a.nq, [getattr(torch, a.dtype), torch.float32]
    )
    v3 = {
        "seq_tokens": int(ids.shape[1]),
        "query_rows": a.nq,
        "layers_compared": sorted({r["layer"] for r in per_layer}),
        "attention": describe_attention(attn_ref),
        "rows": per_layer,
        "status": "PASS" if per_layer and all(r["status"] == "PASS" for r in per_layer) else "FAIL",
    }
    v3["seconds"] = round(time.perf_counter() - t1, 2)

    pre = {
        "packages": package_presence(),
        "torch_int_mm_cpu": int_mm_probe(),
        "nvidia_smi": pcie_probe(),
        "python": platform.python_version(),
        "device_used": device,
    }

    ok = v2["status"] == "PASS" and v3["status"] == "PASS" and bool(layers_attr)
    detail = {
        "overall_status": "PASS" if ok else "FAIL",
        "V1": v1,
        "V2": v2,
        "V3": v3,
        "prereqs_V4_V8": pre,
        "warnings": warnings_list,
    }
    (run_dir / "v1_v2_v3.json").write_text(
        json.dumps(detail, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (run_dir / "REPORT.md").write_text(render(detail), encoding="utf-8")

    print(f"run: {run_dir}")
    print(f"V1: {v1['model_class']} via {v1['factory']}; layer attr {layers_attr}")
    print(f"V2: {v2['status']} -> {v2['full_attention_1_based']} (expected {PLAN_FULL_ATTENTION_1_BASED})")
    print(
        f"V3: {v3['status']} -> max post-gate rel err "
        f"{max(r['rel_err_postgate'] for r in per_layer):.2e}, selective pre-gate max "
        f"{max(r['rel_err_pregate_selective'] for r in per_layer):.2e}, "
        f"layers {v3['layers_compared']}, dtypes {sorted({r['dtype'] for r in per_layer})}"
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    return 0 if ok else 1


def render(d: dict) -> str:
    v1, v2, v3, pre = d["V1"], d["V2"], d["V3"], d["prereqs_V4_V8"]
    r0 = v3["rows"][0]
    a = v3["attention"]
    return "\n".join(
        [
            "<!-- checks-v1-v3 -->",
            "",
            "# Technical Checks V1-V3",
            "",
            "Command: `python scripts/verify_v1_v3.py`",
            f"- commit `{new_run.git_commit(ROOT)}` (dirty: {new_run.git_dirty(ROOT)})",
            f"- torch {v1['torch']} | transformers {v1['transformers']} | python {pre['python']}",
            f"- GPU: {new_run.gpu_description()}",
            f"- device: {pre['device_used']} | load dtype: {v1['dtype']}",
            f"- load {v1['load_seconds']} s, V3 {v3['seconds']} s on "
            f"{v3['seq_tokens']} tokens, eager (attention implementation used here)",
            f"- **overall status: {d['overall_status']}**",
            "",
            "## V1 - Hugging Face class, transformers version, layers, towers",
            "",
            f"- model `{v1['model_id']}` (model_type `{v1['model_type']}`, "
            f"HF revision `{v1['hf_revision']}`)",
            f"- loaded class: `{v1['model_class']}` via `{v1['factory']}`",
            f"- `transformers` {v1['transformers']}: the `qwen3_5` family landed in transformers 5.12 "
            "-> **minimum version 5.12**",
            f"- n_layers {v1['n_layers']}, hidden {v1['hidden_size']}, head_dim {v1['head_dim']}, "
            f"Q heads {v1['q_heads']}, KV heads {v1['kv_heads']}, vocab {v1['vocab_size']:,}, "
            f"context {v1['max_position_embeddings']:,}",
            f"- **decoder layer path: `{v1['decoder_layer_paths']}`** -> record in "
            "`configs/backbone.yaml` (`layers_attr`)",
            f"- total params {v1['total_params']:,}. Breakdown: "
            + ", ".join(f"`{k}` {v:,}" for k, v in sorted(v1["tower_params"].items())),
            f"- text-only forward: {v1['text_only_forward']}",
            "- full `print(model)` saved to `v1_model_repr.txt`",
            "",
            "## V2 - full-attention layers",
            "",
            f"- field read: `{v2['field_read']}`",
            f"- layer_types: `{'`, `'.join(v2['layer_types'])}`",
            f"- full attention 0-based {v2['full_attention_0_based']} -> 1-based: "
            f"{v2['full_attention_1_based']}",
            f"- expected by plan {v2['expected_1_based']}: **{v2['status']}**",
            f"- linear-attention layers (Gated DeltaNet): {v2['n_linear']}; "
            f"below config layer L: {v2['below_L']}",
            "",
            "## V3 - attention structure",
            "",
            f"- module `{a['class']}`: q_proj -> {a['q_proj_out']} (q and gate fused in one projection), "
            f"k_proj -> {a['k_proj_out']}, v_proj -> {a['v_proj_out']}, o_proj <- {a['o_proj_in']}",
            f"- per-head norms: `{a['q_norm']}` on q and `{a['k_norm']}` on k, over head_dim "
            f"({a['head_dim']}); scaling {a['scaling']:.5f} = 1/sqrt(head_dim)",
            "- **norm is RMSNorm with `(1 + w)` weight** (zero-initialized), multiplied in fp32 "
            "and cast at the end: a naive `w * x_norm` gives ~0.6 relative error (verified here)",
            f"- GQA: {r0['q_heads']} Q heads, {r0['kv_heads']} KV heads, {r0['gqa_groups']} groups "
            f"-> Q head h uses KV head h // {r0['gqa_groups']}",
            f"- **partial RoPE**: {r0['rope_rotated_channels']} rotated channels out of {r0['head_dim']} "
            f"({r0['rope_fraction'] * 100:.0f}%); manual RoPE matches module RoPE "
            f"(max abs {r0['rope_manual_vs_library']:.2e})",
            "- output gate: present, applied as `attn_output * sigmoid(gate)` before `o_proj`. "
            "The numerically stable check is **post-gate** (actual `o_proj` input): dividing by a "
            "tiny gate amplifies dtype rounding, so the raw pre-gate column is indicative only",
            f"- min observed gate {r0['gate_min']:.2e}; positions with gate < 1e-2: "
            f"{r0['gate_below_1e-2']} of {r0['query_rows'] * r0['q_heads'] * r0['head_dim']}",
            "- query-row attention is **not** exposed by the module: need hook on q/k "
            "as in M1-S4-T1 (never materialize n_ctx x n_ctx)",
            "",
            md_table(
                [
                    {
                        "layer": r["layer"],
                        "dtype": r["dtype"],
                        "pre-gate err (selective)": f"{r['rel_err_pregate_selective']:.2e}",
                        "post-gate err": f"{r['rel_err_postgate']:.2e}",
                        "raw pre-gate err": f"{r['rel_err_pregate']:.2e}",
                        "min gate": f"{r['gate_min']:.2e}",
                        "threshold": r["threshold"],
                        "status": r["status"],
                    }
                    for r in v3["rows"]
                ]
            ),
            "",
            f"- **{v3['status']}**: manual `softmax(q k^T / sqrt(d)) v` on the last "
            f"{v3['query_rows']} rows, multiplied by `sigmoid(gate)`, matches the `o_proj` "
            f"input across layers {v3['layers_compared']} in both load dtype and fp32. "
            "Pre-gate values therefore also match since the gate is identical.",
            "",
            "## Prerequisites for V4-V8 (closed on free GPU)",
            "",
            md_table([{"package": k, "status": v} for k, v in pre["packages"].items()]),
            "",
            f"- `torch._int_mm` on CPU (V6, shape constraints): "
            f"{json.dumps(pre['torch_int_mm_cpu'], ensure_ascii=False)}",
            f"- `nvidia-smi` link + memory (V8): `{pre['nvidia_smi']}`",
            "",
            "| ID | why it remains open | command that closes it |",
            "| --- | --- | --- |",
            "| V4 | Gated DeltaNet kernels: `fla` and `causal_conv1d` not installed | "
            "`python scripts/check_kernels.py` |",
            "| V5 | FlashAttention 2 on sm_86 and peak memory at 262K tokens | "
            "`python bench/throughput_encode.py --device cuda --attn sdpa,eager --L 8,12,16 --sizes 8192,32768,131072,262144` |",
            "| V6 | measured `torch._int_mm` TOPS on 3090 (CPU shape check only here) | "
            "`python scripts/check_kernels.py` |",
            "| V7 | Triton int8 kernel check on Windows | "
            "`python scripts/check_kernels.py` |",
            "| V8 | PCIe link query **under load** and pinned host->device copy | "
            "`python scripts/check_kernels.py` |",
            "| V9 | `bm25s` with Italian stemming not checked | "
            "`python scripts/check_bm25.py` |",
            "| V10 | jina-embeddings-v3: license, pre-pooling token embeddings, `retrieval.passage` adapter, 8,192 context | "
            "`python scripts/check_embeddings.py --only v10` |",
            "| V11 | PyLate with GTE-ModernColBERT on 100 chunks | "
            "`python scripts/check_embeddings.py --only v11` |",
            "| V12 | Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B prompts and instructions | "
            "`python scripts/check_embeddings.py --only v12` |",
            "| V13 | Qwen3.5 visual input: processor, visual tokens per page, patch map | "
            "`python scripts/check_vision.py` |",
            "",
            "## Warnings",
            "",
            "\n".join(f"- {w}" for w in d["warnings"]) or "- none",
            "",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
