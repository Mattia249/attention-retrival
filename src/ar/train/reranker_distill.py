"""LoRA + WiSE-FT distillation pipeline for compact multilingual CPU cross-encoder rerankers.

Distills ``Horizon-Labs/multilingual-reranker-small`` (ModernBERT 22L H=384, 8K RoPE, Apache 2.0,
40+ languages) from calibrated teacher logits (Qwen3-Reranker-4B + mxbai-rerank-large-v2) while
freezing multilingual token embeddings and supporting exact WiSE-FT weight interpolation so
out-of-domain and unseen-language capabilities are preserved.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ar.search.doc_router import clean_cover_excerpt


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around ``nn.Linear`` supporting exact WiSE-FT merge."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, in_f), device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.r), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale
        return out + delta


def inject_lora_reranker(
    model: nn.Module,
    *,
    target_names: Sequence[str] = ("Wqkv", "Wo", "Wi"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    train_head: bool = True,
) -> list[str]:
    """Freeze base weights, inject LoRA into target Linear modules, and unfreeze classification head."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced: list[str] = []
    target_set = set(target_names)
    for mod_name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                # Avoid wrapping classifier/head unless requested
                full_name = f"{mod_name}.{child_name}" if mod_name else child_name
                if full_name.startswith(("head.", "classifier")):
                    continue
                setattr(mod, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced.append(full_name)

    if train_head:
        for name, p in model.named_parameters():
            if name.startswith(("head.", "classifier.", "model.final_norm.")):
                p.requires_grad_(True)
    return replaced


def save_reranker_adapter(
    model: nn.Module,
    out_path: Path | str,
    *,
    base_model_name: str,
    lora_r: int,
    lora_alpha: float,
    target_names: Sequence[str] = ("Wqkv", "Wo", "Wi"),
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save compact trainable state dict (LoRA A/B + head weights) for WiSE-FT export."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lora_sd: dict[str, torch.Tensor] = {}
    head_sd: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        t = p.detach().cpu().float()
        if ".lora_A" in name or ".lora_B" in name:
            lora_sd[name] = t
        else:
            head_sd[name] = t
    payload = {
        "base_model": base_model_name,
        "lora_r": int(lora_r),
        "lora_alpha": float(lora_alpha),
        "target_names": list(target_names),
        "lora_state_dict": lora_sd,
        "head_state_dict": head_sd,
        "meta": extra_meta or {},
    }
    torch.save(payload, out_p)
    return out_p


def export_wise_ft_reranker(
    base_model_name: str,
    adapter_path: Path | str | None,
    alpha: float,
    out_dir: Path | str,
    *,
    local_files_only: bool = True,
) -> Path:
    """Materialize a clean standalone HuggingFace cross-encoder with WiSE-FT weight interpolation.

    ``W_out = W_base + alpha * (W_ft - W_base)`` for all LoRA-adapted Linear layers and
    adapted head/classifier parameters. ``alpha = 0.0`` recovers exact base weights;
    ``alpha = 1.0`` recovers the exact full fine-tuned model.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base_model_name, local_files_only=local_files_only)
    mod = AutoModelForSequenceClassification.from_pretrained(
        base_model_name, local_files_only=local_files_only
    ).eval()

    a_f = float(alpha)
    if adapter_path is not None and a_f != 0.0:
        ckpt = torch.load(Path(adapter_path), map_location="cpu", weights_only=False)
        lora_sd: dict[str, torch.Tensor] = ckpt["lora_state_dict"]
        head_sd: dict[str, torch.Tensor] = ckpt["head_state_dict"]
        scale = float(ckpt["lora_alpha"]) / max(1, int(ckpt["lora_r"]))

        # Merge LoRA deltas: W_new = W_base + alpha * scale * (B @ A)
        modules_by_name = dict(mod.named_modules())
        lora_prefixes = sorted({k.rsplit(".", 1)[0] for k in lora_sd})
        with torch.no_grad():
            for pref in lora_prefixes:
                A = lora_sd[f"{pref}.lora_A"].float()
                B = lora_sd[f"{pref}.lora_B"].float()
                lin = modules_by_name[pref]
                assert isinstance(lin, nn.Linear), f"Expected Linear at {pref}, got {type(lin)}"
                delta = (B @ A) * (a_f * scale)
                lin.weight.copy_((lin.weight.float() + delta).to(lin.weight.dtype))

            # Interpolate head / final_norm / classifier parameters
            params_by_name = dict(mod.named_parameters())
            for pname, ft_val in head_sd.items():
                p_base = params_by_name[pname]
                blended = (1.0 - a_f) * p_base.float() + a_f * ft_val.float()
                p_base.copy_(blended.to(p_base.dtype))

    mod.save_pretrained(out_p, safe_serialization=True)
    tok.save_pretrained(out_p)
    (out_p / "wise_ft_meta.json").write_text(
        json.dumps(
            {
                "base_model": base_model_name,
                "adapter_path": str(adapter_path) if adapter_path else None,
                "alpha": a_f,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_p


def reranker_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 1.5,
    margin_weight: float = 0.25,
    target_std: float = 2.5,
    min_std_floor: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined KL-divergence + pairwise Margin-MSE distillation loss over ``[B, K]`` groups.

    Standardizes teacher logits softly per group (clamped floor ``min_std_floor`` so flat groups
    never amplify noise) so heterogeneous teachers (Qwen3-4B & mxbai-large) share one calibrated
    margin scale.
    """
    s = student_logits.float()  # [B, K]
    t = teacher_logits.float()  # [B, K]

    t_mean = t.mean(dim=-1, keepdim=True)
    t_std = t.std(dim=-1, keepdim=True, unbiased=False).clamp(min=float(min_std_floor))
    t_cal = (t - t_mean) * (float(target_std) / t_std)

    # 1. Temperature-scaled KL divergence (listwise soft ordering)
    inv_T = 1.0 / max(float(temperature), 1e-4)
    p_teacher = F.softmax(t_cal * inv_T, dim=-1)
    log_p_student = F.log_softmax(s * inv_T, dim=-1)
    kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (float(temperature) ** 2)

    # 2. Pairwise Margin-MSE (calibrates relative score gaps between positives & hard negatives)
    diff_s = s.unsqueeze(2) - s.unsqueeze(1)  # [B, K, K]
    diff_t = t_cal.unsqueeze(2) - t_cal.unsqueeze(1)
    valid_pairs = (diff_t > 0.1).float()
    n_valid = valid_pairs.sum().clamp(min=1.0)
    margin_mse = (F.smooth_l1_loss(diff_s, diff_t, reduction="none", beta=1.0) * valid_pairs).sum() / n_valid

    loss = kl + float(margin_weight) * margin_mse
    return loss, {"kl": float(kl.detach().item()), "margin_mse": float(margin_mse.detach().item())}


@dataclass
class DistillGroup:
    question: str
    question_alt: str
    lang: str
    doc_id: str
    passages: list[tuple[str, str, str]]  # (doc_id, prefix, text)
    teacher_logits: list[float]


def load_distill_groups(
    jsonl_path: Path | str,
    *,
    extracted_dir: Path | str | None = None,
    max_rows: int | None = None,
) -> tuple[list[DistillGroup], dict[str, str]]:
    """Load distillation groups from ``mix_definitivo_distill.jsonl`` + train-only cover excerpts."""
    groups: list[DistillGroup] = []
    train_doc_ids: set[str] = set()
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ps = []
            for p in r["passages"]:
                pd = str(p.get("doc_id", ""))
                ps.append((pd, str(p.get("prefix", "") or ""), str(p.get("text", ""))))
                if pd:
                    train_doc_ids.add(pd)
            groups.append(
                DistillGroup(
                    question=str(r["question"]),
                    question_alt=str(r.get("question_alt", "") or ""),
                    lang=str(r.get("lingua", "en")),
                    doc_id=str(r.get("doc_id", "")),
                    passages=ps,
                    teacher_logits=[float(x) for x in r["teacher_logits"]],
                )
            )
            if max_rows is not None and len(groups) >= max_rows:
                break

    # Load clean cover excerpts ONLY for internal train docs present in extracted_dir
    cover_map: dict[str, str] = {}
    if extracted_dir is not None:
        ext_p = Path(extracted_dir)
        for did in train_doc_ids:
            tp = ext_p / did / "text.txt"
            if tp.is_file():
                # Read only first 1600 bytes for speed
                with tp.open("r", encoding="utf-8", errors="ignore") as tf:
                    head = tf.read(1600)
                cv = clean_cover_excerpt(head, max_chars=240)
                if cv:
                    cover_map[did] = cv
    return groups, cover_map


def format_group_for_training(
    g: DistillGroup,
    cover_map: dict[str, str],
    rng: random.Random,
    *,
    alt_q_prob: float = 0.20,
    doc_header_prob: float = 0.40,
    anchor_q_prob: float = 0.18,
) -> tuple[list[str], list[str], list[float]]:
    """Format one group of K query-passage pairs with anti-preamble header augmentation."""
    q = g.question_alt if (g.question_alt and rng.random() < alt_q_prob) else g.question
    add_doc_hdr = rng.random() < doc_header_prob
    anchor_q = add_doc_hdr and (g.doc_id in cover_map) and (rng.random() < anchor_q_prob)

    if anchor_q:
        cv_q = cover_map[g.doc_id][:160]
        if g.lang == "it":
            q = f"Considera il documento '{cv_q}'; {q}"
        else:
            q = f"Consider the document '{cv_q}'; {q}"

    qs: list[str] = []
    ps: list[str] = []
    for p_doc, pref, txt in g.passages:
        parts: list[str] = []
        if add_doc_hdr and p_doc in cover_map:
            parts.append(f"Document: {cover_map[p_doc]}")
        if pref:
            parts.append(pref.strip())
        body = f"[{' | '.join(parts)}]\n{txt}" if parts else txt
        qs.append(q)
        ps.append(body)
    return qs, ps, g.teacher_logits


def export_reranker_onnx_int8(
    ckpt_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    per_channel: bool = True,
    opset: int = 18,
) -> tuple[Path, Path, dict[str, float]]:
    """Export a HuggingFace cross-encoder checkpoint to fp32 ONNX and dynamic INT8 ONNX + verify."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ckpt = Path(ckpt_dir)
    dst = Path(out_dir) if out_dir is not None else ckpt
    dst.mkdir(parents=True, exist_ok=True)
    fp32_p = dst / "model.onnx"
    int8_p = dst / "model_int8.onnx"

    tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt), attn_implementation="eager", local_files_only=True
    ).eval()

    sample_q = [
        "What is the termination fee payable upon superior proposal?",
        "Qual è il margine operativo lordo consolidato nel 2024?",
    ]
    sample_p = [
        "[Document: Merger Agreement]\nSection 8.3 Termination Fee. The Company shall pay a termination fee of $30 million upon entering a Superior Proposal.",
        "[Document: Bilancio Consolidato 2024]\nNel 2024 l'EBITDA consolidato ha raggiunto 412 milioni di euro, in crescita del 7,4% rispetto al 2023.",
    ]
    sample = tok(sample_q, sample_p, padding=True, truncation=True, max_length=320, return_tensors="pt")
    inp_names = ["input_ids", "attention_mask"] + (["token_type_ids"] if "token_type_ids" in sample else [])
    dyn_shapes = tuple({0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC} for _ in inp_names)

    with torch.no_grad():
        torch.onnx.export(
            mod,
            tuple(sample[k] for k in inp_names),
            str(fp32_p),
            input_names=inp_names,
            output_names=["logits"],
            dynamic_shapes=dyn_shapes,
            opset_version=opset,
            dynamo=True,
            external_data=False,
            optimize=True,
        )

    onnx_m = onnx.load(str(fp32_p))
    for node in onnx_m.graph.node:
        del node.metadata_props[:]
    del onnx_m.graph.metadata_props[:]
    onnx.save(onnx_m, str(fp32_p))

    quantize_dynamic(
        str(fp32_p),
        str(int8_p),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=False,
    )

    # Verify ONNX fp32 & INT8 fidelity against PyTorch across 8 multilingual test pairs
    test_q = [
        "What is the capital of France?",
        "What is the capital of France?",
        "Quali sono i ricavi 2024?",
        "Quali sono i ricavi 2024?",
        "Mitä kieltä puhutaan Grönlannissa?",
        "Mitä kieltä puhutaan Grönlannissa?",
        "What causes HIV-1 in children?",
        "What causes HIV-1 in children?",
    ]
    test_p = [
        "Paris is the capital and largest city of France.",
        "The weather in Berlin is rainy today.",
        "I ricavi consolidati 2024 sono stati pari a 1,8 miliardi di euro.",
        "Il consiglio di amministrazione si riunisce ogni trimestre.",
        "Grönlannin virallinen kieli on grönlanti.",
        "Helsinki on Suomen pääkaupunki.",
        "Mother-to-child transmission is the main cause of HIV-1 infection in children.",
        "Influenza vaccines are updated annually.",
    ]
    tb = tok(test_q, test_p, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.inference_mode():
        ref = mod(**tb).logits.squeeze(-1).numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    feed = {k: tb[k].numpy() for k in inp_names}

    s_fp32 = ort.InferenceSession(str(fp32_p), sess_options=opts, providers=["CPUExecutionProvider"])
    out_fp32 = s_fp32.run(["logits"], feed)[0].squeeze(-1)

    s_int8 = ort.InferenceSession(str(int8_p), sess_options=opts, providers=["CPUExecutionProvider"])
    out_int8 = s_int8.run(["logits"], feed)[0].squeeze(-1)

    pair_agree = sum(
        1 for i in range(0, len(test_q), 2) if (out_int8[i] > out_int8[i + 1]) == (ref[i] > ref[i + 1])
    )
    metrics = {
        "fp32_mb": round(fp32_p.stat().st_size / (1024**2), 2),
        "int8_mb": round(int8_p.stat().st_size / (1024**2), 2),
        "fp32_max_abs_diff": round(float(np.max(np.abs(out_fp32 - ref))), 5),
        "int8_max_abs_diff": round(float(np.max(np.abs(out_int8 - ref))), 4),
        "int8_pearson_r": round(float(np.corrcoef(out_int8, ref)[0, 1]), 5),
        "int8_pairwise_agreement": round(pair_agree / (len(test_q) // 2) * 100.0, 1),
    }
    (dst / "onnx_check.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return fp32_p, int8_p, metrics
