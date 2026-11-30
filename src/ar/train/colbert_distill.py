"""Leak-free training data assembly, prefix-masked ColBERT distillation losses, and LoRA/export for mLateOn.

Addresses the root weaknesses of the legacy training loop:
1. Strict zero-leakage verification against ``dev`` (51 docs) and sealed ``test`` (53 docs),
   checking both ``doc_id`` and ``gruppo`` (document-family) disjointness.
2. Holds out a deterministic ``train_unseen_q`` split (unseen questions on seen train documents)
   so training tracks true generalization (``dev1``) vs memorization (``train_unseen_q``).
3. Matches serving representation 1:1: passages carry the exact ``[D] `` marker and hierarchical
   ``[Doc | Section | Table]`` breadcrumb prefix from ``DocLayout``, with prefix tokens masked out
   of MaxSim scoring (identical to ``TokenDocStore.encode_corpus``).
4. Active cross-encoder distillation (KL-divergence + MarginMSE on ``Qwen3-Reranker-0.6B`` soft
   logits over positive + mined same-doc & cross-doc hard negatives) + multi-document in-batch
   InfoNCE (fixing ``lambda_kl = 0`` and single-document crop training).
5. Pure-PyTorch LoRA adapters (no external ``peft`` dependency) over ModernBERT ``Wqkv/Wo/Wi`` +
   trainable PyLate ``Dense`` projection layers, merging cleanly into a standard
   ``ColBERTLongEncoder``-loadable checkpoint directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ar.search import colbert_long as CL


# ---------------------------------------------------------------------------
# 1. Leak-free dataset assembly & gold passage extraction
# ---------------------------------------------------------------------------


def load_split_registry(splits_csv: Path | str) -> dict[str, dict[str, str]]:
    """Load ``data/splits/documents.csv`` keyed by ``doc_id``."""
    out: dict[str, dict[str, str]] = {}
    with Path(splits_csv).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[row["doc_id"]] = dict(row)
    return out


def verify_zero_leakage(
    records: Sequence[dict[str, Any]],
    registry: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Assert 100% of records belong to ``split == 'train'`` and share zero groups with dev/test."""
    forbidden_docs = {
        d for d, r in registry.items() if r.get("split") in ("dev", "test", "escluso")
    }
    forbidden_groups = {
        r.get("gruppo", "")
        for r in registry.values()
        if r.get("split") in ("dev", "test") and r.get("gruppo")
    }
    seen_docs: set[str] = set()
    seen_groups: set[str] = set()
    for rec in records:
        did = rec["doc_id"]
        if did not in registry:
            raise ValueError(f"Leakage guard: unknown doc_id={did!r} not in registry")
        meta = registry[did]
        if meta.get("split") != "train" or did in forbidden_docs:
            raise ValueError(
                f"Leakage guard: doc_id={did!r} has split={meta.get('split')!r} (must be 'train')"
            )
        grp = meta.get("gruppo", "")
        if grp and grp in forbidden_groups:
            raise ValueError(
                f"Leakage guard: doc_id={did!r} shares gruppo={grp!r} with dev/test!"
            )
        seen_docs.add(did)
        if grp:
            seen_groups.add(grp)
    return {
        "n_records": len(records),
        "n_train_docs": len(seen_docs),
        "n_train_groups": len(seen_groups),
        "dev_test_doc_overlap": len(seen_docs & forbidden_docs),
        "dev_test_group_overlap": len(seen_groups & forbidden_groups),
    }


def extract_gold_passage(
    text: str,
    spans: Sequence[Sequence[int]],
    layout: CL.DocLayout | None = None,
    *,
    target_chars: int = 1000,
    header_spans: Sequence[Sequence[int]] | None = None,
) -> tuple[str, str, int, int]:
    """Extract a coherent serving-like window ``(prefix_str, body_str, char_s, char_e)`` around gold.

    Expands symmetrically around the primary gold span (and table header if nearby) to roughly
    ``target_chars`` (~200-250 tokens), snapping to whitespace/line boundaries so passages look
    identical to Stage 1 serving windows.
    """
    n = len(text)
    if n == 0 or not spans:
        return "", text[:target_chars], 0, min(n, target_chars)

    a0 = max(0, min(int(spans[0][0]), n))
    b0 = max(a0, min(int(spans[0][1]), n))
    # Include table header if within 450 chars of the gold row
    if header_spans:
        ha = max(0, min(int(header_spans[0][0]), n))
        hb = max(ha, min(int(header_spans[0][1]), n))
        if abs(ha - a0) <= 450 or abs(hb - b0) <= 450:
            a0 = min(a0, ha)
            b0 = max(b0, hb)

    span_len = b0 - a0
    if span_len < target_chars:
        pad = (target_chars - span_len) // 2
        cs = max(0, a0 - pad)
        ce = min(n, b0 + (target_chars - span_len - (a0 - cs)))
        if ce - cs < target_chars and cs > 0:
            cs = max(0, ce - target_chars)
    else:
        cs, ce = a0, min(n, a0 + max(target_chars, min(span_len, 2200)))

    # Snap outward/inward cleanly to whitespace without ever cutting the gold span
    if cs > 0:
        ws = text.rfind(" ", max(0, cs - 40), cs + 1)
        if ws >= 0 and ws <= a0:
            cs = ws + 1
    if ce < n:
        we = text.find(" ", ce, min(n, ce + 40))
        if we > b0:
            ce = we

    body = text[cs:ce]
    prefix = layout.hierarchical_prefix(cs) if layout is not None else ""
    return prefix, body, cs, ce


def assemble_train_queries(
    radice: Path | str,
    *,
    include_p4t: bool = True,
    include_p3: bool = True,
    holdout_unseen_q: int = 500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Assemble strictly leak-free train queries and a ``train_unseen_q`` memorization probe.

    Returns ``(train_queries, train_unseen_q, audit_report)``.
    Every record has:
      ``qid, doc_id, source, type, lingua, question, question_alt, answer_char_spans, header_char_spans``
    """
    root = Path(radice)
    registry = load_split_registry(root / "data" / "splits" / "documents.csv")
    ext_dir = root / "data" / "extracted"

    p4t_records: list[dict[str, Any]] = []
    if include_p4t:
        val_path = root / "data" / "synth-v2" / "train-v2-valide.jsonl"
        val_ok: dict[str, dict[str, Any]] = {}
        with val_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("valida") is True:
                    val_ok[r["qid"]] = r

        for sub in (
            root / "data" / "synth-v2" / "train-p4t-luna-full-puntuale" / "train-p4t-luna-full-puntuale.jsonl",
            root / "data" / "synth-v2" / "train-p4t-luna-full-tabella" / "train-p4t-luna-full-tabella.jsonl",
        ):
            if not sub.is_file():
                continue
            with sub.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    qid = r["qid"]
                    if qid not in val_ok:
                        continue
                    did = r["doc_id"]
                    if not (ext_dir / did / "text.txt").is_file():
                        continue
                    spans = r.get("hop_spans") or r.get("answer_char_spans") or []
                    if not spans:
                        continue
                    p4t_records.append(
                        {
                            "qid": qid,
                            "doc_id": did,
                            "source": "p4t_valide",
                            "type": r.get("type", "puntuale"),
                            "lingua": r.get("lingua", registry.get(did, {}).get("lingua", "en")),
                            "question": r["question"].strip(),
                            "question_alt": (r.get("question_alt") or "").strip(),
                            "answer_char_spans": [[int(a), int(b)] for a, b in spans],
                            "header_char_spans": [
                                [int(a), int(b)] for a, b in (r.get("header_char_spans") or [])
                            ],
                        }
                    )

    # Deterministic stratified holdout from validated p4t questions (for memorization probe!)
    rng = random.Random(seed)
    p4t_idx = list(range(len(p4t_records)))
    rng.shuffle(p4t_idx)
    n_hold = min(int(holdout_unseen_q), max(0, len(p4t_records) // 10))
    hold_set = set(p4t_idx[:n_hold])
    train_unseen_q = [p4t_records[i] for i in sorted(hold_set)]
    train_records = [p4t_records[i] for i in range(len(p4t_records)) if i not in hold_set]

    if include_p3:
        seen_qids = {r["qid"] for r in train_records} | {r["qid"] for r in train_unseen_q}
        for sub in (
            root / "data" / "synth" / "train-p3-luna-blocco1" / "train-p3-luna-blocco1.jsonl",
            root / "data" / "synth" / "train-p3-luna-blocco2" / "train-p3-luna-blocco2.jsonl",
        ):
            if not sub.is_file():
                continue
            with sub.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    qid = r["qid"]
                    did = r["doc_id"]
                    if qid in seen_qids or not (ext_dir / did / "text.txt").is_file():
                        continue
                    spans = r.get("answer_char_spans") or []
                    if not spans:
                        continue
                    seen_qids.add(qid)
                    train_records.append(
                        {
                            "qid": qid,
                            "doc_id": did,
                            "source": "p3_luna",
                            "type": r.get("type", "puntuale"),
                            "lingua": r.get("lingua", registry.get(did, {}).get("lingua", "en")),
                            "question": r["question"].strip(),
                            "question_alt": "",
                            "answer_char_spans": [[int(a), int(b)] for a, b in spans],
                            "header_char_spans": [],
                        }
                    )

    # Hard zero-leakage assertion on BOTH splits
    audit_tr = verify_zero_leakage(train_records, registry)
    audit_unseen = verify_zero_leakage(train_unseen_q, registry)
    assert set(r["qid"] for r in train_records).isdisjoint(
        set(r["qid"] for r in train_unseen_q)
    ), "Train and train_unseen_q share qids!"

    report = {
        "train": audit_tr,
        "train_unseen_q": audit_unseen,
        "p4t_total_valide": len(p4t_records),
        "p4t_train": len(p4t_records) - len(train_unseen_q),
        "p3_train": sum(1 for r in train_records if r["source"] == "p3_luna"),
        "by_type_train": {
            "puntuale": sum(1 for r in train_records if r["type"] == "puntuale"),
            "tabella": sum(1 for r in train_records if r["type"] == "tabella"),
        },
        "by_lang_train": {
            "it": sum(1 for r in train_records if r["lingua"] == "it"),
            "en": sum(1 for r in train_records if r["lingua"] == "en"),
        },
    }
    return train_records, train_unseen_q, report


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch LoRA adapters & mLateOn checkpoint export
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Lightweight low-rank adapter wrapping an existing ``nn.Linear`` (zero external deps)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad_(False)

        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x).to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (delta * self.scaling).to(out.dtype)

    @torch.no_grad()
    def merge_to_linear(self, alpha_scale: float = 1.0) -> nn.Linear:
        """Return a plain ``nn.Linear`` with ``W + alpha_scale * (alpha / r) * B @ A`` merged in."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        w = self.base.weight.float()
        if alpha_scale != 0.0:
            w = w + (self.lora_B.float() @ self.lora_A.float()) * (self.scaling * float(alpha_scale))
        merged.weight.copy_(w.to(self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def apply_lora_to_backbone(
    model: nn.Module,
    *,
    target_names: Sequence[str] = ("Wqkv", "Wo", "Wi"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> int:
    """Replace matching leaf ``nn.Linear`` modules in ``model`` with ``LoRALinear``. Returns count."""
    for p in model.parameters():
        p.requires_grad_(False)
    targets = set(target_names)
    replaced = 0
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


def merge_lora_in_place(model: nn.Module, alpha_scale: float = 1.0) -> int:
    """Merge all ``LoRALinear`` layers back into plain ``nn.Linear`` modules in-place."""
    merged = 0
    for _, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge_to_linear(alpha_scale=alpha_scale))
                merged += 1
    return merged


class TrainableColBERTModel(nn.Module):
    """Trainable wrapper around ``lightonai/mLateOn`` (backbone + PyLate Dense layers)."""

    def __init__(
        self,
        model_name: str = "lightonai/mLateOn",
        *,
        mode: str = "lora",
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        gradient_checkpointing: bool = True,
        attn_implementation: str = "sdpa",
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        from huggingface_hub import snapshot_download
        from pylate import models as pylate_models
        from transformers import AutoModel, AutoTokenizer

        local_p = Path(model_name)
        if local_p.is_dir():
            snap = local_p
        else:
            snap = Path(snapshot_download(model_name, local_files_only=local_files_only))
        self.base_snapshot = snap
        self.mode = mode

        self.tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        self.backbone = AutoModel.from_pretrained(
            snap, local_files_only=True, attn_implementation=attn_implementation
        )
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        # Load PyLate Dense head layers (1_Dense, 2_Dense, 3_Dense) in order
        modules_path = snap / "modules.json"
        self.dense_paths: list[str] = []
        self.dense_layers = nn.ModuleList()
        if modules_path.is_file():
            for m in json.loads(modules_path.read_text("utf-8")):
                if m.get("path") and "Dense" in m.get("type", ""):
                    self.dense_paths.append(m["path"])
                    self.dense_layers.append(pylate_models.Dense.load(str(snap / m["path"])))

        st_cfg_path = snap / "config_sentence_transformers.json"
        st_cfg = json.loads(st_cfg_path.read_text("utf-8")) if st_cfg_path.is_file() else {}
        self.query_length = int(st_cfg.get("query_length", 64))
        self.do_query_expansion = bool(st_cfg.get("do_query_expansion", False))
        self.start_id, self.end_id = CL._resolve_special_ids(self.tok)
        self.qmark_ids = CL._find_marker_id(self.tok, st_cfg.get("query_prefix", "[Q] "))
        self.dmark_ids = CL._find_marker_id(self.tok, st_cfg.get("document_prefix", "[D] "))
        self.pad_id = int(
            self.tok.pad_token_id if self.tok.pad_token_id is not None else self.end_id
        )
        skip_words = st_cfg.get("skiplist_words", list(string.punctuation))
        self.skiplist_ids = {
            int(tid)
            for w in skip_words
            if (tid := self.tok.convert_tokens_to_ids(w)) not in (None, self.tok.unk_token_id)
        }

        if mode == "lora":
            self.n_lora_layers = apply_lora_to_backbone(
                self.backbone, r=lora_r, alpha=lora_alpha, dropout=lora_dropout
            )
            # Keep projection head (Dense layers) trainable in fp32 alongside LoRA adapters
            for p in self.dense_layers.parameters():
                p.requires_grad_(True)
        elif mode == "full":
            self.n_lora_layers = 0
            for p in self.parameters():
                p.requires_grad_(True)
        else:
            raise ValueError(f"Unsupported mode={mode!r}; expected 'lora' or 'full'")

    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, L]`` tokens into L2-normalized ``[B, L, D]`` float32 ColBERT vectors."""
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        feat = {"token_embeddings": h}
        for layer in self.dense_layers:
            feat = layer(feat)
        emb = feat["token_embeddings"].float()
        return F.normalize(emb, p=2, dim=-1)

    def trainable_param_summary(self) -> dict[str, int]:
        tot = sum(p.numel() for p in self.parameters())
        trn = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": tot, "trainable_params": trn}

    @torch.no_grad()
    def save_adapter_state(self, path: Path | str) -> Path:
        """Save lightweight LoRA + Dense weights (~35 MB) for instant WiSE-FT ``alpha`` sweeps."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        lora_state: dict[str, dict[str, Any]] = {}
        for mod_name, mod in self.backbone.named_modules():
            if isinstance(mod, LoRALinear):
                lora_state[mod_name] = {
                    "lora_A": mod.lora_A.detach().cpu().float(),
                    "lora_B": mod.lora_B.detach().cpu().float(),
                    "r": mod.r,
                    "alpha": mod.alpha,
                }
        dense_state = [
            {k: v.detach().cpu().float() for k, v in dm.state_dict().items()}
            for dm in self.dense_layers
        ]
        payload = {
            "base_snapshot": str(self.base_snapshot),
            "mode": self.mode,
            "dense_paths": list(self.dense_paths),
            "lora_state": lora_state,
            "dense_state": dense_state,
        }
        if self.mode == "full":
            payload["backbone_state"] = {
                k: v.detach().cpu() for k, v in self.backbone.state_dict().items()
            }
        torch.save(payload, dst)
        return dst

    @torch.no_grad()
    def export_colbert_checkpoint(self, out_dir: Path | str, *, wise_alpha: float = 1.0) -> Path:
        """Merge LoRA (non-destructively on a CPU copy) and save a ``ColBERTLongEncoder`` dir.

        ``wise_alpha`` in ``[0, 1]`` interpolates linearly between base ``mLateOn`` (``0.0``)
        and the trained weights (``1.0``) across BOTH LoRA backbone adapters and Dense layers.
        """
        import copy
        from pylate import models as pylate_models

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        alpha = float(wise_alpha)

        # Copy static metadata & tokenizer files from base snapshot
        for fname in (
            "modules.json",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "export_onnx.py",
            "onnx_config.json",
        ):
            src_f = self.base_snapshot / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst / fname)

        # Save merged backbone cleanly without mutating live training LoRA modules
        was_training = self.training
        self.eval()
        backbone_cpu = copy.deepcopy(self.backbone).to("cpu")
        if self.mode == "lora":
            merge_lora_in_place(backbone_cpu, alpha_scale=alpha)
        backbone_cpu.save_pretrained(str(dst), safe_serialization=True)
        del backbone_cpu

        # Save each PyLate Dense projection layer cleanly (with WiSE-FT interpolation if alpha < 1)
        for rel_path, dense_mod in zip(self.dense_paths, self.dense_layers):
            sub_dst = dst / rel_path
            sub_dst.mkdir(parents=True, exist_ok=True)
            src_sub = self.base_snapshot / rel_path
            if src_sub.is_dir():
                for f in src_sub.glob("*.json"):
                    shutil.copy2(f, sub_dst / f.name)
            dense_cpu = copy.deepcopy(dense_mod).to("cpu")
            if alpha < 1.0 and src_sub.is_dir():
                base_dense = pylate_models.Dense.load(str(src_sub)).to("cpu")
                sd_ft = dense_cpu.state_dict()
                sd_b = base_dense.state_dict()
                merged_sd = {
                    k: ((1.0 - alpha) * sd_b[k].float() + alpha * sd_ft[k].float()).to(sd_ft[k].dtype)
                    for k in sd_ft
                }
                dense_cpu.load_state_dict(merged_sd)
                del base_dense
            dense_cpu.save(str(sub_dst))
            del dense_cpu

        if was_training:
            self.train()
        return dst


@torch.no_grad()
def export_wise_ft_checkpoint(
    adapter_state_path: Path | str,
    out_dir: Path | str,
    *,
    wise_alpha: float = 1.0,
    base_model: str | None = None,
) -> Path:
    """Materialize a ``ColBERTLongEncoder`` directory from a saved ``adapter_state.pt`` at ``wise_alpha``.

    Exact WiSE-FT linear weight interpolation between base ``mLateOn`` (``alpha=0.0``) and the
    fine-tuned checkpoint (``alpha=1.0``) across BOTH LoRA backbone weights and PyLate Dense layers.
    """
    from huggingface_hub import snapshot_download
    from pylate import models as pylate_models
    from transformers import AutoModel

    payload = torch.load(Path(adapter_state_path), map_location="cpu", weights_only=False)
    alpha = float(wise_alpha)
    if base_model is not None:
        lp = Path(base_model)
        snap = lp if lp.is_dir() else Path(snapshot_download(base_model, local_files_only=True))
    else:
        snap = Path(payload["base_snapshot"])

    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "modules.json",
        "config_sentence_transformers.json",
        "sentence_bert_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "export_onnx.py",
        "onnx_config.json",
    ):
        src_f = snap / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst / fname)

    backbone = AutoModel.from_pretrained(snap, local_files_only=True)
    if payload.get("mode") == "lora":
        lora_state: dict[str, dict[str, Any]] = payload["lora_state"]
        mod_map = dict(backbone.named_modules())
        for mod_name, entry in lora_state.items():
            lin = mod_map[mod_name]
            assert isinstance(lin, nn.Linear), f"Expected nn.Linear at {mod_name}"
            if alpha != 0.0:
                scaling = float(entry["alpha"]) / max(1, int(entry["r"]))
                delta = (entry["lora_B"].float() @ entry["lora_A"].float()) * (scaling * alpha)
                w = lin.weight.detach().float() + delta
                lin.weight.copy_(w.to(lin.weight.dtype))
    elif "backbone_state" in payload:
        sd_b = backbone.state_dict()
        sd_ft = payload["backbone_state"]
        merged = {
            k: ((1.0 - alpha) * sd_b[k].float() + alpha * sd_ft[k].float()).to(sd_b[k].dtype)
            for k in sd_b
        }
        backbone.load_state_dict(merged)
    backbone.save_pretrained(str(dst), safe_serialization=True)
    del backbone

    for rel_path, ft_sd in zip(payload["dense_paths"], payload["dense_state"]):
        src_sub = snap / rel_path
        sub_dst = dst / rel_path
        sub_dst.mkdir(parents=True, exist_ok=True)
        if src_sub.is_dir():
            for f in src_sub.glob("*.json"):
                shutil.copy2(f, sub_dst / f.name)
        dense_mod = pylate_models.Dense.load(str(src_sub)).to("cpu")
        sd_b = dense_mod.state_dict()
        merged_sd = {
            k: ((1.0 - alpha) * sd_b[k].float() + alpha * ft_sd[k].float()).to(sd_b[k].dtype)
            for k in sd_b
        }
        dense_mod.load_state_dict(merged_sd)
        dense_mod.save(str(sub_dst))
        del dense_mod

    return dst


# ---------------------------------------------------------------------------
# 3. Prefix-masked ColBERT Distillation Dataset, Collation & Losses
# ---------------------------------------------------------------------------


@dataclass
class DistillBatch:
    q_ids: torch.Tensor          # [B, L_q]
    q_attn: torch.Tensor         # [B, L_q]
    q_score_mask: torch.Tensor   # [B, L_q] bool
    d_ids: torch.Tensor          # [B * K, L_d]
    d_attn: torch.Tensor         # [B * K, L_d]
    d_score_mask: torch.Tensor   # [B * K, L_d] bool (excludes [CLS], [D], hierarchical prefix, [SEP], [PAD])
    teacher_logits: torch.Tensor # [B, K] float32 (NaN if teacher unavailable for a row)
    batch_size: int
    n_passages: int


class ColBERTDistillDataset(torch.utils.data.Dataset):
    """Dataset of ``(query, passages[K], teacher_logits[K])`` records for mLateOn distillation.

    Each JSONL row has:
      - ``question`` (str) and optional ``question_alt`` (str, cross-lingual augmentation)
      - ``passages``: list of ``K`` dicts ``{"prefix": str, "text": str, "is_pos": bool}``
        where ``passages[0]`` is the gold positive and ``passages[1:]`` are mined hard negatives
      - ``teacher_logits``: list of ``K`` floats from ``Qwen3-Reranker-0.6B`` (``logit_yes - logit_no``)
    """

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        alt_prob: float = 0.2,
        n_passages: int = 8,
        seed: int = 0,
    ) -> None:
        self.records = list(records)
        self.alt_prob = float(alt_prob)
        self.n_passages = int(n_passages)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        q = rec["question"]
        q_alt = rec.get("question_alt") or ""
        if q_alt and self.alt_prob > 0.0 and self._rng.random() < self.alt_prob:
            q = q_alt
        passages = rec["passages"][: self.n_passages]
        t_logits = rec.get("teacher_logits")
        if t_logits is not None:
            t_logits = list(t_logits[: len(passages)])
        return {
            "question": q,
            "passages": passages,
            "teacher_logits": t_logits,
            "long_window": bool(rec.get("long_window", False)),
        }


class LengthBucketBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Groups short-window and long-window records into separate homogeneous batches.

    Short-window records use ``short_batch_size`` (e.g. 8) and long-window records use
    ``long_batch_size`` (e.g. 2) so multi-length training (384–512 tok + 1024–1536 tok)
    avoids padding waste and stays well inside 24 GB VRAM.
    """

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        short_batch_size: int = 8,
        long_batch_size: int = 2,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.short_idx = [i for i, r in enumerate(records) if not r.get("long_window", False)]
        self.long_idx = [i for i, r in enumerate(records) if bool(r.get("long_window", False))]
        self.short_bs = max(1, int(short_batch_size))
        self.long_bs = max(1, int(long_batch_size))
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

    def _chunk(self, idxs: list[int], bs: int) -> list[list[int]]:
        batches = [idxs[i : i + bs] for i in range(0, len(idxs), bs)]
        if self.drop_last and batches and len(batches[-1]) < bs and len(batches) > 1:
            batches.pop()
        return batches

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        s_idx = list(self.short_idx)
        l_idx = list(self.long_idx)
        rng.shuffle(s_idx)
        rng.shuffle(l_idx)
        batches = self._chunk(s_idx, self.short_bs) + self._chunk(l_idx, self.long_bs)
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        ns = len(self.short_idx) // self.short_bs if (self.drop_last and len(self.short_idx) >= self.short_bs) else math.ceil(len(self.short_idx) / self.short_bs)
        nl = len(self.long_idx) // self.long_bs if (self.drop_last and len(self.long_idx) >= self.long_bs) else math.ceil(len(self.long_idx) / self.long_bs)
        return int(ns + nl)


def make_distill_collator(
    model: TrainableColBERTModel,
    *,
    max_doc_tokens: int = 384,
    max_long_doc_tokens: int = 1536,
    max_prefix_tokens: int = 96,
):
    """Build a collator matching ``ColBERTLongEncoder`` markers and prefix-token masking."""
    tok = model.tok
    start_id, end_id, pad_id = model.start_id, model.end_id, model.pad_id
    qmark_ids, dmark_ids = model.qmark_ids, model.dmark_ids
    max_q = min(model.query_length, 128) if model.do_query_expansion else min(model.query_length, 256)
    do_q_exp = model.do_query_expansion
    mask_id = tok.mask_token_id

    def _collate(items: list[dict[str, Any]]) -> DistillBatch:
        B = len(items)
        K = min(len(it["passages"]) for it in items)
        is_long_batch = any(bool(it.get("long_window", False)) for it in items)
        doc_cap = int(max_long_doc_tokens) if is_long_batch else int(max_doc_tokens)
        q_seqs: list[list[int]] = []
        d_seqs: list[list[int]] = []
        d_keep_ranges: list[tuple[int, int]] = []
        t_mat = np.full((B, K), np.nan, dtype=np.float32)

        q_budget = max(1, max_q - 2 - len(qmark_ids))
        for b, it in enumerate(items):
            raw_q = tok(it["question"], add_special_tokens=False)["input_ids"][:q_budget]
            q_seq = [start_id, *qmark_ids, *raw_q, end_id]
            if do_q_exp and mask_id is not None and len(q_seq) < max_q:
                q_seq = q_seq + [int(mask_id)] * (max_q - len(q_seq))
            q_seqs.append(q_seq)

            if it["teacher_logits"] is not None and len(it["teacher_logits"]) >= K:
                t_mat[b, :] = np.asarray(it["teacher_logits"][:K], dtype=np.float32)

            for p in it["passages"][:K]:
                p_pref = p.get("prefix") or ""
                pref_ids = (
                    tok(p_pref, add_special_tokens=False)["input_ids"][:max_prefix_tokens]
                    if p_pref
                    else []
                )
                body_budget = max(16, doc_cap - 2 - len(dmark_ids) - len(pref_ids))
                body_ids = tok(p["text"], add_special_tokens=False)["input_ids"][:body_budget]
                d_seq = [start_id, *dmark_ids, *pref_ids, *body_ids, end_id]
                body_start = 1 + len(dmark_ids) + len(pref_ids)
                body_end = body_start + len(body_ids)
                d_seqs.append(d_seq)
                d_keep_ranges.append((body_start, body_end))

        lq = max(len(s) for s in q_seqs)
        q_ids = torch.full((B, lq), pad_id, dtype=torch.long)
        q_attn = torch.zeros((B, lq), dtype=torch.long)
        q_smask = torch.zeros((B, lq), dtype=torch.bool)
        for i, s in enumerate(q_seqs):
            n = len(s)
            q_ids[i, :n] = torch.tensor(s, dtype=torch.long)
            q_attn[i, :n] = 1
            q_smask[i, :n] = True

        ld = max(len(s) for s in d_seqs)
        d_ids = torch.full((B * K, ld), pad_id, dtype=torch.long)
        d_attn = torch.zeros((B * K, ld), dtype=torch.long)
        d_smask = torch.zeros((B * K, ld), dtype=torch.bool)
        for i, (s, (ka, kb)) in enumerate(zip(d_seqs, d_keep_ranges)):
            n = len(s)
            d_ids[i, :n] = torch.tensor(s, dtype=torch.long)
            d_attn[i, :n] = 1
            # Strictly mask out [CLS], [D], hierarchical prefix, [SEP], and [PAD] (matches serving!)
            if kb > ka:
                d_smask[i, ka:kb] = True
            else:
                d_smask[i, :n] = True

        return DistillBatch(
            q_ids=q_ids,
            q_attn=q_attn,
            q_score_mask=q_smask,
            d_ids=d_ids,
            d_attn=d_attn,
            d_score_mask=d_smask,
            teacher_logits=torch.from_numpy(t_mat),
            batch_size=B,
            n_passages=K,
        )

    return _collate


def colbert_maxsim_grouped(
    q_emb: torch.Tensor,
    q_mask: torch.Tensor,
    d_emb: torch.Tensor,
    d_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact ColBERT MaxSim for ``B`` queries against their ``K`` candidate passages.

    Args:
      q_emb: ``[B, L_q, D]`` L2-normalized float32
      q_mask: ``[B, L_q]`` bool
      d_emb: ``[B, K, L_d, D]`` L2-normalized float32
      d_mask: ``[B, K, L_d]`` bool
    Returns:
      ``[B, K]`` float32 MaxSim scores (sum over valid query tokens of max cosine over valid doc tokens).
    """
    # [B, K, L_q, L_d]
    sim = torch.einsum("bqd,bkpd->bkqp", q_emb, d_emb)
    sim = sim.masked_fill(~d_mask.unsqueeze(2), -1e4)
    max_per_q = sim.amax(dim=-1)  # [B, K, L_q]
    max_per_q = max_per_q * q_mask.unsqueeze(1).float()
    return max_per_q.sum(dim=-1)


def colbert_maxsim_inbatch(
    q_emb: torch.Tensor,
    q_mask: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact all-pairs in-batch MaxSim ``[B, B]`` between ``B`` queries and all ``B`` positives."""
    # [B_q, B_d, L_q, L_d]
    sim = torch.einsum("iqd,jpd->ijqp", q_emb, pos_emb)
    sim = sim.masked_fill(~pos_mask[None, :, None, :], -1e4)
    max_per_q = sim.amax(dim=-1)  # [B, B, L_q]
    max_per_q = max_per_q * q_mask[:, None, :].float()
    return max_per_q.sum(dim=-1)


class ColBERTDistillLoss(nn.Module):
    """Combined listwise KL distillation + scaled MarginMSE + denoised multi-doc in-batch InfoNCE.

    Uses raw ColBERT MaxSim sum (matching serving & PyLate's official distillation objective) so
    the pretrained anisotropic embedding cone of ``mLateOn`` is preserved while margins sharpen.
    """

    def __init__(
        self,
        *,
        lambda_kl: float = 1.0,
        lambda_margin: float = 0.05,
        lambda_nce: float = 0.2,
        student_temp: float = 1.0,
        teacher_temp: float = 2.0,
        nce_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_kl = float(lambda_kl)
        self.lambda_margin = float(lambda_margin)
        self.lambda_nce = float(lambda_nce)
        self.student_temp = float(student_temp)
        self.teacher_temp = float(teacher_temp)
        self.nce_temp = float(nce_temp)

    def forward(
        self,
        q_emb: torch.Tensor,
        q_mask: torch.Tensor,
        d_emb: torch.Tensor,
        d_mask: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B = int(q_emb.shape[0])
        K = int(d_emb.shape[0] // B)
        d_emb_bk = d_emb.view(B, K, d_emb.shape[1], d_emb.shape[2])
        d_mask_bk = d_mask.view(B, K, d_mask.shape[1])

        q_lens = q_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, 1]
        # Raw ColBERT MaxSim sum (exact serving score, typically ~15-30 with margins ~0.5-4.0)
        s_scores = colbert_maxsim_grouped(q_emb, q_mask, d_emb_bk, d_mask_bk)  # [B, K]
        s_norm = s_scores / q_lens

        total = torch.zeros((), device=q_emb.device, dtype=torch.float32)
        metrics: dict[str, float] = {}

        has_teacher = torch.isfinite(teacher_logits).all(dim=-1)
        if bool(has_teacher.any()) and K >= 2:
            sl = s_scores[has_teacher]
            tl = teacher_logits[has_teacher] / self.teacher_temp

            if self.lambda_kl > 0.0:
                p_t = F.softmax(tl, dim=-1)
                log_p_s = F.log_softmax(sl / self.student_temp, dim=-1)
                kl = F.kl_div(log_p_s, p_t, reduction="batchmean")
                total = total + self.lambda_kl * kl
                metrics["loss_kl"] = float(kl.detach().item())

            if self.lambda_margin > 0.0:
                # Match margins on the temperature-calibrated teacher scale (prevents cone collapse)
                s_margins = (sl[:, :1] - sl[:, 1:]) / self.student_temp
                t_margins = tl[:, :1] - tl[:, 1:]
                mmse = F.mse_loss(s_margins, t_margins)
                total = total + self.lambda_margin * mmse
                metrics["loss_margin"] = float(mmse.detach().item())

        if self.lambda_nce > 0.0:
            # Multi-doc in-batch negatives (pos_j for j != i) + NV-Retriever-denoised own hard negs:
            # 1) Mask out mined negatives with teacher_logit > 0 or within 1.5 of gold (false negatives)
            # 2) Skip InfoNCE on rows where the teacher itself rates nominal gold < 0 (KL still guides)
            nce_own = s_scores.clone()
            if K >= 2:
                t_pos = teacher_logits[:, :1]
                t_neg = teacher_logits[:, 1:]
                fn_mask = torch.isfinite(t_neg) & (
                    (t_neg > 0.0) | (torch.isfinite(t_pos) & (t_neg > (t_pos - 1.5)))
                )
                nce_own[:, 1:] = nce_own[:, 1:].masked_fill(fn_mask, -1e4)
            if B > 1:
                ib = colbert_maxsim_inbatch(q_emb, q_mask, d_emb_bk[:, 0], d_mask_bk[:, 0])
                off_diag = ib[~torch.eye(B, dtype=torch.bool, device=q_emb.device)].view(B, B - 1)
                all_logits = torch.cat([nce_own, off_diag], dim=-1) / self.nce_temp
            else:
                all_logits = nce_own / self.nce_temp
            valid_pos = (~torch.isfinite(teacher_logits[:, 0])) | (teacher_logits[:, 0] > 0.0)
            if bool(valid_pos.any()):
                labels = torch.zeros(int(valid_pos.sum().item()), dtype=torch.long, device=q_emb.device)
                nce = F.cross_entropy(all_logits[valid_pos], labels)
                total = total + self.lambda_nce * nce
                metrics["loss_nce"] = float(nce.detach().item())

        metrics["loss_total"] = float(total.detach().item())
        metrics["pos_cos_mean"] = float(s_norm[:, 0].detach().mean().item())
        if K >= 2:
            metrics["neg_cos_mean"] = float(s_norm[:, 1:].detach().mean().item())
            metrics["margin_maxsim"] = float((s_scores[:, 0] - s_scores[:, 1:].mean(dim=-1)).detach().mean().item())
        return total, metrics
