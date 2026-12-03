"""Fine-tune & distill ``lightonai/mLateOn`` with prefix-masked ColBERT losses + Qwen3-Reranker teacher.

Supports:
  - ``--mode lora`` (default: pure-PyTorch LoRA r=16/alpha=32 on ModernBERT Wqkv/Wo/Wi + trainable
    PyLate Dense head; <10 GB VRAM on RTX 3090; preserves zero-shot external generalization).
  - ``--mode full`` (full backbone + Dense fine-tuning with low LR).
  - Active cross-encoder distillation (KL-divergence + MarginMSE on ``Qwen3-Reranker-0.6B`` logits)
    combined with multi-document in-batch InfoNCE.
  - Exports checkpoints directly in ``ColBERTLongEncoder``-compatible safetensors format (LoRA
    merged cleanly on CPU copy), ready for evaluation on ``dev1`` and ``train_unseen_q``.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/train_colbert.py --data data/training_colbert/distill_train.jsonl --out runs/train_mlateon_v1
  .venv/Scripts/python.exe -X utf8 scripts/train_colbert.py --data data/training_colbert/distill_train.jsonl --out runs/smoke_train --max-steps 5
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _eval_checkpoint_dev1(ckpt_dir: Path) -> dict[str, Any]:
    """Quick exact-GPU evaluation on internal dev1 (499 valid questions) using our Triton index."""
    import baseline_colbert as BC
    from cr.search import colbert_long as CL

    corpus, items = BC._load_dev1()
    layouts = CL.load_doc_layouts(corpus, ROOT / "data" / "extracted")
    enc = CL.ColBERTLongEncoder(str(ckpt_dir), device="cuda", local_files_only=True)
    q_gpu = enc.encode_queries([it["question"] for it in items], batch_size=32)
    store = CL.TokenDocStore.encode_corpus(
        corpus, enc, window_tokens=4096, margin_tokens=256, prefix_tokens=128, layouts=layouts
    )
    idx = CL.MultiscaleTokenIndex(store, scales=(3, 6, 12), device="cuda")
    recs = []
    for i, it in enumerate(items):
        wins = idx.search(
            q_gpu[i],
            lp=it["lp_clean"],
            lam=0.5,
            scales=(3, 6, 12),
            mode="stratified",
            n_out=160,
            layouts=layouts,
            attach_table_headers=True,
        )
        recs.append(
            {
                "qid": it["qid"],
                "doc_id": it["doc_id"],
                "lang": it.get("lang") or it["lingua"],
                "type": it["type"],
                "gruppo": it.get("group") or it["gruppo"],
                **BC._eval_window_list(wins, corpus, it),
            }
        )
    s = BC._summarize_records(f"dev1_{ckpt_dir.name}", recs)
    del idx, store, enc, q_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return s


def train(args: argparse.Namespace) -> dict[str, Any]:
    from cr.train.colbert_distill import (
        ColBERTDistillDataset,
        ColBERTDistillLoss,
        LengthBucketBatchSampler,
        TrainableColBERTModel,
        make_distill_collator,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _load_jsonl(Path(args.data))
    if not records:
        raise ValueError(f"Empty training dataset: {args.data}")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    model = TrainableColBERTModel(
        args.base_model,
        mode=args.mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=not args.no_grad_ckpt,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device)
    ps = model.trainable_param_summary()
    n_long = sum(1 for r in records if r.get("long_window", False))
    print(
        f"[TRAIN] base={args.base_model} mode={args.mode} | params={ps['trainable_params']:,}/{ps['total_params']:,} "
        f"({100.0 * ps['trainable_params'] / max(1, ps['total_params']):.2f}%) | "
        f"rows={len(records):,} (long={n_long:,}) | device={device} amp={amp_dtype}",
        flush=True,
    )

    ds = ColBERTDistillDataset(
        records, alt_prob=args.alt_prob, n_passages=args.n_passages, seed=args.seed
    )
    collator = make_distill_collator(
        model,
        max_doc_tokens=args.max_doc_tokens,
        max_long_doc_tokens=args.max_long_doc_tokens,
        max_prefix_tokens=args.max_prefix_tokens,
    )
    if n_long > 0:
        batch_sampler = LengthBucketBatchSampler(
            records,
            short_batch_size=args.batch_size,
            long_batch_size=args.long_batch_size,
            drop_last=len(ds) >= args.batch_size,
            seed=args.seed,
        )
        loader = DataLoader(ds, batch_sampler=batch_sampler, collate_fn=collator, num_workers=0)
    else:
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=len(ds) >= args.batch_size,
            collate_fn=collator,
            num_workers=0,
        )

    criterion = ColBERTDistillLoss(
        lambda_kl=args.lambda_kl,
        lambda_margin=args.lambda_margin,
        lambda_nce=args.lambda_nce,
        student_temp=args.student_temp,
        teacher_temp=args.teacher_temp,
        nce_temp=args.nce_temp,
    )

    dense_params = [p for p in model.dense_layers.parameters() if p.requires_grad]
    dense_ids = {id(p) for p in dense_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in dense_ids]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr})
    if dense_params:
        param_groups.append({"params": dense_params, "lr": args.lr * args.dense_lr_mult})
    trainable_params = backbone_params + dense_params
    optimizer = torch.optim.AdamW(
        param_groups, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98)
    )

    target_eff_bs = max(1, int(args.batch_size) * max(1, int(args.grad_accum)))
    steps_per_epoch = max(1, math.ceil(len(records) / float(target_eff_bs)))
    total_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    config_dump = vars(args).copy()
    config_dump["data"] = str(args.data)
    config_dump["out"] = str(out_dir)
    config_dump["param_summary"] = ps
    config_dump["n_records"] = len(records)
    config_dump["n_long_records"] = n_long
    config_dump["target_eff_bs"] = target_eff_bs
    config_dump["total_steps"] = total_steps
    (out_dir / "train_config.json").write_text(
        json.dumps(config_dump, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_examples = 0
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    running: dict[str, list[float]] = {}

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(args.epochs):
        for batch in loader:
            q_ids = batch.q_ids.to(device, non_blocking=True)
            q_attn = batch.q_attn.to(device, non_blocking=True)
            q_sm = batch.q_score_mask.to(device, non_blocking=True)
            d_ids = batch.d_ids.to(device, non_blocking=True)
            d_attn = batch.d_attn.to(device, non_blocking=True)
            d_sm = batch.d_score_mask.to(device, non_blocking=True)
            t_log = batch.teacher_logits.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                q_emb = model.encode_tokens(q_ids, q_attn)
                d_emb = model.encode_tokens(d_ids, d_attn)
                loss, m = criterion(q_emb, q_sm, d_emb, d_sm, t_log)
                # Weight each micro-batch proportionally to batch.batch_size so short (B=8) and
                # long (B=2) examples contribute with exact equal per-example gradient weight.
                loss_scaled = loss * (float(batch.batch_size) / float(target_eff_bs))

            scaler.scale(loss_scaled).backward()
            accum_examples += int(batch.batch_size)

            # Track embedding-cone anisotropy (random doc-token cosine) to protect FastPlaid 2-bit
            with torch.no_grad():
                flat_v = d_emb[d_sm]
                if flat_v.shape[0] >= 64:
                    step_s = max(1, flat_v.shape[0] // 64)
                    samp = flat_v[::step_s][:64].float()
                    gram = samp @ samp.T
                    n_s = gram.shape[0]
                    off_mean = (gram.sum() - gram.diagonal().sum()) / max(1, n_s * (n_s - 1))
                    m["cone_cos"] = float(off_mean.item())

            for k, v in m.items():
                running.setdefault(k, []).append(v)

            if accum_examples >= target_eff_bs:
                scaler.unscale_(optimizer)
                if accum_examples != target_eff_bs:
                    corr = float(target_eff_bs) / float(accum_examples)
                    for p_t in trainable_params:
                        if p_t.grad is not None:
                            p_t.grad.mul_(corr)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                accum_examples = 0
                global_step += 1

                if global_step == 1 or global_step % args.log_every == 0 or global_step == total_steps:
                    avg_m = {k: round(float(np.mean(vs)), 5) for k, vs in running.items()}
                    running.clear()
                    peak_gb = (
                        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                        if device == "cuda"
                        else 0.0
                    )
                    rec = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "lr": round(scheduler.get_last_lr()[0], 8),
                        "grad_norm": round(grad_norm, 4),
                        "peak_vram_gb": peak_gb,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        **avg_m,
                    }
                    history.append(rec)
                    print(
                        f"  step {global_step:4d}/{total_steps} (ep {epoch + 1}) | lr={rec['lr']:.2e} | "
                        f"loss={rec['loss_total']:.4f} (kl={rec.get('loss_kl', 0):.4f} "
                        f"mmse={rec.get('loss_margin', 0):.4f} nce={rec.get('loss_nce', 0):.4f}) | "
                        f"pos={rec.get('pos_cos_mean', 0):.3f} neg={rec.get('neg_cos_mean', 0):.3f} "
                        f"cone={rec.get('cone_cos', 0):.3f} | vram={peak_gb:.2f}GB | {rec['elapsed_s']:.0f}s",
                        flush=True,
                    )

                if args.save_every > 0 and global_step % args.save_every == 0 and global_step < total_steps:
                    ad_p = model.save_adapter_state(out_dir / f"adapter_step_{global_step:05d}.pt")
                    print(f"  [SAVE] Saved lightweight adapter {ad_p}", flush=True)

                if global_step >= total_steps:
                    break
        # Save end-of-epoch lightweight adapter for WiSE-FT sweeps across epochs
        ad_ep = model.save_adapter_state(out_dir / f"adapter_epoch_{epoch + 1}.pt")
        print(f"  [EPOCH {epoch + 1}] Saved lightweight adapter {ad_ep}", flush=True)
        if global_step >= total_steps:
            break

    final_adapter = model.save_adapter_state(out_dir / "adapter_final.pt")
    final_ckpt = model.export_colbert_checkpoint(out_dir / "checkpoint_final", wise_alpha=1.0)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device == "cuda" else 0.0
    summary: dict[str, Any] = {
        "final_adapter": str(final_adapter),
        "final_checkpoint": str(final_ckpt),
        "global_step": global_step,
        "peak_vram_gb": peak_gb,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    if args.eval_dev1 and device == "cuda":
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
        summary["dev1_eval"] = _eval_checkpoint_dev1(final_ckpt)
        a = summary["dev1_eval"]["all"]
        print(
            f"[DEV1 EVAL] 2K={a['primo_2k'][0]:.2f} | all_spans={a['ogni_2k'][0]:.2f} | "
            f"4K={a['primo_4k'][0]:.2f} | p128={a['pool128'][0]:.2f}",
            flush=True,
        )

    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[DONE] Saved {final_ckpt} and {out_dir / 'train_summary.json'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="distill_train.jsonl produced by prepare_colbert_training.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-model", type=str, default="lightonai/mLateOn")
    p.add_argument("--mode", choices=("lora", "full"), default="lora")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--long-batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--n-passages", type=int, default=8)
    p.add_argument("--max-doc-tokens", type=int, default=384)
    p.add_argument("--max-long-doc-tokens", type=int, default=1536)
    p.add_argument("--max-prefix-tokens", type=int, default=96)
    p.add_argument("--alt-prob", type=float, default=0.15, help="Cross-lingual question_alt sampling probability")
    p.add_argument("--lr", type=float, default=2.5e-5, help="2e-5..3e-5 recommended for lora, 1e-5 for full")
    p.add_argument("--dense-lr-mult", type=float, default=0.5, help="LR multiplier for PyLate Dense head")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lambda-kl", type=float, default=1.0)
    p.add_argument("--lambda-margin", type=float, default=0.05)
    p.add_argument("--lambda-nce", type=float, default=0.2)
    p.add_argument("--student-temp", type=float, default=1.0)
    p.add_argument("--teacher-temp", type=float, default=2.0)
    p.add_argument("--nce-temp", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--eval-dev1", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    if not args.cpu and torch.cuda.is_available():
        from probe6_common import gpu_guard

        gpu_guard("train_colbert")
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
