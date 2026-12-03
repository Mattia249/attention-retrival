"""Train compact multilingual CPU cross-encoder reranker via LoRA distillation from 4B teacher.

Uses ``Horizon-Labs/multilingual-reranker-small`` (ModernBERT 22L H=384, Apache 2.0, 40+ langs)
and the already-annotated ``data/training_colbert/mix_definitivo_distill.jsonl`` (~240K pairs).
Saves epoch & step LoRA+head adapters ready for leak-free WiSE-FT selection on dev1 tuning subset (sviluppo).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.train.reranker_distill import (
    format_group_for_training,
    inject_lora_reranker,
    load_distill_groups,
    reranker_distill_loss,
    save_reranker_adapter,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", type=str, default="Horizon-Labs/multilingual-reranker-small")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "training_colbert" / "mix_definitivo_distill.jsonl")
    p.add_argument("--extracted", type=Path, default=ROOT / "data" / "extracted")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "2026-11-30-train-reranker-cpu")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-groups", type=int, default=8, help="Groups per micro-batch (8 groups x 8 = 64 seqs)")
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = 32 groups (256 pairs)")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=1.5)
    p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-rows", type=int, default=None)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train_config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2),
        encoding="utf-8",
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t_start = time.perf_counter()
    print(f"[train] Loading distillation groups from {args.data}...", flush=True)
    groups, cover_map = load_distill_groups(args.data, extracted_dir=args.extracted, max_rows=args.max_rows)
    print(f"[train] Loaded {len(groups):,} groups ({len(cover_map):,} internal train covers cached)", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, local_files_only=True)
    replaced = inject_lora_reranker(
        model,
        target_names=("Wqkv", "Wo", "Wi"),
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        train_head=True,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[train] Model={args.base_model} | LoRA layers={len(replaced)} | "
        f"trainable={n_train/1e6:.2f}M / {n_tot/1e6:.1f}M ({n_train/n_tot*100:.2f}%)",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model.to(device)
    model.train()

    steps_per_epoch = math.ceil(len(groups) / (args.batch_groups * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    print(
        f"[train] epochs={args.epochs} | steps/ep={steps_per_epoch} | total_steps={total_steps} | "
        f"warmup={warmup_steps} | amp={amp_dtype}",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    rng = random.Random(args.seed)
    global_step = 0
    history: list[dict[str, float]] = []
    opt.zero_grad(set_to_none=True)

    for ep in range(1, args.epochs + 1):
        order = list(range(len(groups)))
        rng.shuffle(order)

        ep_loss_sum = 0.0
        ep_kl_sum = 0.0
        ep_mm_sum = 0.0
        ep_micro = 0
        win_loss = 0.0
        win_kl = 0.0
        win_mm = 0.0
        win_cnt = 0
        t_ep = time.perf_counter()

        accum_count = 0
        for mb_start in range(0, len(order), args.batch_groups):
            mb_idxs = order[mb_start : mb_start + args.batch_groups]
            if not mb_idxs:
                continue

            q_flat: list[str] = []
            p_flat: list[str] = []
            t_rows: list[list[float]] = []
            k_size = len(groups[mb_idxs[0]].passages)
            valid_mb = True
            for gi in mb_idxs:
                qs, ps, t_lg = format_group_for_training(groups[gi], cover_map, rng)
                if len(ps) != k_size:
                    valid_mb = False
                    break
                q_flat.extend(qs)
                p_flat.extend(ps)
                t_rows.append(t_lg)
            if not valid_mb or not t_rows:
                continue

            enc = tok(
                q_flat,
                p_flat,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            t_tensor = torch.tensor(t_rows, dtype=torch.float32, device=device)  # [B, K]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(**enc).logits.squeeze(-1).view(len(t_rows), k_size)
                loss, parts = reranker_distill_loss(
                    logits,
                    t_tensor,
                    temperature=args.temperature,
                    margin_weight=args.margin_weight,
                )
                loss_scaled = loss / float(args.grad_accum)

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            lv = float(loss.detach().item())
            ep_loss_sum += lv
            ep_kl_sum += parts["kl"]
            ep_mm_sum += parts["margin_mse"]
            ep_micro += 1
            win_loss += lv
            win_kl += parts["kl"]
            win_mm += parts["margin_mse"]
            win_cnt += 1
            accum_count += 1

            is_last = (mb_start + args.batch_groups) >= len(order)
            if accum_count >= args.grad_accum or is_last:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1

                if global_step % 100 == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = time.perf_counter() - t_start
                    rate = global_step / max(elapsed, 1e-6)
                    eta_m = (total_steps - global_step) / max(rate, 1e-6) / 60.0
                    cur_lr = float(sched.get_last_lr()[0])
                    avg_l = win_loss / max(1, win_cnt)
                    avg_kl = win_kl / max(1, win_cnt)
                    avg_mm = win_mm / max(1, win_cnt)
                    history.append(
                        {
                            "step": global_step,
                            "epoch": ep,
                            "loss": round(avg_l, 4),
                            "kl": round(avg_kl, 4),
                            "margin_mse": round(avg_mm, 4),
                            "lr": cur_lr,
                        }
                    )
                    print(
                        f"  [ep {ep} step {global_step:4d}/{total_steps}] "
                        f"loss={avg_l:.4f} (kl={avg_kl:.4f}, mmse={avg_mm:.4f}) | "
                        f"lr={cur_lr:.2e} | {elapsed/60:.1f}m elapsed, ETA {eta_m:.1f}m",
                        flush=True,
                    )
                    win_loss = win_kl = win_mm = 0.0
                    win_cnt = 0

        ep_p = args.out_dir / f"adapter_epoch_{ep}.pt"
        save_reranker_adapter(
            model,
            ep_p,
            base_model_name=args.base_model,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            extra_meta={
                "epoch": ep,
                "global_step": global_step,
                "avg_loss": round(ep_loss_sum / max(1, ep_micro), 4),
                "avg_kl": round(ep_kl_sum / max(1, ep_micro), 4),
                "avg_margin_mse": round(ep_mm_sum / max(1, ep_micro), 4),
            },
        )
        print(
            f"[train] Saved {ep_p.name} | ep {ep} avg_loss={ep_loss_sum/max(1,ep_micro):.4f} "
            f"in {(time.perf_counter()-t_ep)/60:.1f}m",
            flush=True,
        )

    summary = {
        "base_model": args.base_model,
        "n_groups": len(groups),
        "epochs": args.epochs,
        "total_steps": global_step,
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train] DONE in {summary['elapsed_min']:.1f} min -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
