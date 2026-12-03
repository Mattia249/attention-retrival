"""Unit & smoke tests for leak-free mLateOn distillation data assembly, losses, LoRA, and export."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from cr.search import colbert_long as CL
from cr.train import colbert_distill as CD

ROOT = Path(__file__).resolve().parents[1]


def test_verify_zero_leakage_rejects_dev_test_and_shared_groups():
    reg = {
        "d_tr": {"doc_id": "d_tr", "split": "train", "gruppo": "g_train"},
        "d_tr_bad": {"doc_id": "d_tr_bad", "split": "train", "gruppo": "g_dev"},
        "d_dev": {"doc_id": "d_dev", "split": "dev", "gruppo": "g_dev"},
        "d_test": {"doc_id": "d_test", "split": "test", "gruppo": "g_test"},
    }
    rep = CD.verify_zero_leakage([{"doc_id": "d_tr"}], reg)
    assert rep["dev_test_doc_overlap"] == 0
    assert rep["dev_test_group_overlap"] == 0

    with pytest.raises(ValueError, match="split="):
        CD.verify_zero_leakage([{"doc_id": "d_dev"}], reg)
    with pytest.raises(ValueError, match="split="):
        CD.verify_zero_leakage([{"doc_id": "d_test"}], reg)
    with pytest.raises(ValueError, match="gruppo="):
        CD.verify_zero_leakage([{"doc_id": "d_tr_bad"}], reg)


def test_assemble_train_queries_zero_leakage_and_holdout():
    splits_csv = ROOT / "data" / "splits" / "documents.csv"
    if not splits_csv.is_file():
        pytest.skip("Repository data/splits/documents.csv not present")
    train_q, unseen_q, report = CD.assemble_train_queries(
        ROOT, include_p4t=True, include_p3=True, holdout_unseen_q=500, seed=42
    )
    assert report["train"]["dev_test_doc_overlap"] == 0
    assert report["train"]["dev_test_group_overlap"] == 0
    assert report["train_unseen_q"]["dev_test_doc_overlap"] == 0
    assert report["train_unseen_q"]["dev_test_group_overlap"] == 0
    assert len(unseen_q) == 500
    assert len(train_q) > 30_000
    assert {r["qid"] for r in train_q}.isdisjoint({r["qid"] for r in unseen_q})


def test_extract_gold_passage_covers_gold_and_header():
    text = (
        ("Introductory filler text. " * 40)
        + "HeaderColA | HeaderColB\nRowTarget | 42.5M EUR\n"
        + ("Trailing filler text. " * 40)
    )
    hdr_s = text.index("HeaderColA")
    hdr_e = hdr_s + len("HeaderColA | HeaderColB")
    ans_s = text.index("RowTarget")
    ans_e = ans_s + len("RowTarget | 42.5M EUR")
    layout = CL.DocLayout(doc_id="d0", title="Annual Report 2024", headings=[(0, 20, "Financials")])

    pref, body, cs, ce = CD.extract_gold_passage(
        text, [[ans_s, ans_e]], layout, target_chars=400, header_spans=[[hdr_s, hdr_e]]
    )
    assert "Annual Report 2024" in pref
    assert "RowTarget | 42.5M EUR" in body
    assert "HeaderColA | HeaderColB" in body
    assert cs <= hdr_s and ce >= ans_e


def test_lora_linear_merge_exact_equivalence():
    torch.manual_seed(0)
    base = nn.Linear(64, 128, bias=True)
    lora = CD.LoRALinear(base, r=8, alpha=16.0, dropout=0.0)
    with torch.no_grad():
        lora.lora_B.normal_(0, 0.1)
    x = torch.randn(4, 12, 64)
    y_lora = lora(x)
    merged = lora.merge_to_linear()
    y_merged = merged(x)
    assert float((y_lora - y_merged).abs().max().item()) < 1e-5


def test_colbert_distill_loss_active_kl_margin_nce_gradients():
    torch.manual_seed(0)
    B, K, Lq, Ld, D = 3, 4, 8, 16, 32
    q_raw = torch.randn(B, Lq, D, requires_grad=True)
    d_raw = torch.randn(B * K, Ld, D, requires_grad=True)
    q_emb = torch.nn.functional.normalize(q_raw, dim=-1)
    d_emb = torch.nn.functional.normalize(d_raw, dim=-1)
    q_mask = torch.ones((B, Lq), dtype=torch.bool)
    d_mask = torch.ones((B * K, Ld), dtype=torch.bool)
    d_mask[:, :3] = False  # prefix tokens masked out
    teacher_logits = torch.tensor(
        [[4.5, -1.0, -3.0, -4.0], [3.2, 0.5, -2.0, -5.0], [5.0, -2.5, -3.5, -4.5]]
    )

    crit = CD.ColBERTDistillLoss(lambda_kl=1.0, lambda_margin=0.5, lambda_nce=0.2)
    loss, m = crit(q_emb, q_mask, d_emb, d_mask, teacher_logits)
    assert torch.isfinite(loss)
    assert m["loss_kl"] > 0.0 and m["loss_margin"] > 0.0 and m["loss_nce"] > 0.0
    loss.backward()
    assert q_raw.grad is not None and torch.isfinite(q_raw.grad).all()
    assert d_raw.grad is not None and torch.isfinite(d_raw.grad).all()
    # Masked prefix tokens must receive zero gradient from MaxSim
    assert float(d_raw.grad[:, :3].abs().max().item()) == 0.0


def test_mlateon_collator_prefix_mask_and_export_reload_cpu(tmp_path):
    """End-to-end CPU check: LoRA wrap -> collator prefix masking -> 1 backward -> export -> ColBERTLongEncoder."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        model = CD.TrainableColBERTModel(
            "lightonai/mLateOn",
            mode="lora",
            lora_r=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
            gradient_checkpointing=False,
            local_files_only=True,
        )
    except Exception as exc:
        pytest.skip(f"lightonai/mLateOn not cached locally: {exc}")

    assert model.n_lora_layers > 0
    ps = model.trainable_param_summary()
    assert 0 < ps["trainable_params"] < ps["total_params"]

    sample_records = [
        {
            "question": "Qual è il fatturato consolidato del 2024?",
            "question_alt": "What is the consolidated revenue for 2024?",
            "passages": [
                {"prefix": "[Doc: Bilancio 2024 | Section: Ricavi]\n", "text": "Il fatturato consolidato 2024 raggiunge 4,2 miliardi di euro.", "is_pos": True},
                {"prefix": "[Doc: Bilancio 2024 | Section: Governance]\n", "text": "Il consiglio di amministrazione si riunisce trimestralmente a Milano.", "is_pos": False},
            ],
            "teacher_logits": [5.2, -4.1],
        },
        {
            "question": "What is the termination notice period?",
            "question_alt": "",
            "passages": [
                {"prefix": "[Doc: MSA Agreement | Section: Term]\n", "text": "Either party may terminate with 30 days prior written notice.", "is_pos": True},
                {"prefix": "[Doc: MSA Agreement | Section: Fees]\n", "text": "Invoices are payable within 45 days from receipt.", "is_pos": False},
            ],
            "teacher_logits": [4.8, -3.5],
        },
    ]
    ds = CD.ColBERTDistillDataset(sample_records, alt_prob=0.0, n_passages=2)
    collate = CD.make_distill_collator(model, max_doc_tokens=96, max_prefix_tokens=32)
    batch = collate([ds[0], ds[1]])

    # Verify prefix tokens are strictly masked out of d_score_mask while still present in d_attn
    assert int(batch.d_score_mask.sum()) < int(batch.d_attn.sum())
    assert not bool(batch.d_score_mask[:, 0].any())  # [CLS] masked
    assert not bool(batch.d_score_mask[:, 1].any())  # [D] masked

    # Run 1 optimizer step on CPU to verify non-zero weight update and clean export
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    crit = CD.ColBERTDistillLoss(lambda_kl=1.0, lambda_margin=0.5, lambda_nce=0.2)
    q_emb = model.encode_tokens(batch.q_ids, batch.q_attn)
    d_emb = model.encode_tokens(batch.d_ids, batch.d_attn)
    loss, _ = crit(q_emb, batch.q_score_mask, d_emb, batch.d_score_mask, batch.teacher_logits)
    loss.backward()
    opt.step()

    # Export merged checkpoint and verify ColBERTLongEncoder loads it with identical embeddings
    ckpt_dir = model.export_colbert_checkpoint(tmp_path / "mlateon_ckpt")
    model.eval()
    with torch.no_grad():
        q_before = model.encode_tokens(batch.q_ids[:1], batch.q_attn[:1])[0]

    reloaded = CL.ColBERTLongEncoder(str(ckpt_dir), device="cpu", local_files_only=True)
    q_after = reloaded.encode_query(sample_records[0]["question"])
    n_min = min(len(q_before), len(q_after))
    cos = float((q_before[:n_min] * q_after[:n_min]).sum(-1).mean().item())
    assert cos > 0.9999, f"Merged checkpoint diverged from live LoRA model: cos={cos}"

    # Verify save_adapter_state + export_wise_ft_checkpoint (alpha=1.0 matches live, alpha=0.0 matches base)
    ad_path = model.save_adapter_state(tmp_path / "adapter.pt")
    wise_1 = CD.export_wise_ft_checkpoint(ad_path, tmp_path / "wise_10", wise_alpha=1.0)
    reloaded_w1 = CL.ColBERTLongEncoder(str(wise_1), device="cpu", local_files_only=True)
    q_w1 = reloaded_w1.encode_query(sample_records[0]["question"])
    cos_w1 = float((q_after[:n_min] * q_w1[:n_min]).sum(-1).mean().item())
    assert cos_w1 > 0.99999, f"WiSE-FT alpha=1.0 diverged from merged export: cos={cos_w1}"

    wise_0 = CD.export_wise_ft_checkpoint(ad_path, tmp_path / "wise_00", wise_alpha=0.0)
    reloaded_w0 = CL.ColBERTLongEncoder(str(wise_0), device="cpu", local_files_only=True)
    base_enc = CL.ColBERTLongEncoder("lightonai/mLateOn", device="cpu", local_files_only=True)
    q_w0 = reloaded_w0.encode_query(sample_records[0]["question"])
    q_b0 = base_enc.encode_query(sample_records[0]["question"])
    cos_w0 = float((q_w0 * q_b0).sum(-1).mean().item())
    assert cos_w0 > 0.99999, f"WiSE-FT alpha=0.0 diverged from base mLateOn: cos={cos_w0}"


def test_length_bucket_batch_sampler_separates_short_and_long():
    recs = [{"long_window": (i < 6)} for i in range(22)]  # 6 long, 16 short
    sampler = CD.LengthBucketBatchSampler(recs, short_batch_size=8, long_batch_size=2, drop_last=True, seed=0)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 5  # 2 short + 3 long
    for b in batches:
        flags = {recs[i]["long_window"] for i in b}
        assert len(flags) == 1
        if True in flags:
            assert len(b) == 2
        else:
            assert len(b) == 8
