"""Unit tests for Phase B cross-encoder LoRA distillation, WiSE-FT merge, and loss."""

from __future__ import annotations

import torch

from ar.train.reranker_distill import (
    LoRALinear,
    export_wise_ft_reranker,
    inject_lora_reranker,
    reranker_distill_loss,
    save_reranker_adapter,
)


def test_reranker_distill_loss_prefers_teacher_order():
    teacher = torch.tensor([[5.0, 1.0, -2.0, -4.0]], dtype=torch.float32)
    s_good = torch.tensor([[3.5, 0.5, -1.5, -3.0]], dtype=torch.float32)
    s_bad = torch.tensor([[-3.0, -1.0, 1.0, 3.5]], dtype=torch.float32)
    l_good, _ = reranker_distill_loss(s_good, teacher)
    l_bad, _ = reranker_distill_loss(s_bad, teacher)
    assert float(l_good) < float(l_bad) * 0.25


def test_lora_and_wise_ft_exact_equivalence(tmp_path):
    """alpha=0 matches base model exactly; alpha=1 matches LoRA-adapted model exactly."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "Horizon-Labs/multilingual-reranker-small"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    base = AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True).eval()
    ft = AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True).eval()

    replaced = inject_lora_reranker(ft, r=4, alpha=8.0, dropout=0.0, train_head=True)
    assert len(replaced) == 22 * 4  # Wqkv, attn.Wo, mlp.Wi, mlp.Wo x 22 layers

    # Non-zero perturbation in LoRA B and classifier
    with torch.no_grad():
        for m in ft.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(0.0, 0.02)
        ft.classifier.weight.add_(0.05)

    enc = tok(["test query"], ["test passage text here"], return_tensors="pt")
    with torch.inference_mode():
        y_base = base(**enc).logits.clone()
        y_ft = ft(**enc).logits.clone()
    assert float((y_base - y_ft).abs().max()) > 1e-3

    ad_p = save_reranker_adapter(ft, tmp_path / "ad.pt", base_model_name=name, lora_r=4, lora_alpha=8.0)

    d0 = export_wise_ft_reranker(name, ad_p, alpha=0.0, out_dir=tmp_path / "a0", local_files_only=True)
    d1 = export_wise_ft_reranker(name, ad_p, alpha=1.0, out_dir=tmp_path / "a1", local_files_only=True)
    m0 = AutoModelForSequenceClassification.from_pretrained(str(d0), local_files_only=True).eval()
    m1 = AutoModelForSequenceClassification.from_pretrained(str(d1), local_files_only=True).eval()

    with torch.inference_mode():
        y0 = m0(**enc).logits
        y1 = m1(**enc).logits
    assert float((y0 - y_base).abs().max()) < 1e-5
    assert float((y1 - y_ft).abs().max()) < 1e-4
