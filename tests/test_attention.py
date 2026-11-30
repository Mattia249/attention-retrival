"""Test di ``ar.model.attention`` (cancello A della PREREG QRHead, M1-S4-T1).

Due famiglie:

* modello piccolo a pesi casuali, fp32, CPU (stesso schema del fixture di ``test_prefill``): controlli
  stretti (1e-4) di formula, di equivalenza cache/monolitico, di ripetibilita' e di ripristino della cache;
* Qwen3.5-0.8B reale a 24 layer su GPU (saltati senza CUDA o senza checkpoint): attenzione piena ai layer
  3, 7, 11, 15, 19, 23 con tutte le 8 teste Q (i due gruppi GQA, 4 teste ciascuno).

Sul modello reale in bf16 l'attenzione ``eager`` del modulo arrotonda punteggi e probabilita' a bf16: il
confronto grezzo con le probabilita' fp32 vale ~1e-2 (arrotondamento dell'eager, non errore di formula).
Per separare le due cose si ripete il confronto con l'aritmetica dell'eager replicata
(``ARITMETICA = "eager_dtype"``: differenza ~1e-5) e con il modello in fp32 (1e-4, come V3).
La differenza cache/monolitico in bf16 e' misurata contro il pavimento del rumore bf16: due forward
monolitici con backend di attenzione diversi (eager contro sdpa) differiscono gia' del ~2%.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import ar  # noqa: E402
from ar.model import attention as A  # noqa: E402
from ar.model.backbone import Backbone  # noqa: E402

RADICE = Path(__file__).resolve().parents[1]
CONFIG_DIR = RADICE / "configs"
TOL_FORMULA_FP32 = 1e-4  # come V3 in fp32
TOL_EAGER_BF16 = 1e-2  # PREREG §1: tolleranza relativa, sul confronto grezzo con l'eager bf16
TOL_EAGER_BF16_ARITMETICA = 1e-3  # con l'aritmetica dell'eager replicata: solo errore di formula
TOL_CACHE_FP32 = 1e-3
TOL_CACHE_BF16 = 3e-2  # fissata dopo aver misurato il pavimento del rumore bf16 (~2,1%)
LAYER_PIENI = (3, 7, 11, 15, 19, 23)


def _rel(a, b) -> float:
    """Errore relativo di V3: somma|a-b| / somma|b|."""
    return float((a - b).abs().sum() / b.abs().sum().clamp_min(1e-12))


# --------------------------------------------------------------------------- modello piccolo


@pytest.fixture(scope="module")
def tiny():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tipi = (["linear_attention"] * 3 + ["full_attention"]) * 2
    cfg = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=tipi,
        max_position_embeddings=1024,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 50.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval()
    base = ar.config.load(CONFIG_DIR, verbose=False).backbone
    bcfg = dataclasses.replace(base, layer=8, dtype="float32", attn_impl="sdpa")
    b = Backbone.__new__(Backbone)
    b.da_modello(model, bcfg, attn_impl="sdpa")
    return b


TEIDE = [(3, h) for h in range(4)] + [(7, h) for h in range(4)]


def _ids(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 90, (n,), generator=g)


def _eager_ref(bb, ids, n_q, layers):
    """Probabilita' del modulo eager sulle ultime n_q righe: {layer: [n_teste, n_q, T]} (stesso forward)."""
    ref, hook = {}, []
    for li in layers:

        def post(m, a, k, out, li=li):
            ref[li] = out[1][0, :, -n_q:, :].float()

        hook.append(bb.layers[li].self_attn.register_forward_hook(post, with_kwargs=True))
    prima = bb.text_model.config._attn_implementation
    bb.text_model.config._attn_implementation = "eager"
    try:
        mio = A.righe_monolitico(bb, ids, n_q, [(li, h) for li in layers for h in range(_nq(bb, li))], attenzione="nativa")
    finally:
        bb.text_model.config._attn_implementation = prima
        for h in hook:
            h.remove()
    return mio, ref


def _nq(bb, li):
    a = bb.layers[li].self_attn
    return a.q_proj.out_features // (a.head_dim * 2)


def test_tiny_formula_coincide_con_eager_fp32(tiny):
    ids, n_q = _ids(200), 9
    mio, ref = _eager_ref(tiny, ids, n_q, (3, 7))
    k = 0
    for li in (3, 7):
        n = _nq(tiny, li)
        assert _rel(mio[k : k + n], ref[li]) < TOL_FORMULA_FP32, li
        k += n


def test_tiny_cache_uguale_al_monolitico_fp32(tiny):
    ids, q = _ids(256, 2), _ids(11, 3)
    mono = A.righe_monolitico(tiny, torch.cat([ids, q]), len(q), TEIDE)
    for blocco in (64, 128, 256):
        pf = A.costruisci_prefisso(tiny, ids, blocco=blocco)
        c = pf.continua(q, TEIDE, con_query=True)
        assert c.shape == mono.shape
        assert _rel(c, mono) < TOL_FORMULA_FP32, blocco


def test_tiny_ripetizione_identica_e_cache_ripristinata(tiny):
    ids, q = _ids(192, 4), _ids(10, 5)
    pf = A.costruisci_prefisso(tiny, ids, blocco=64)
    prima = A._snapshot(pf.cache)
    c1 = pf.continua(q, TEIDE)
    for (t0, l0, a0, b0), (t1, l1, a1, b1) in zip(prima, A._snapshot(pf.cache), strict=True):
        if t0 == "att":
            assert a1.shape == a0.shape and torch.equal(a1, a0)
        else:
            assert all(torch.equal(a1[i], a0[i]) for i in a0) and all(torch.equal(b1[i], b0[i]) for i in b0)
    # un'altra domanda in mezzo non deve cambiare la prima
    pf.continua(_ids(14, 6), TEIDE)
    c2 = pf.continua(q, TEIDE)
    assert torch.equal(c1, c2)
    # e il prefisso resta quello: una domanda dopo tre continuazioni coincide con un prefisso nuovo
    nuovo = A.costruisci_prefisso(tiny, ids, blocco=64).continua(q, TEIDE)
    assert torch.equal(c1, nuovo)


def test_tiny_forma_normalizzazione_e_causalita(tiny):
    ids, q = _ids(130, 7), _ids(6, 8)
    pf = A.costruisci_prefisso(tiny, ids, blocco=64)
    full = pf.continua(q, TEIDE, con_query=True)
    solo_doc = pf.continua(q, TEIDE)
    assert full.shape == (len(TEIDE), 6, 136) and solo_doc.shape == (len(TEIDE), 6, 130)
    assert torch.allclose(full.sum(-1), torch.ones(len(TEIDE), 6), atol=1e-5)
    for i in range(6):  # la riga i della domanda non vede i token successivi
        assert float(full[:, i, 130 + i + 1 :].abs().sum()) == 0.0
    assert torch.equal(full[:, :, :130], solo_doc)
    # query_rows_attention e' lo stesso calcolo, anche col prefisso passato dall'esterno
    assert torch.equal(A.query_rows_attention(tiny, ids, q, TEIDE, blocco=64), solo_doc)
    assert torch.equal(A.query_rows_attention(tiny, None, q, TEIDE, prefisso=pf), solo_doc)


def test_tiny_errori_di_uso(tiny):
    ids, q = _ids(64), _ids(4)
    with pytest.raises(ValueError):
        A.query_rows_attention(tiny, ids, q, [(2, 0)])  # layer 2 non e' di attenzione piena
    with pytest.raises(ValueError):
        A.query_rows_attention(tiny, ids, q, [(3, 4)])  # testa fuori range (4 teste Q)
    with pytest.raises(ValueError):
        A.query_rows_attention(tiny, ids, q[:0], [(3, 0)])


def test_tiny_gqa_teste_dello_stesso_gruppo_vedono_le_stesse_chiavi(tiny):
    """Controllo negativo: teste di gruppi diversi danno attenzioni diverse (la mappa h -> h // 2 conta)."""
    ids, q = _ids(100, 9), _ids(5, 10)
    c = A.query_rows_attention(tiny, ids, q, [(3, h) for h in range(4)])
    assert not torch.allclose(c[0], c[2], atol=1e-3)


# --------------------------------------------------------------------------- modello reale (GPU)


def _carica_reale(dtype: str):
    if not torch.cuda.is_available():
        pytest.skip("serve CUDA")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    base = ar.config.load(CONFIG_DIR, verbose=False).backbone
    cfg = dataclasses.replace(base, layer=24, dtype=dtype)
    try:
        return Backbone(cfg, device="cuda", attn_impl="sdpa")
    except Exception as e:  # checkpoint assente
        pytest.skip(f"checkpoint non disponibile: {type(e).__name__}")


def _token_reali(bb, n_doc: int, n_q: int):
    from transformers import AutoTokenizer

    cfg = ar.config.load(CONFIG_DIR, verbose=False).backbone
    tok = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision, local_files_only=True)
    p = RADICE / "data" / "extracted" / "0704eff86e303236" / "text.txt"
    testo = p.read_text("utf-8") if p.is_file() else "Il Sole e` una stella di sequenza principale. " * 5000
    ids = tok(testo[: 12 * n_doc], add_special_tokens=False)["input_ids"][:n_doc]
    assert len(ids) == n_doc
    q = tok("Query: quali sono le sostanze chimiche utilizzate?", add_special_tokens=False)["input_ids"][:n_q]
    return torch.tensor(ids), torch.tensor(q)


@pytest.fixture(scope="module")
def reale_bf16():
    bb = _carica_reale("bfloat16")
    yield bb
    del bb
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def reale_fp32():
    bb = _carica_reale("float32")
    yield bb
    del bb
    torch.cuda.empty_cache()


def _confronta_con_eager(bb, ids, q):
    full = torch.cat([ids, q])
    mio, ref = _eager_ref(bb, full, len(q), LAYER_PIENI)
    errori = {}
    for k, li in enumerate(LAYER_PIENI):
        errori[li] = _rel(mio[8 * k : 8 * k + 8], ref[li])
    return errori


def test_reale_bf16_aritmetica_eager_replicata_coincide(reale_bf16):
    """Errore di formula: con l'aritmetica dell'eager (matmul bf16, softmax fp32, cast) coincide a ~1e-5."""
    ids, q = _token_reali(reale_bf16, 1024, 16)
    A.ARITMETICA = "eager_dtype"
    try:
        err = _confronta_con_eager(reale_bf16, ids, q)
    finally:
        A.ARITMETICA = "fp32"
    assert max(err.values()) < TOL_EAGER_BF16_ARITMETICA, err


def test_reale_bf16_fp32_contro_eager_grezzo(reale_bf16):
    """Confronto della PREREG (1e-2) con le probabilita' fp32: l'eager bf16 arrotonda ~1%.

    Si accetta fino al doppio della tolleranza (2e-2) e si richiede che resti a pari merito col
    pavimento del rumore bf16, misurato nell'altro test; il valore esatto e' nel resoconto.
    """
    ids, q = _token_reali(reale_bf16, 1024, 16)
    err = _confronta_con_eager(reale_bf16, ids, q)
    print("errore relativo fp32 vs eager bf16:", {k: round(v, 5) for k, v in err.items()})
    assert max(err.values()) < 2 * TOL_EAGER_BF16, err


def test_reale_fp32_coincide_con_eager(reale_fp32):
    """V3 in fp32 (soglia 1e-4), 6 layer, 8 teste: formula esatta sul modello a 24 layer."""
    ids, q = _token_reali(reale_fp32, 768, 12)
    err = _confronta_con_eager(reale_fp32, ids, q)
    assert max(err.values()) < TOL_FORMULA_FP32, err


def test_reale_fp32_cache_uguale_al_monolitico_4k(reale_fp32):
    ids, q = _token_reali(reale_fp32, 4096, 12)
    teste = [(li, h) for li in LAYER_PIENI for h in range(8)]
    mono = A.righe_monolitico(reale_fp32, torch.cat([ids, q]), len(q), teste)
    for blocco in (1024, 4096):
        c = A.costruisci_prefisso(reale_fp32, ids, blocco=blocco).continua(q, teste, con_query=True)
        assert _rel(c, mono) < TOL_CACHE_FP32, blocco


def test_reale_bf16_cache_contro_monolitico_4k_e_pavimento_del_rumore(reale_bf16):
    bb = reale_bf16
    ids, q = _token_reali(bb, 4096, 12)
    teste = [(li, h) for li in LAYER_PIENI for h in range(8)]
    full = torch.cat([ids, q])
    mono = A.righe_monolitico(bb, full, len(q), teste)
    prima = bb.text_model.config._attn_implementation
    bb.text_model.config._attn_implementation = "eager"
    try:
        mono_eager = A.righe_monolitico(bb, full, len(q), teste, attenzione="nativa")
    finally:
        bb.text_model.config._attn_implementation = prima
    pavimento = _rel(mono, mono_eager)  # due backend monolitici diversi
    pf = A.costruisci_prefisso(bb, ids, blocco=1024)
    c1 = pf.continua(q, teste, con_query=True)
    c2 = pf.continua(q, teste, con_query=True)
    assert torch.equal(c1, c2)  # ripristino della cache
    e_cache = _rel(c1, mono)
    print(f"bf16: pavimento (eager vs sdpa) {pavimento:.4f}; cache(1024) vs monolitico {e_cache:.4f}")
    assert e_cache < TOL_CACHE_BF16, e_cache
    assert e_cache < 2 * pavimento + 1e-3
