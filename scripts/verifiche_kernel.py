#!/usr/bin/env python
"""V4, V5, V6, V7: kernel, fallback e numeri (docs/fasi/M0-fondamenta.md).

Ogni verifica scrive **esito + numero + cosa si usa al posto**. La sezione si
aggiunge a ``runs/<data>-verifiche/REPORT.md`` (dopo ``scripts/verify_v1_v3.py``).

Uso::

    python scripts/verifiche_kernel.py
    python scripts/verifiche_kernel.py --no-gpu     # solo le prove che non toccano la GPU
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

MARCATORE = "<!-- verifiche-kernel -->"


def _import(name: str):
    try:
        mod = importlib.import_module(name)
        return mod, getattr(mod, "__version__", "?")
    except Exception as e:  # ImportError/BuildError/RuntimeError
        return None, f"{type(e).__name__}: {str(e)[:110]}"


def v4() -> dict:
    """V4: kernel Gated DeltaNet (flash-linear-attention + causal_conv1d)."""
    fla, fla_v = _import("fla")
    cc, cc_v = _import("causal_conv1d")
    import inspect

    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    using_fla = "fla" in inspect.getsource(Qwen3_5GatedDeltaNet)
    out = {
        "verifica": "V4",
        "titolo": "kernel Gated DeltaNet",
        "flash_linear_attention": {"versione": fla_v, "installato": fla is not None},
        "causal_conv1d": {"versione": cc_v, "installato": cc is not None},
        "percorso_del_modello": "kernel FLA" if (fla and cc) else "fallback PyTorch",
        "il_modello_usa_il_kernel": using_fla,
        "fallback": (
            "l'implementazione PyTorch di riferimento dentro transformers "
            "(`chunk_gated_delta_rule` / `causal_conv1d_fn` in PyTorch)"
        ),
        "stato": "APERTA (fallback registrato)" if not (fla and cc) else "CHIUSA",
        "cosa_si_usa_al_posto": "riferimento PyTorch: ~3-5x piu` lento del kernel CUDA",
        "nota": (
            "su Windows i pacchetti non si compilano: causal_conv1d cerca "
            "`bare_metal_version` (manca il toolkit CUDA 12.x), flash-attn richiede CUDA "
            "12.8 mentre il sistema ha CUDA 13.0. transformers segnala esplicitamente "
            "il fallback: `chunk_gated_delta_rule is falling back to its reference "
            "PyTorch implementation`."
        ),
        "torch": torch.__version__,
    }
    return out


def v5(gpu: bool) -> dict:
    """V5: FlashAttention 2 su sm_86; cosa crolla e cosa si usa al posto."""
    fa, fa_v = _import("flash_attn")
    out = {
        "verifica": "V5",
        "titolo": "FlashAttention 2 su sm_86",
        "flash_attn": {"versione": fa_v, "installato": fa is not None},
        "stato": "APERTA (fallback registrato)" if fa is None else "CHIUSA",
        "cosa_si_usa_al_posto": "sdpa (backend efficient di torch), poi eager",
    }
    if not gpu:
        out["nota"] = "--no-gpu: misura di throughput rinviata"
        return out

    from dataclasses import replace

    import torch

    import ar
    from ar.model.backbone import Backbone

    cfg = ar.config.load(ROOT / "configs", verbose=False).backbone
    nascite: dict[str, dict] = {}
    uscite: dict[str, object] = {}

    import ar

    torch.manual_seed(0)
    x = torch.randint(0, 50000, (1, 512), device="cuda")  # STESSO input per sdpa ed eager
    for impl in ("sdpa", "eager"):
        bb = Backbone(replace(cfg, attn_impl=impl), device="cuda")
        misura = {str(n): bb.throughput(n, device="cuda", reps=2) for n in (2048, 8192)}
        nascite[impl] = {
            "token_s": {k: v["token_s"] for k, v in misura.items()},
            "picco_MiB": max(v.get("picco_MiB", 0) for v in misura.values()),
        }
        uscite[impl] = bb.encode(x).float()
        bb.model.to("meta")
        del bb
        torch.cuda.empty_cache()
    delta = float((uscite["sdpa"] - uscite["eager"]).abs().max())
    out["nascite"] = nascite
    # provvisorio: in bf16 il rumore tra due implementazioni e` ~2-3e-2 su |h| <= 1,4
    out["soglia_sdpa_eager"] = 5e-2
    out["sdpa_uguale_ad_eager"] = delta < out["soglia_sdpa_eager"]
    out["delta_massimo_sdpa_eager"] = round(delta, 5)

    # backend di sdpa realmente disponibili con head_dim 256 su questa build
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(1, 8, 1024, 256, device="cuda", dtype=torch.bfloat16)
    backend: dict[str, bool] = {}
    for nome in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        try:
            with sdpa_kernel([getattr(SDPBackend, nome)]):
                torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            backend[nome] = True
        except Exception:
            backend[nome] = False
    out["backend_sdpa"] = backend

    # lunghezza massima: dal record piu` recente di bench/throughput_encode.py
    massimo, riga262 = None, None
    for cartella in sorted((ROOT / "runs").glob("*-throughput-encode"), reverse=True):
        f = cartella / "throughput.json"
        if not f.is_file():
            continue
        righe = [
            r
            for r in json.loads(f.read_text("utf-8")).get("righe", [])
            if r.get("L") == 16 and r.get("attn") == "sdpa"
        ]
        ok = [r for r in righe if r.get("esito") == "ok"]
        if ok:
            top = max(ok, key=lambda r: r["token"])
            massimo = {k: top.get(k) for k in ("token", "token_s", "picco_MiB")}
        riga262 = next((r for r in righe if r.get("token") == 262144), None)
        break
    out["max_forward_unico_L16_sdpa"] = massimo
    out["riga_262144"] = (riga262 or {}).get("esito")
    fallito_262 = bool(riga262) and str(riga262.get("esito", "")).startswith("OutOfMemory")
    if fallito_262:
        out["stato"] = "FALLITA a 262.144 token (azione registrata)"
        out["cosa_si_usa_al_posto"] = (
            "sdpa (backend efficient) fino a ~131K token in un forward unico; i 262K si "
            "fanno a blocchi con cache (M1-S4-T2) oppure con fla + flash-attn su Linux/WSL2"
        )
    out["esito"] = (
        "flash-attn non si installa (CUDA 13.0 di sistema vs binari torch cu128); il backend "
        f"FLASH di sdpa non e` disponibile con head_dim 256 su sm_86 (backend: {backend}); "
        "si usa EFFICIENT (richiede KV espanse: `sdpa_senza_gqa_nativo`, altrimenti torch "
        "ripiega su MATH, O(n^2)). sdpa vs eager sullo stesso input: delta massimo "
        f"{out['delta_massimo_sdpa_eager']} (soglia provvisoria {out['soglia_sdpa_eager']}): "
        f"{'entro la tolleranza' if out['sdpa_uguale_ad_eager'] else 'FUORI TOLLERANZA'}. "
        f"Forward unico a L = 16: massimo misurato "
        f"{massimo}; 262.144 token: {out['riga_262144']}"
    )
    return out


def v6(gpu: bool) -> dict:
    """V6: TOPS int8 reali (torch._int_mm) e fp16."""
    out = {"verifica": "V6", "titolo": "TOPS int8/fp16 reali", "stato": "APERTA"}
    if not gpu:
        out["nota"] = "--no-gpu: rinviata"
        return out
    import torch

    def cronometra(fn, reps=20):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    n, k, m = 8192, 8192, 8192
    a8 = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
    b8 = torch.randint(-127, 128, (k, m), dtype=torch.int8, device="cuda").contiguous()
    t8 = cronometra(lambda: torch._int_mm(a8, b8))
    tops8 = 2 * n * k * m / t8 / 1e12
    ah = torch.randn(n, k, dtype=torch.float16, device="cuda")
    bh = torch.randn(k, m, dtype=torch.float16, device="cuda")
    th = cronometra(lambda: ah @ bh)
    tops16 = 2 * n * k * m / th / 1e12
    nome = torch.cuda.get_device_name(0)
    out.update(
        {
            "dispositivo": nome,
            "int8_TOPS": round(tops8, 1),
            "fp16_TFLOPS": round(tops16, 1),
            "forma": f"_int_mm {n}x{k}x{m}",
            "soglia_del_piano": "int8 sopra ~130 TOPS su 3090",
            "esito": (
                f"int8 = {tops8:.1f} TOPS, fp16 = {tops16:.1f} TFLOPS → rapporto "
                f"{tops8 / max(tops16, 1e-9):.2f}x: "
                + ("la strada int8 conviene" if tops8 > 1.3 * tops16 else "la strada int8 NON conviene")
            ),
            "stato": "CHIUSA",
        }
    )
    return out


def v7(gpu: bool) -> dict:
    """V7: matmul int8 in Triton su Windows."""
    triton, ver = _import("triton")
    out = {
        "verifica": "V7",
        "titolo": "matmul int8 in Triton su Windows",
        "triton": {"versione": ver, "installato": triton is not None},
        "piattaforma": platform.system(),
    }
    if triton is None:
        out.update({"stato": "APERTA", "cosa_si_usa_al_posto": "torch._int_mm (V6)"})
        return out
    if not gpu:
        out["nota"] = "--no-gpu: kernel rinviato"
        return out
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _add(a_ptr, b_ptr, c_ptr, n, BLOCCO: tl.constexpr):
        pid = tl.program_id(0)
        off = pid * BLOCCO + tl.arange(0, BLOCCO)
        maschera = off < n
        tl.store(
            c_ptr + off,
            tl.load(a_ptr + off, mask=maschera).to(tl.int32) + tl.load(b_ptr + off, mask=maschera).to(tl.int32),
            mask=maschera,
        )

    n = 1 << 20
    a = torch.randint(-100, 100, (n,), dtype=torch.int8, device="cuda")
    b = torch.randint(-100, 100, (n,), dtype=torch.int8, device="cuda")
    c = torch.empty(n, dtype=torch.int32, device="cuda")
    _add[(triton.cdiv(n, 1024),)](a, b, c, n, BLOCCO=1024)
    ok = bool(torch.equal(c, a.to(torch.int32) + b.to(torch.int32)))
    out.update(
        {
            "kernel_compilato": ok,
            "int8_TOPS_con_triton": "non misurato (kernel di somma, non matmul)",
            "stato": "APERTA (Triton gira su Windows: il matmul int8 e` M4-S10)",
            "cosa_si_usa_al_posto": "torch._int_mm",
            "esito": f"triton {ver} compila e gira su {platform.system()} (esito corretto: {ok})",
        }
    )
    return out


def v8(gpu: bool) -> dict:
    """V8: larghezza e generazione del link PCIe + copia host -> device da pinned."""
    out = {"verifica": "V8", "titolo": "PCIe: gen/larghezza e copia host -> device"}
    try:
        ris = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,"
                "pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        gen, larg, gen_max, larg_max = ris.stdout.strip().split(", ")
        out.update({"gen_actuale": gen, "larghezza_actuale": larg, "gen_massima": gen_max, "larghezza_massima": larg_max})
    except Exception as e:
        out["nvidia_smi"] = f"{type(e).__name__}: {str(e)[:80]}"
        out["stato"] = "APERTA"
        return out
    if not gpu:
        out["nota"] = "--no-gpu: copia pinned rinviata"
        out["stato"] = "APERTA (link registrato)"
        return out
    import torch

    n = 1 << 30  # 1 GB
    host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    host.zero_()
    scaldatura = torch.empty(1 << 20, dtype=torch.uint8, pin_memory=True).to("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dispositivo = host.to("cuda")
    torch.cuda.synchronize()
    secondi = time.perf_counter() - t0
    gb_s = n / 2**30 / secondi
    out.update(
        {
            "copia_pinned_GiB_s": round(gb_s, 1),
            "copia_pinned_secondi": round(secondi, 3),
            "soglia_del_piano": "copia pinned sopra ~10 GB/s su PCIe 4.0 x16",
            "esito": (
                f"link gen {gen} x{larg} (max {gen_max} x{larg_max}); copia pinned 1 GiB a "
                f"{gb_s:.1f} GiB/s. Baseline registrato prima del cambio di scheda madre: "
                f"la verifica definitiva si rifà dopo il cambio"
            ),
            "stato": "APERTA (baseline registrato)",
            "cosa_si_usa_al_posto": "copia non pinned (piu` lenta) se il link e` ridotto",
        }
    )
    del scaldatura, host, dispositivo
    torch.cuda.empty_cache()
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from ar.gpu_guard import rifiuta_se_strata

    rifiuta_se_strata("verifiche_kernel.py")  # Strata occupa tutta la GPU: niente job in parallelo

    gpu = not a.no_gpu
    risultati = [v4(), v5(gpu), v6(gpu), v7(gpu), v8(gpu)]

    sys.path.insert(0, str(ROOT / "scripts"))
    import new_run

    run_dir = new_run.create_run("verifiche", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "kernel.json").write_text(
        json.dumps(risultati, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    righe = [MARCATORE, "", "## V4, V5, V6, V7 (kernel, fallback, TOPS)", ""]
    for r in risultati:
        righe.append(f"### {r['verifica']} — {r['titolo']}")
        righe.append(f"- esito: **{r.get('esito', r.get('stato'))}**")
        if r.get("flash_linear_attention"):
            righe.append(
                f"- flash-linear-attention: {r['flash_linear_attention']['versione']} | "
                f"causal_conv1d: {r['causal_conv1d']['versione']}"
            )
            righe.append(f"- il modello usa il kernel: {r['il_modello_usa_il_kernel']}")
            righe.append(f"- nota: {r['nota']}")
        if r.get("nascite"):
            for impl, v in r["nascite"].items():
                righe.append(
                    f"- `{impl}`: "
                    + ", ".join(f"{k} tok/s = {x}" for k, x in v.get("token_s", {}).items())
                    + f" | picco {v.get('picco_MiB')} MiB"
                    + (f" | stesso esito di sdpa: {v.get('stesso_esito_sdpa')}" if "stesso_esito_sdpa" in v else "")
                )
        if r.get("int8_TOPS"):
            righe.append(f"- int8 {r['int8_TOPS']} TOPS, fp16 {r['fp16_TFLOPS']} TFLOPS ({r['forma']})")
        if r.get("copia_pinned_GiB_s"):
            righe.append(
                f"- link: gen {r.get('gen_actuale')} x{r.get('larghezza_actuale')} "
                f"(max {r.get('gen_massima')} x{r.get('larghezza_massima')}); copia pinned "
                f"{r['copia_pinned_GiB_s']} GiB/s ({r['copia_pinned_secondi']} s per 1 GiB)"
            )
        if r.get("triton"):
            righe.append(f"- triton: {r['triton']['versione']} su {r['piattaforma']}")
        if r.get("cosa_si_usa_al_posto"):
            righe.append(f"- cosa si usa al posto: {r['cosa_si_usa_al_posto']}")
        righe.append(f"- stato: {r['stato']}")
        righe.append("")

    report = run_dir / "REPORT.md"
    testo = report.read_text("utf-8") if report.is_file() else "# Verifiche M0\n"
    testo = new_run.sostituisci_sezione(testo, MARCATORE, righe)
    report.write_text(testo, encoding="utf-8")

    for r in risultati:
        print(f"{r['verifica']}: {r['stato']} — {r.get('esito', '')[:110]}")
    print(f"report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
