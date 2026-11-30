#!/usr/bin/env python
"""Hidden state a L = 12 dei 51 documenti dev di dev-p2r1 (M3-S10-T4), UNA volta, su disco.

Una sequenza per documento; se supera ``--finestra`` token (default ``long_doc_window`` di
configs/backbone.yaml, 200K) il forward si fa a finestre con ``--sovrapposizione`` token (4K) e
si tiene una sola copia della zona di sovrapposizione (quella della finestra precedente).
Se una finestra va in OOM il documento si rifa' con ``--finestra-ripiego`` (131072: il massimo
misurato con sdpa a L = 12 sulla 3090, runs/2026-11-23-throughput-encode) e il manifest registra
la finestra usata.

Scrive in ``data/hidden/qwen3.5-0.8b-L12/``: ``<doc_id>.npy`` (uint16 = bit di bfloat16,
[N, 1024]), ``<doc_id>.offsets.npy`` (int32 [N, 2], caratteri in text.txt), ``manifest.json``.
Riprendibile: salta i documenti con entrambi i file e la voce nel manifest (stesso testo).

Uso::

    python scripts/hidden_dev.py                       # tutti i 51 documenti
    python scripts/hidden_dev.py --doc 77353be2be9cdebc 1434723f5ac49636 --out /tmp/prova

Nessun job GPU se gira Strata/llama-server (``ar.gpu_guard``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

DOMANDE_DEV = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
COPIA_L12 = ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
FRAZIONE_MEMORIA = 0.9  # fail-fast: senza tetto WDDM riversa la VRAM in RAM e tutto rallenta


def doc_id_dev(domande: Path = DOMANDE_DEV) -> list[str]:
    visti: dict[str, None] = {}
    for riga in domande.read_text("utf-8").splitlines():
        if riga.strip():
            visti.setdefault(json.loads(riga)["doc_id"], None)
    return sorted(visti)


def _priorita_processo() -> str:
    """Alza la priorita' del PROPRIO processo a ALTA (Windows) e riporta quella LETTA.

    ``SetPriorityClass`` puo' fallire senza privilegi: si rilegge sempre con ``GetPriorityClass``,
    e nei tempi va il valore letto, non quello richiesto.
    """
    if os.name != "nt":
        return "non misurata (non Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        # handle come HANDLE: senza restype/argtypes ctypes tronca la pseudo-handle (-1) a int
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00000080)  # HIGH_PRIORITY_CLASS
        letta = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"non misurata ({type(e).__name__})"
    if letta == 0:
        return "non letta"
    if letta == 0x00000080:
        return "alta"
    if letta == 0x00000020:  # NORMAL_PRIORITY_CLASS
        return "normale"
    return f"altra ({letta:#x})"


def processi_strata() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def codifica_documento(bb, ids, finestra: int, sovrapposizione: int):
    """bit uint16 [N, 1024] dei token ``ids`` (int32 [N]); una copia per token.

    Ritorna ``(out, n_finestre, tempi)``. ``tempi`` in secondi: ``forward`` (somma dei
    ``bb.encode``, con sincronizzazione dopo ciascuno) e ``conversione`` (bf16 -> uint16, copia
    GPU->CPU e scrittura nell'array). Il trasferimento H2D di ``ids`` non e' in nessuna delle due.
    """
    import numpy as np
    import torch

    from ar.train.hidden import HIDDEN, da_torch_bf16, piano_finestre

    n = len(ids)
    out = np.empty((n, HIDDEN), dtype=np.uint16)
    piano = piano_finestre(n, finestra, sovrapposizione)
    t_forward = t_conversione = 0.0
    for inizio, fine, tieni in piano:
        x = torch.from_numpy(ids[inizio:fine].astype(np.int64)).unsqueeze(0).cuda()
        t0 = time.perf_counter()
        h = bb.encode(x)[0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        out[tieni:fine] = da_torch_bf16(h[tieni - inizio :])
        t_conversione += time.perf_counter() - t1
        t_forward += t1 - t0
        del x, h
    return out, len(piano), {"forward": t_forward, "conversione": t_conversione}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--domande", default=str(DOMANDE_DEV))
    p.add_argument("--doc", nargs="*", help="solo questi doc_id (prova)")
    p.add_argument("--out", default=None, help="default data/hidden/qwen3.5-0.8b-L12")
    p.add_argument("--copia", default=str(COPIA_L12), help="copia troncata del backbone")
    p.add_argument("--finestra", type=int, default=None, help="default long_doc_window (config)")
    p.add_argument("--sovrapposizione", type=int, default=None, help="default long_doc_overlap")
    p.add_argument("--finestra-ripiego", type=int, default=131072)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--estrazioni", default=None)
    p.add_argument("--solo-conteggio", action="store_true", help="solo token per documento (CPU)")
    p.add_argument(
        "--riscalda",
        action="store_true",
        help="un forward scartato di 8192 token prima del ciclo (esclude il primo forward)",
    )
    p.add_argument(
        "--no-empty-cache",
        action="store_true",
        help="non chiamare torch.cuda.empty_cache() all'inizio di ogni documento",
    )
    a = p.parse_args(argv)
    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print("ATTENZIONE: tempi a priorita' normale", flush=True)

    import numpy as np

    import ar
    from ar.train import data as D
    from ar.train import hidden as H

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    finestra = a.finestra or bcfg.long_doc_window
    sovr = a.sovrapposizione if a.sovrapposizione is not None else bcfg.long_doc_overlap
    docs = a.doc or doc_id_dev(Path(a.domande))
    out_dir = Path(a.out) if a.out else ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12"
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    cache = D.CacheDocumenti(tok, estrazioni=a.estrazioni)

    if a.solo_conteggio:
        tot = 0
        lunghi = {finestra: 0, a.finestra_ripiego: 0}
        for d in docs:
            n = len(cache.get(d).ids)
            tot += n
            for w in lunghi:
                lunghi[w] += n > w
        print(f"{len(docs)} documenti, {tot} token, {tot * 2048 / 2**30:.2f} GiB di hidden")
        print("documenti che richiedono le finestre:", lunghi)
        return 0

    from ar.gpu_guard import rifiuta_se_strata

    trovati = processi_strata()
    if trovati:
        print("Strata/llama-server in esecuzione: nessun job GPU.\n" + "\n".join(trovati))
        return 3
    rifiuta_se_strata("hidden_dev.py")

    import torch

    from ar.model.backbone import Backbone

    torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)
    t0 = time.perf_counter()
    bb = Backbone.da_copia(a.copia, device="cuda", attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"ATTENZIONE: attn_implementation={impl}, richiesta {a.attn}", file=sys.stderr)
        return 4
    carico = time.perf_counter() - t0
    print(f"backbone L={bb.L} attn={impl} caricato in {carico:.1f} s", flush=True)

    manifest = H.leggi_manifest(out_dir)
    manifest.update(
        {
            "backbone": {
                "repo": bcfg.model,
                "revision": bcfg.revision,
                "layer": bb.L,
                "dtype": bcfg.dtype,
                "attn_impl": impl,
                "copia": str(Path(a.copia).name),
            },
            "tokenizer": {"repo": bcfg.model, "revision": bcfg.revision},
            "dtype_su_disco": H.DTYPE_SU_DISCO,
            "hidden": H.HIDDEN,
            "finestra": finestra,
            "finestra_ripiego": a.finestra_ripiego,
            "sovrapposizione": sovr,
            "priorita_processo": priorita,
            "empty_cache_per_documento": not a.no_empty_cache,
        }
    )
    manifest.setdefault("documenti", {})
    manifest.setdefault("falliti", {})
    if a.riscalda:
        x = torch.randint(0, 1000, (1, 8192)).cuda()
        t0 = time.perf_counter()
        bb.encode(x)  # forward scartato: esclude il costo del primo forward dai tempi
        torch.cuda.synchronize()
        print(f"riscaldamento: 8192 token (scartato) in {time.perf_counter() - t0:.2f} s", flush=True)
        del x
    fatti = nuovi = 0
    for d in docs:
        testo = cache.testo(d)
        sha_testo = D.sha256_testo(testo)
        voce = manifest["documenti"].get(d)
        f_h, f_o = out_dir / f"{d}.npy", out_dir / f"{d}.offsets.npy"
        if voce and voce.get("sha256_testo") == sha_testo and f_h.is_file() and f_o.is_file():
            fatti += 1
            continue
        doc = cache.get(d)
        n = len(doc.ids)
        if not a.no_empty_cache:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        usata = finestra
        # i tempi parziali (tempi) riguardano solo il tentativo riuscito; ``secondi`` include anche
        # un eventuale tentativo andato in OOM
        try:
            try:
                h, n_fin, tempi = codifica_documento(bb, doc.ids, usata, sovr)
            except torch.OutOfMemoryError:
                if n <= a.finestra_ripiego:
                    raise
                torch.cuda.empty_cache()
                usata = a.finestra_ripiego
                print(f"  {d}: OOM a {finestra}, ripiego a {usata}", flush=True)
                h, n_fin, tempi = codifica_documento(bb, doc.ids, usata, sovr)
        except torch.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            manifest["falliti"][d] = {"n_token": n, "errore": f"OOM: {str(e)[:120]}"}
            H.scrivi_manifest(out_dir, manifest)
            print(f"  {d}: FALLITO (OOM, {n} token)", flush=True)
            continue
        torch.cuda.synchronize()
        sec = time.perf_counter() - t1
        picco = torch.cuda.max_memory_allocated() / 2**20
        t2 = time.perf_counter()
        H.scrivi_npy_atomico(f_h, h)
        H.scrivi_npy_atomico(f_o, doc.offsets.astype(np.int32))
        t3 = time.perf_counter()
        sha_h, sha_o = H.sha256_file(f_h), H.sha256_file(f_o)
        t4 = time.perf_counter()
        manifest["documenti"][d] = {
            "n_token": n,
            "n_caratteri": doc.n_caratteri,
            "n_finestre": n_fin,
            "finestra_usata": usata if n_fin > 1 else None,
            "secondi": round(sec, 2),
            "picco_MiB": round(picco),
            "sha256_hidden": sha_h,
            "sha256_offsets": sha_o,
            "sha256_testo": sha_testo,
            "t_forward": round(tempi["forward"], 3),
            "t_conversione": round(tempi["conversione"], 3),
            "t_scrittura_npy": round(t3 - t2, 3),
            "t_sha256": round(t4 - t3, 3),
        }
        manifest["falliti"].pop(d, None)
        H.scrivi_manifest(out_dir, manifest)
        nuovi += 1
        print(
            f"  {d}: {n} token, {n_fin} finestre, {sec:.1f} s ({n / sec:.0f} tok/s), "
            f"picco {picco:.0f} MiB | forward {tempi['forward']:.1f} s, "
            f"conversione {tempi['conversione']:.1f} s, npy {t3 - t2:.1f} s, sha256 {t4 - t3:.1f} s",
            flush=True,
        )
        del h
    voci = manifest["documenti"]
    manifest["n_documenti"] = len(voci)
    manifest["n_token"] = sum(v["n_token"] for v in voci.values())
    manifest["n_documenti_a_finestre"] = sum(1 for v in voci.values() if v["n_finestre"] > 1)
    H.scrivi_manifest(out_dir, manifest)
    print(
        f"fatti ora {nuovi}, gia' presenti {fatti}, falliti {len(manifest['falliti'])}; "
        f"token totali {manifest['n_token']}, documenti a finestre {manifest['n_documenti_a_finestre']}"
    )
    return 1 if manifest["falliti"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
