#!/usr/bin/env python
"""Hidden state a L = 12 con PREFILL A BLOCCHI (VRAM limitata dal blocco, non dal documento).

Alternativa a ``scripts/hidden_dev.py`` (un forward unico per finestra, OOM sopra ~190K token):
qui il documento va a blocchi di ``--blocco`` token con cache (stato DeltaNet + K/V dei 3 layer di
attenzione piena), risultato equivalente al forward unico (``ar.model.prefill``). Stesso formato
di ``ar.train.hidden``: ``<doc_id>.npy`` (uint16 = bit di bfloat16, [N, 1024]),
``<doc_id>.offsets.npy`` (int32 [N, 2]), ``manifest.json``. Riprendibile.

Oltre i 262144 token (``max_position_embeddings``) la politica va scelta (``--oltre-limite``):
  errore     (default) il documento va in ``falliti`` con un messaggio esplicito
  finestre   flussi indipendenti di ``--finestra-max`` token con ``--sovrapposizione`` token di
             sovrapposizione; per ogni token resta la copia della finestra precedente
  estrapola  un solo flusso, posizioni oltre il limite (qualita' ignota: va verificata)

Scrive di default in ``data/hidden/qwen3.5-0.8b-L12-blocchi-v1/``. RIFIUTA le cartelle di
``hidden_dev.py`` (``qwen3.5-0.8b-L12`` e ``train51-qwen3.5-0.8b-L12``): non si sovrascrivono.
Nessun job GPU se gira Strata/llama-server (``ar.gpu_guard``).

Uso::

    python scripts/hidden_blocchi.py --doc 0704eff86e303236 --out /tmp/prova
    python scripts/hidden_blocchi.py --domande data/synth/eval-train51/train51.jsonl \\
        --doc 03ccdafe63c4946a 38687e6731abe1a4 --oltre-limite finestre \\
        --out data/hidden/train51-qwen3.5-0.8b-L12-blocchi-v1
"""

from __future__ import annotations

import argparse
import json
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
OUT_DEFAULT = ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12-blocchi-v1"
CARTELLE_PROTETTE = (
    ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12",
    ROOT / "data" / "hidden" / "train51-qwen3.5-0.8b-L12",
)
FRAZIONE_MEMORIA = 0.9  # fail-fast: senza tetto WDDM riversa la VRAM in RAM e tutto rallenta
CHIAVI_METODO = (
    "metodo",
    "blocco",
    "oltre_limite",
    "limite_posizioni",
    "finestra",
    "sovrapposizione",
)


def doc_id_da_domande(domande: Path) -> list[str]:
    visti: dict[str, None] = {}
    for riga in domande.read_text("utf-8").splitlines():
        if riga.strip():
            visti.setdefault(json.loads(riga)["doc_id"], None)
    return sorted(visti)


def processi_strata() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def voce_valida(voce: dict | None, sha_testo: str, metodo: dict, f_h: Path, f_o: Path) -> bool:
    """Il documento e' gia' fatto con QUESTO metodo (stesso testo, blocco, politica, finestra)."""
    # sotto il limite di posizioni la politica non ha effetto: non invalida il documento
    chiavi = [
        k
        for k in CHIAVI_METODO
        if k != "oltre_limite" or (voce or {}).get("n_token", 0) > metodo["limite_posizioni"]
    ]
    return bool(
        voce
        and voce.get("sha256_testo") == sha_testo
        and all(voce.get(k) == metodo[k] for k in chiavi)
        and f_h.is_file()
        and f_o.is_file()
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--domande", default=str(DOMANDE_DEV), help="jsonl da cui prendere i doc_id")
    p.add_argument("--doc", nargs="*", help="solo questi doc_id")
    p.add_argument("--out", default=str(OUT_DEFAULT))
    p.add_argument("--copia", default=str(COPIA_L12), help="copia troncata del backbone")
    p.add_argument("--blocco", type=int, default=8192, help="token per blocco (multiplo di 64)")
    p.add_argument("--oltre-limite", choices=("errore", "estrapola", "finestre"), default="errore")
    p.add_argument("--finestra-max", type=int, default=262144)
    p.add_argument("--sovrapposizione", type=int, default=32768)
    p.add_argument("--attenzione", choices=("auto", "sdpa", "manuale"), default="auto")
    p.add_argument("--attn", default="sdpa", help="attn_implementation al caricamento del modello")
    p.add_argument("--device", default="cuda", help="cuda (default) o cpu (solo prove piccole)")
    p.add_argument("--estrazioni", default=None)
    p.add_argument("--solo-conteggio", action="store_true", help="solo token per documento (CPU)")
    a = p.parse_args(argv)

    import numpy as np

    import ar
    from ar.model import prefill as PF
    from ar.train import data as D
    from ar.train import hidden as H

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    docs = a.doc or doc_id_da_domande(Path(a.domande))
    out_dir = Path(a.out)
    if out_dir.resolve() in {c.resolve() for c in CARTELLE_PROTETTE}:
        print(f"{out_dir}: cartella di hidden_dev.py, non si sovrascrive. Usa un'altra --out.")
        return 5
    if a.blocco % PF.CHUNK_GDN:
        print(f"ATTENZIONE: --blocco {a.blocco} non e' multiplo di {PF.CHUNK_GDN}", file=sys.stderr)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    cache = D.CacheDocumenti(tok, estrazioni=a.estrazioni)

    if a.solo_conteggio:
        limite = 262144
        tot = oltre = 0
        for d in docs:
            n = len(cache.get(d).ids)
            tot += n
            oltre += n > limite
            print(f"  {d}: {n} token{'  (oltre il limite)' if n > limite else ''}")
        print(f"{len(docs)} documenti, {tot} token, {oltre} oltre {limite}")
        return 0

    cuda = a.device.startswith("cuda")
    if cuda:
        from ar.gpu_guard import rifiuta_se_strata

        trovati = processi_strata()
        if trovati:
            print("Strata/llama-server in esecuzione: nessun job GPU.\n" + "\n".join(trovati))
            return 3
        rifiuta_se_strata("hidden_blocchi.py")

    import torch

    from ar.model.backbone import Backbone

    out_dir.mkdir(parents=True, exist_ok=True)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)
    t0 = time.perf_counter()
    bb = Backbone.da_copia(a.copia, device=a.device, attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"ATTENZIONE: attn_implementation={impl}, richiesta {a.attn}", file=sys.stderr)
        return 4
    limite = int(bb.text_model.config.max_position_embeddings)
    print(
        f"backbone L={bb.L} attn={impl} caricato in {time.perf_counter() - t0:.1f} s; "
        f"blocco {a.blocco}, attenzione {a.attenzione}, limite posizioni {limite}, "
        f"oltre_limite={a.oltre_limite}",
        flush=True,
    )

    manifest = H.leggi_manifest(out_dir)
    manifest.update(
        {
            "backbone": {
                "repo": bcfg.model,
                "revision": bcfg.revision,
                "layer": bb.L,
                "dtype": bcfg.dtype,
                "attn_impl": impl,
                "copia": Path(a.copia).name,
            },
            "tokenizer": {"repo": bcfg.model, "revision": bcfg.revision},
            "dtype_su_disco": H.DTYPE_SU_DISCO,
            "hidden": H.HIDDEN,
            "metodo": PF.METODO,
            "blocco": a.blocco,
            "oltre_limite": a.oltre_limite,
            "limite_posizioni": limite,
            "finestra_max": a.finestra_max,
            "sovrapposizione": a.sovrapposizione,
        }
    )
    manifest.setdefault("documenti", {})
    manifest.setdefault("falliti", {})
    fatti = nuovi = 0
    for d in docs:
        testo = cache.testo(d)
        sha_testo = D.sha256_testo(testo)
        doc = cache.get(d)
        n = len(doc.ids)
        metodo = PF.descrizione_metodo(
            blocco=a.blocco,
            oltre_limite=a.oltre_limite,
            n_token=n,
            limite=limite,
            finestra_max=a.finestra_max,
            sovrapposizione=a.sovrapposizione,
            attenzione=a.attenzione,
        )
        f_h, f_o = out_dir / f"{d}.npy", out_dir / f"{d}.offsets.npy"
        if voce_valida(manifest["documenti"].get(d), sha_testo, metodo, f_h, f_o):
            fatti += 1
            continue
        if n > limite and a.oltre_limite == "errore":
            manifest["falliti"][d] = {
                "n_token": n,
                "errore": f"oltre il limite di posizioni ({limite}): serve --oltre-limite",
            }
            H.scrivi_manifest(out_dir, manifest)
            print(f"  {d}: SALTATO ({n} token oltre {limite}, --oltre-limite errore)", flush=True)
            continue
        if cuda:
            torch.cuda.empty_cache()

        def progresso(fatti_b: int, totale: int, d=d, n=n) -> None:
            if fatti_b % 16 == 0 or fatti_b == totale:
                print(f"    {d}: blocco {fatti_b}/{totale}", flush=True)

        try:
            h, st = PF.codifica_a_blocchi_con_stats(
                bb,
                doc.ids,
                blocco=a.blocco,
                oltre_limite=a.oltre_limite,
                finestra_max=a.finestra_max,
                sovrapposizione=a.sovrapposizione,
                limite=limite,
                attenzione=a.attenzione,
                progresso=progresso,
            )
        except torch.OutOfMemoryError as e:
            if cuda:
                torch.cuda.empty_cache()
            manifest["falliti"][d] = {"n_token": n, "errore": f"OOM: {str(e)[:120]}"}
            H.scrivi_manifest(out_dir, manifest)
            print(f"  {d}: FALLITO (OOM, {n} token)", flush=True)
            continue
        H.scrivi_npy_atomico(f_h, H.da_torch_bf16(h))
        H.scrivi_npy_atomico(f_o, doc.offsets.astype(np.int32))
        manifest["documenti"][d] = {
            "n_token": n,
            "n_caratteri": doc.n_caratteri,
            **metodo,
            "finestra_usata": metodo["finestra"],
            "secondi": round(st.secondi, 2),
            "picco_MiB": None if st.picco_MiB is None else round(st.picco_MiB),
            "sha256_hidden": H.sha256_file(f_h),
            "sha256_offsets": H.sha256_file(f_o),
            "sha256_testo": sha_testo,
        }
        manifest["falliti"].pop(d, None)
        H.scrivi_manifest(out_dir, manifest)
        nuovi += 1
        picco = "" if st.picco_MiB is None else f", picco {st.picco_MiB:.0f} MiB"
        print(
            f"  {d}: {n} token, {st.n_blocchi} blocchi, {st.n_flussi} flussi, "
            f"{st.secondi:.1f} s ({n / max(st.secondi, 1e-9):.0f} tok/s){picco}",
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
