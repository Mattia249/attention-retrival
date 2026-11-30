"""Sonda 3 (parte 1): stati ricorrenti DeltaNet finali per documento, una passata continua.

Per ogni documento di training (cache ``data/hidden/train-L12-w32k``) e di dev (``qwen3.5-0.8b-L12-w32k``)
tokenizza il testo come nel resto del repo (stessi offset, verificati), fa UN prefill continuo a blocchi con
cache (``ar.model.prefill`` via ``ar.model.stato_deltanet``) e salva lo stato finale dei 9 layer DeltaNet
sotto il 12 (0,1,2,4,5,6,8,9,10): fp32 ``[9, 16, 128, 128]`` (~9,4 MB). Riprendibile (salta i file gia' fatti),
scrittura atomica. Parallelizzabile in processi: ``--shard i --n-shard N`` (i documenti si distribuiscono a
round-robin dal piu' lungo).

I documenti oltre il limite di posizioni del modello (262144 token) NON si possono processare in un solo flusso:
lo stato e' quello del flusso sugli ULTIMI 262144 token (``info.inizio`` > 0 li segnala).

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/sonda3_stati.py --shard 0 --n-shard 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from sistema_finale import _priorita_processo  # noqa: E402

HIDDEN_TRAIN = RADICE / "data/hidden/train-L12-w32k"
HIDDEN_DEV = RADICE / "data/hidden/qwen3.5-0.8b-L12-w32k"
OUT = RADICE / "runs/2026-11-27-sonda3"


def guardia_gpu(chi: str) -> None:
    """Come ``rifiuta_se_strata`` ma sul pericolo reale (GPU occupata, processi di calcolo, WSL, Strata).

    La porta 8080 e' occupata da un server di trasferimento file NON legato a Strata (pythonw ``server.py``,
    nessuna memoria GPU): ``rifiuta_se_strata`` darebbe un falso positivo. Qui la sola porta non basta a
    fermare il job; contano la memoria GPU, i processi di calcolo e WSL. ``gpu_guard.py`` non e' modificato.
    """
    from ar.gpu_guard import SOGLIA_MIB_LIBERA, GpuOccupata, stato

    s = stato()
    if (
        any("strata" in x.lower() or "llama" in x.lower() for x in s["processi_di_calcolo"])
        or (s["gpu_usata_mib"] or 0) > SOGLIA_MIB_LIBERA
        or s["processi_di_calcolo"]
        or s["wsl_attiva"]
    ):
        raise GpuOccupata(f"{chi}: GPU non libera: {s}")
    print(f"[guardia GPU] libera (porta 8080 in ascolto da altro server: {s['strata_in_ascolto']}): {s}", flush=True)


def elenco_documenti() -> list[tuple[str, str, int]]:
    """``[(doc_id, insieme, n_token)]`` train + dev, dal piu' lungo."""
    from ar.train import hidden as H

    voci = []
    for nome, cart in (("train", HIDDEN_TRAIN), ("dev", HIDDEN_DEV)):
        for d, v in H.leggi_manifest(cart)["documenti"].items():
            voci.append((d, nome, int(v["n_token"])))
    voci.sort(key=lambda x: (-x[2], x[0]))
    return voci


def controllo_orientamento(bb, tok, doc_id: str) -> dict:
    """Sul modello reale (bf16, GPU): ``q_T^T S_T`` contro l'ingresso della norma gated, ultimo token."""
    import torch

    from ar.model import stato_deltanet as SD
    from ar.train import data as D

    ids, _ = D.tokenizza_documento(tok, D.leggi_testo(doc_id))
    ids = torch.as_tensor(ids[:400].astype(np.int64))
    cat, hooks = {}, []
    for l in SD.LAYER_DELTANET:
        mod = bb.layers[l].linear_attn

        def pre(m, args, kwargs, l=l, mod=mod):
            cat[l] = args[0].reshape(1, -1, mod.num_v_heads, mod.head_v_dim)[0, -1].float().clone()

        hooks.append(mod.norm.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with SD.cattura_q(bb) as qs, torch.no_grad():
            bb.encode(ids.unsqueeze(0).to("cuda"))
        qs = {l: v.clone() for l, v in qs.items()}
    finally:
        for h in hooks:
            h.remove()
    stati, _ = SD.stati_finali(bb, ids, blocco=128)
    out = {}
    for i, l in enumerate(SD.LAYER_DELTANET):
        o = SD.lettura(qs[l][-1], stati[i].to("cuda"))
        r = cat[l].to("cuda")
        out[l] = round(float((o - r).norm() / r.norm()), 5)
    return {"errore_relativo_per_layer": out, "n_token": int(ids.numel())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shard", type=int, default=1)
    p.add_argument("--blocco", type=int, default=8192)
    p.add_argument("--limite-doc", type=int, default=0, help="solo i primi N documenti (prova)")
    p.add_argument("--controllo", action="store_true", help="controllo di orientamento sul modello reale e esci")
    a = p.parse_args(argv)
    priorita = _priorita_processo()
    print(f"[shard {a.shard}/{a.n_shard}] priorita' processo (letta): {priorita}", flush=True)

    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.model import stato_deltanet as SD
    from ar.model.backbone import Backbone
    from ar.train import data as D
    from ar.train import hidden as H

    guardia_gpu("sonda3_stati")
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.da_copia(
        str(RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"), device="cuda", attn_impl="sdpa"
    )
    # il picco reale e' ~3 GiB, ma la memoria RISERVATA cresce per frammentazione (cache K/V che si allunga):
    # con piu' processi in parallelo si limita ciascuno, cosi' l'allocatore libera la cache invece di crescere
    torch.cuda.set_per_process_memory_fraction(min(0.9, 0.9 / max(1, a.n_shard)))
    if a.controllo:
        r = controllo_orientamento(bb, tok, "002677a923e46f67")
        print(json.dumps(r, indent=1))
        (OUT).mkdir(parents=True, exist_ok=True)
        (OUT / "controllo_orientamento_modello_reale.json").write_text(json.dumps(r, indent=1), "utf-8")
        return 0

    cart = OUT / "stati"
    cart.mkdir(parents=True, exist_ok=True)
    voci = elenco_documenti()
    if a.limite_doc:
        voci = voci[-a.limite_doc :]
    mie = voci[a.shard :: a.n_shard]
    print(f"[shard {a.shard}] documenti miei: {len(mie)} su {len(voci)}", flush=True)
    t_start = time.perf_counter()
    tok_fatti = 0
    for k, (d, insieme, n_man) in enumerate(mie):
        dest = cart / f"{d}.pt"
        if dest.is_file():
            continue
        hid = HIDDEN_TRAIN if insieme == "train" else HIDDEN_DEV
        testo = D.leggi_testo(d)
        ids, off = D.tokenizza_documento(tok, testo)
        off_disco = H.leggi_offsets(hid, d)
        if len(ids) != n_man or off.shape != off_disco.shape or not np.array_equal(off, off_disco):
            raise SystemExit(f"{d}: tokenizzazione diversa da quella della cache hidden ({len(ids)} vs {n_man})")
        stati, info = SD.stati_finali(bb, ids, blocco=a.blocco)
        if not torch.isfinite(stati).all():
            raise SystemExit(f"{d}: stato non finito")
        info.update({"doc_id": d, "insieme": insieme, "layers": list(SD.LAYER_DELTANET), "blocco": a.blocco})
        tmp = dest.with_name(dest.name + ".tmp")
        torch.save({"stati": stati, "info": info}, tmp)
        tmp.replace(dest)
        tok_fatti += n_man
        el = time.perf_counter() - t_start
        print(
            f"[shard {a.shard}] {k + 1}/{len(mie)} {d} {insieme} n={n_man} inizio={info['inizio']} "
            f"{info['secondi']}s ({n_man / max(info['secondi'], 1e-9):.0f} tok/s) | tot {tok_fatti / el:.0f} tok/s",
            flush=True,
        )
        torch.cuda.empty_cache()
    print(f"[shard {a.shard}] finito in {time.perf_counter() - t_start:.0f}s, token {tok_fatti}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
