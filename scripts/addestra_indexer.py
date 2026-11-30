#!/usr/bin/env python
"""Addestra l'IndexerHead (M3-S10-T3/T4/T5): backbone congelato a L = 12, solo InfoNCE (lambda_kl = 0).

Prima di caricare il backbone: disgiunzione train/dev/test (documents.csv, gruppi) sui dati reali,
nessuna Strata/llama-server, GPU libera. Poi ``ar.train.loop.train``: riepilogo a fine run
(domande, contesti, token, VRAM di picco, esempi/s) e record in ``runs/<data>-<nome>/``.

Accettazione M3-S10-T3 (1 epoca su 1.000 domande)::

    python scripts/addestra_indexer.py --nome smoke-1000 --epoche 1 --max-domande 1000 --eval-ogni 0 --senza-eval

Training completo (3 epoche, valutazione rapida ogni 200 passi se i 51 hidden dev esistono)::

    python scripts/addestra_indexer.py --nome indexer-p3l2 --eval-ogni 200

Training v2 (contesti dalla cache degli hidden train, dev1 con hidden w32k, plateau su N = 3).
I path train v2 vanno scelti a mano: il run completo ``train-p4t-luna-full-puntuale`` non ha
ancora il jsonl, e i ``pil-*`` sono esclusi (docs/09, decisione 8)::

    python scripts/addestra_indexer.py --nome v2-dev1 \\
        --domande-v2 data/synth-v2/train-p4t-luna-full-puntuale/<file>.jsonl \\
        --valide-train data/synth-v2/train-p4-valida-<run>/valide.jsonl \\
        --basi data/synth-v2/basi.json --regimi-basi tipica difficile --frazione-alt 0.3333 \\
        --tok-cross --hidden-train data/hidden/train-L12-w32k \\
        --dev data/synth-v2/dev-p4-luna-dev1/dev1-valide-singolo-salto.jsonl \\
        --hidden-dev data/hidden/qwen3.5-0.8b-L12-w32k \\
        --cache-domande-dev data/hidden/domande-p4-dev1.pt \\
        --eval-ogni 200 --stop-plateau 3 --plateau-delta 0.5 --metrica-eval A

(``--metrica-eval A``: migliore.pt e plateau si decidono sul blocco A, il blocco B e' il riporto;
``totale``, ``B`` o ``media`` sono le alternative.)

Solo i controlli CPU (disgiunzione + statistiche del dataset, nessuna GPU, nessun backbone)::

    python scripts/addestra_indexer.py --solo-controlli

Ripresa: ``--riprendi runs/<data>-<nome>`` (o il file ``ultimo.pt``); si scrive nella stessa cartella.
Lancio in primo piano o staccato (``scripts/avvia_staccato.ps1``) a scelta di chi lo chiama.

Tutti i flag nuovi hanno default uguale al comportamento precedente (nessun flag = run identico).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

DOMANDE_DEV = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
COPIA_L12 = ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
HIDDEN_DIR = ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12"
FRAZIONE_MEMORIA = (
    0.9  # senza tetto WDDM riversa la VRAM in RAM: "niente OOM" non vorrebbe dire nulla
)
REGIMI_BASI = ("tipica", "difficile")  # "grande" (tutto lo split) esclusa: rende tutto vicino
METRICHE_EVAL = ("totale", "A", "B", "media")


def processi_strata() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nome", default="indexer-p3l2", help="runs/<data>-<nome>/")
    p.add_argument(
        "--domande", nargs="*", default=None, help="jsonl di training (default: blocchi p3l2)"
    )
    p.add_argument(
        "--dev", default=str(DOMANDE_DEV), help="domande dev (disgiunzione e valutazione)"
    )
    p.add_argument(
        "--max-contesti", type=int, default=None, help="contesti per epoca (ordine mescolato)"
    )
    p.add_argument(
        "--max-domande", type=int, default=None, help="sottoinsieme FISSO: prime N domande"
    )
    p.add_argument("--epoche", type=int, default=None, help="default cfg.train.epochs")
    p.add_argument("--batch-contesti", type=int, default=4)
    p.add_argument("--tau", type=float, default=1.0, help="temperatura InfoNCE (provvisoria)")
    p.add_argument("--lr", type=float, default=None, help="default cfg.train.lr")
    p.add_argument("--lambda-tok", type=float, default=1.0, help="CE listwise sui token (0 = spenta)")
    p.add_argument("--tau-tok", type=float, default=0.2)
    p.add_argument("--token-contesto", type=int, default=None, help="lunghezza del ritaglio (default cfg: 8192)")
    p.add_argument("--tok-cross", action="store_true", help="CE listwise con gli altri contesti del batch al denominatore")
    p.add_argument("--cross-topk", type=int, default=1, help="picchi negativi per ogni altro contesto del batch")
    p.add_argument(
        "--lambda-kl", type=float, default=0.0, help="0 = solo InfoNCE (nessuna etichetta)"
    )
    p.add_argument("--checkpoint-ogni", type=int, default=200)
    p.add_argument("--eval-ogni", type=int, default=200, help="0 = solo alla fine")
    p.add_argument("--senza-eval", action="store_true", help="nessuna valutazione rapida")
    p.add_argument("--max-passi", type=int, default=None, help="ferma dopo N passi (prove)")
    p.add_argument("--riprendi", default=None, help="ultimo.pt o cartella del run")
    p.add_argument(
        "--init-head",
        default=None,
        help="checkpoint da cui copiare SOLO i pesi della head (avvio a caldo: ottimizzatore, passo e "
        "scheduler ripartono da zero); incompatibile con --riprendi",
    )
    p.add_argument("--copia", default=str(COPIA_L12), help="copia troncata del backbone")
    p.add_argument(
        "--hidden-dev",
        "--hidden-dir",
        dest="hidden_dev",
        default=str(HIDDEN_DIR),
        help="cartella hidden della valutazione rapida (dev); --hidden-dir e' l'alias storico",
    )
    p.add_argument(
        "--cache-domande-dev",
        default=None,
        help="cache torch delle domande dev (default: <hidden-dev>/domande.pt)",
    )
    p.add_argument(
        "--hidden-train",
        default=None,
        help="cache degli hidden dei contesti train (es. data/hidden/train-L12-w32k): il backbone "
        "non ricalcola i contesti; resta per le domande",
    )
    p.add_argument(
        "--domande-v2",
        nargs="+",
        default=None,
        help="jsonl v2 di train (p4t); insieme ai due blocchi p3 in quota (--riuso-p3-quota)",
    )
    p.add_argument(
        "--valide-train",
        default=None,
        help="jsonl di validazione di qualita' (valida_v2) per qid: filtra le domande v2",
    )
    p.add_argument(
        "--riuso-p3-quota",
        type=float,
        default=0.15,
        help="quota delle domande p3 vecchie nel train v2 (con --domande-v2)",
    )
    p.add_argument(
        "--basi", default=None, help="data/synth-v2/basi.json: batch con documenti della stessa base"
    )
    p.add_argument(
        "--regimi-basi",
        nargs="+",
        default=None,
        choices=REGIMI_BASI,
        help="regimi delle basi da usare (default: tutti)",
    )
    p.add_argument(
        "--frazione-alt",
        type=float,
        default=0.0,
        help="probabilita' di usare la domanda tradotta (question_alt) come query",
    )
    p.add_argument(
        "--includi-multihop", action="store_true", help="includi le domande multihop2 (default: no)"
    )
    p.add_argument(
        "--stop-plateau",
        type=int,
        default=0,
        help="N: stop se l'ultima valutazione non supera di --plateau-delta punti il migliore delle "
        "N precedenti (0 = regola spenta)",
    )
    p.add_argument(
        "--plateau-delta", type=float, default=0.5, help="punti percentuali di recall@2K"
    )
    p.add_argument(
        "--metrica-eval",
        default="totale",
        choices=METRICHE_EVAL,
        help="metrica di plateau e migliore.pt: totale, blocco A, blocco B o media dei blocchi",
    )
    p.add_argument("--attn", default="sdpa")
    p.add_argument(
        "--no-checkpoint-gradiente", action="store_true", help="senza torch.utils.checkpoint"
    )
    p.add_argument("--solo-controlli", action="store_true", help="CPU: disgiunzione + statistiche")
    p.add_argument(
        "--ignora-gpu-occupata", action="store_true", help="non rifiutare se la GPU e' in uso"
    )
    return p


def _kw_nuovi(a, basi) -> dict:
    """Argomenti di ``make_dataset`` introdotti dal v2: solo quelli diversi dal default."""
    kw: dict = {}
    if a.frazione_alt:
        kw["frazione_alt"] = a.frazione_alt
    if basi is not None:
        kw["basi"] = basi
    if a.includi_multihop:
        kw["includi_multihop"] = True
    return kw


def carica_dati(cfg, a):
    """Dataset di training dopo il controllo di disgiunzione train/dev/test sui dati reali.

    Ritorna ``(dataset, domande_dev, statistiche)``; le statistiche (vuote senza flag v2) vanno in
    ``meta.json``. Senza flag v2 il dataset si costruisce come prima (``make_dataset`` senza
    argomenti nuovi, salvo quelli passati esplicitamente).
    """
    from ar.train import data as D

    if a.domande_v2:
        return carica_dati_v2(cfg, a, D)
    base = D.percorsi_train_default()
    percorsi = [Path(x) for x in a.domande] if a.domande else [x for x in base if x.is_file()]
    mancanti = [x for x in (a.domande or base) if not Path(x).is_file()]
    if mancanti:
        print(f"[dati] file di domande mancanti (ignorati): {[str(m) for m in mancanti]}")
    if not percorsi:
        raise SystemExit("nessun file di domande di training")
    ds_tutto = D.carica_domande(percorsi, "train")
    dev = D.leggi_jsonl(a.dev)
    split = D.split_dei_documenti()
    test = [{"doc_id": d} for d, s in split.items() if s == "test"]
    insiemi = D.verifica_disgiunzione({"train": ds_tutto, "dev": dev, "test": test})
    print(
        f"[dati] disgiunzione OK: {len(insiemi['train'])} documenti train, "
        f"{len(insiemi['dev'])} dev, {len(insiemi['test'])} test; {len(ds_tutto)} domande train"
    )
    basi = D.carica_basi(a.basi, split="train", regimi=a.regimi_basi) if a.basi else None
    kw = _kw_nuovi(a, basi)
    ds = D.make_dataset(
        cfg,
        percorsi=percorsi,
        limite_domande=a.max_domande,
        token_contesto=a.token_contesto,
        **kw,
    )
    stat = {}
    if basi is not None:
        stat["basi"] = {"file": str(a.basi), "regimi": a.regimi_basi, "n_basi": len(basi)}
        stat["quota_stessa_base_batch"] = D.quota_stessa_base(
            ds.batches(0, a.batch_contesti), basi
        )
    return ds, dev, stat


def carica_dati_v2(cfg, a, D):
    """Train v2: domande v2 + p3 in quota, duplicati in base filtrati, batch dalla stessa base.

    Le domande filtrate entrano in ``make_dataset(domande=...)``. La disgiunzione train/dev/test
    si controlla sulle domande che si addestrano davvero (v2 + p3, dopo i filtri).
    """
    percorsi_v2 = [Path(x) for x in a.domande_v2]
    mancanti = [str(x) for x in percorsi_v2 if not x.is_file()]
    if mancanti:
        raise SystemExit(f"file di --domande-v2 mancanti: {mancanti}")
    dev = D.leggi_jsonl(a.dev)
    domande, st_v2 = D.leggi_domande_v2(
        percorsi_v2,
        valide=a.valide_train,  # percorso del jsonl di valida_v2 (o None: nessun filtro)
        percorsi_p3=D.percorsi_train_default(),
        quota_p3=a.riuso_p3_quota,
        seed=cfg.train.seed,
    )
    stat: dict = {
        "domande_v2": st_v2,
        "riuso_p3_quota": a.riuso_p3_quota,
        "valide_train": str(a.valide_train) if a.valide_train else None,
        "frazione_alt": a.frazione_alt,
        "includi_multihop": a.includi_multihop,
    }
    basi = None
    if a.basi:
        basi = D.carica_basi(a.basi, split="train", regimi=a.regimi_basi)
        domande, st_dup = D.filtra_duplicati_in_base(domande, basi, estrazioni=None)
        stat["duplicati_in_base"] = st_dup
        stat["basi"] = {"file": str(a.basi), "regimi": a.regimi_basi, "n_basi": len(basi)}
    stat["domande_train"] = len(domande)
    split = D.split_dei_documenti()
    test = [{"doc_id": d} for d, s in split.items() if s == "test"]
    insiemi = D.verifica_disgiunzione({"train": domande, "dev": dev, "test": test})
    print(
        f"[dati] v2 disgiunzione OK: {len(insiemi['train'])} documenti train, "
        f"{len(domande)} domande di training (v2 + p3 in quota)"
    )
    ds = D.make_dataset(
        cfg,
        domande=domande,
        limite_domande=a.max_domande,
        token_contesto=a.token_contesto,
        **_kw_nuovi(a, basi),
    )
    if basi is not None:
        stat["quota_stessa_base_batch"] = D.quota_stessa_base(
            ds.batches(0, a.batch_contesti), basi
        )
    print("[dati] v2 statistiche:", json.dumps(stat, ensure_ascii=False, default=str))
    return ds, dev, stat


def _stampa_con_barra():
    """Barra di avanzamento (tqdm) con le righe di log sopra: ``(stampa, chiudi)``.

    Le righe ``[train] passo i/N ...`` aggiornano la barra (loss, acc, esempi/s, ETA) e se ne
    stampa una ogni 10 passi; tutte le altre righe (eval, checkpoint, avvisi) passano intere.
    """
    import re

    from tqdm import tqdm

    riga = re.compile(r"\[train\] passo (\d+)/(\d+) loss ([-\d.e]+) acc ([-\d.e]+) .*? ([\d.]+) es/s")
    barra: dict = {"b": None}

    def stampa(testo: str) -> None:
        m = riga.search(testo)
        if not m:
            tqdm.write(testo)
            return
        passo, totale = int(m[1]), int(m[2])
        if barra["b"] is None:
            barra["b"] = tqdm(total=totale, initial=passo - 1, unit="passo", dynamic_ncols=True)
        b = barra["b"]
        b.update(passo - b.n)
        b.set_postfix(loss=f"{float(m[3]):.3f}", acc=f"{float(m[4]):.2f}", es_s=m[5])
        if passo % 10 == 0:
            tqdm.write(testo)

    def chiudi() -> None:
        if barra["b"] is not None:
            barra["b"].close()

    return stampa, chiudi


def main(argv: list[str] | None = None) -> int:
    p = parser()
    a = p.parse_args(argv)
    if a.stop_plateau and (a.senza_eval or a.eval_ogni <= 0):
        p.error("--stop-plateau richiede le valutazioni in training: niente --senza-eval, --eval-ogni > 0")

    import ar

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    ds, dev, stat_v2 = carica_dati(cfg, a)
    st = ds.statistiche(0)
    print("[dati] statistiche epoca 0:", json.dumps(st, ensure_ascii=False))
    if a.solo_controlli:
        return 0

    from ar.gpu_guard import memoria_gpu_usata_mib, rifiuta_se_strata

    trovati = processi_strata()
    if trovati:
        print("Strata/llama-server in esecuzione: nessun job GPU.\n" + "\n".join(trovati))
        return 3
    rifiuta_se_strata("addestra_indexer.py")
    usata = memoria_gpu_usata_mib()
    if usata is not None and usata > 4096 and not a.ignora_gpu_occupata:
        print(f"GPU in uso da un altro job ({usata} MiB): non parto (--ignora-gpu-occupata).")
        return 4

    import torch

    from ar.indexer.head import IndexerHead
    from ar.model.backbone import Backbone
    from ar.train import eval_rapida as E
    from ar.train import loop as LP

    torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)
    torch.manual_seed(cfg.train.seed)
    bb = Backbone.da_copia(a.copia, device="cuda", attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"ATTENZIONE: attn_implementation={impl}, richiesta {a.attn}", file=sys.stderr)
        return 5
    head = IndexerHead.from_config(cfg).to("cuda")
    if a.init_head:
        if a.riprendi:
            raise SystemExit("--init-head e --riprendi sono incompatibili")
        import torch as _torch

        _ck = _torch.load(a.init_head, map_location="cuda", weights_only=False)
        head.load_state_dict(_ck.get("head", _ck))
        print(f"[modello] pesi della head da {a.init_head} (avvio a caldo)")
    n_par = sum(p.numel() for p in head.parameters())
    print(f"[modello] backbone L={bb.L} attn={impl}; head {n_par:,} parametri")

    valutazione = None
    if not a.senza_eval:
        ev = LP.ValutazioneRapida(a.hidden_dev, dev, {}, tokenizer=ds.tokenizer)
        ok, perche = ev.disponibile()
        if ok:
            cache = (
                Path(a.cache_domande_dev)
                if a.cache_domande_dev
                else Path(a.hidden_dev) / "domande.pt"
            )
            ev.hidden_domande = E.domande_in_cache(cache, dev) or E.codifica_domande_dev(
                bb, ds.tokenizer, dev, cache=cache
            )
            print(f"[eval] domande dev: {len(ev.hidden_domande)} da {cache}")
            valutazione = ev
        else:
            print(f"[eval] valutazione rapida saltata: {perche}")

    op = LP.OpzioniTrain(
        epoche=a.epoche,
        batch_contesti=a.batch_contesti,
        max_contesti=a.max_contesti,
        max_passi=a.max_passi,
        lr=a.lr,
        tau=a.tau,
        lambda_kl=a.lambda_kl,
        lambda_tok=a.lambda_tok,
        tau_tok=a.tau_tok,
        tok_cross=a.tok_cross,
        n_cross_topk=a.cross_topk,
        checkpoint_ogni=a.checkpoint_ogni,
        eval_ogni=a.eval_ogni,
        checkpoint_gradiente=not a.no_checkpoint_gradiente,
        hidden_train_dir=a.hidden_train,
        stop_plateau=a.stop_plateau,
        plateau_delta=a.plateau_delta,
        metrica_eval=a.metrica_eval,
    )
    stampa, chiudi_barra = _stampa_con_barra()
    try:
        ris = LP.train(
            cfg,
            ds,
            head,
            backbone=bb,
            opzioni=op,
            nome=a.nome,
            riprendi=a.riprendi,
            valutazione=valutazione,
            stampa=stampa,
            meta_extra=stat_v2 or None,
        )
    finally:
        chiudi_barra()
    print("\n== riepilogo ==")
    print(
        json.dumps(
            {
                "cartella": str(ris.cartella),
                "passi": ris.passi,
                "epoca_raggiunta": ris.epoca,
                "motivo_stop": ris.motivo_stop,
                "domande": ris.n_domande,
                "contesti": ris.n_contesti,
                "token_contesto": ris.n_token,
                "secondi": round(ris.secondi, 1),
                "esempi_per_s": round(ris.esempi_s, 2),
                "vram_picco_mib": round(ris.vram_picco_mib) if ris.vram_picco_mib else None,
                "loss_finale": ris.loss_finale,
                "passi_saltati": ris.n_saltati,
                "ultimo_checkpoint": str(ris.ultimo_checkpoint),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
