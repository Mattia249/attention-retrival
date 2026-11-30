#!/usr/bin/env python
"""Tempo di ELABORAZIONE del corpus come in produzione: testo -> token -> backbone -> chiavi -> BM25.

Per ogni documento (nell'ordine dato, di default in ordine di doc_id), con
``torch.cuda.synchronize()`` prima di ogni lettura del cronometro:

1. tokenizzazione del testo estratto (``D.CacheDocumenti`` su cache vuota, offset inclusi);
2. forward del backbone Qwen3.5-0.8B troncato a L (copia in ``resources/troncati``) a finestre
   come in ``hidden_dev.py``: per ogni finestra si usa solo la zona nuova (``piano_finestre``);
3. ``head.keys`` (IndexerHead da checkpoint) sul GPU, in fp16, sulla sola zona nuova, a blocchi
   di 16384 token come ``E.calcola_keys``, senza passare dalla CPU;
4. copia su CPU e ``np.save`` atomico delle SOLE chiavi ``[N, 128]`` fp16 in ``chiavi/``.

Niente dump degli hidden a 1024 dimensioni e niente sha256. Dopo tutti i documenti: indice BM25
sui blocchi (``E.IndiceBM25`` su un ``CorpusDev`` minimo, senza hidden) e BM25 sui documenti
(``DocBM25`` di ``sistema_finale.py``).

Scrive in ``runs/2026-11-26-<nome>/``: ``tempi.json`` e ``chiavi/<doc_id>.keys.npy``.

Uso (GPU libera, nessun Strata, priorita' alta), per esempio:
    .venv\\Scripts\\python.exe -X utf8 scripts/elaborazione_produzione.py --nome elab-p2r1 --riscalda
    .venv\\Scripts\\python.exe -X utf8 scripts/elaborazione_produzione.py --nome prova --doc <doc_id>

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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

DOMANDE_DEV = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
COPIA_L12 = ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
CHECKPOINT_DEFAULT = ROOT / "runs" / "2026-11-25-indexer-32k" / "ultimo.pt"
FRAZIONE_MEMORIA = 0.9  # fail-fast: senza tetto WDDM riversa la VRAM in RAM e tutto rallenta
FINESTRA_RIPIEGO = 131072  # come hidden_dev.py: il massimo misurato con sdpa a L = 12
BLOCCO_CHIAVI = 16384  # come il default di E.calcola_keys
RISCALDAMENTO_TOKEN = 8192

NOTA = (
    "INCLUSO nei tempi: tokenizzazione del testo estratto (D.CacheDocumenti su cache vuota, senza "
    ".npz: lettura di text.txt, sha256 del testo che get calcola sempre internamente, offset, "
    "maschera dei token esclusi); forward del backbone a finestre (sdpa, bf16); head.keys su GPU "
    "in fp16 a blocchi di 16384 token, concatenati su GPU; copia su CPU e np.save atomico SOLO "
    "delle chiavi [N,128] fp16; indice BM25 sui blocchi (E.IndiceBM25 con E.pezzi_dei_blocchi su "
    "un CorpusDev minimo costruito dalla tokenizzazione di questo run: nessun hidden letto, ma si "
    "legge blocks.parquet); indice BM25 sui documenti (DocBM25 di sistema_finale.py: indicizza "
    "TUTTO data/extracted, non solo i documenti elaborati, quindi il suo token/s non e' "
    "confrontabile con token_corpus). "
    "ESCLUSO: estrazione PDF -> testo (comune a tutti i metodi); caricamento di tokenizer, "
    "backbone e head; riscaldamento (se richiesto); confronto con gli hidden (fatto dopo i "
    "tempi); tempo dei tentativi OOM falliti (in oom_sprecato_s, fuori dai totali); documenti "
    "falliti anche a finestra di ripiego (fuori dai totali e dal corpus BM25); dump degli hidden "
    "a 1024 dimensioni; sha256 degli output. "
    "Tempi a muro, con torch.cuda.synchronize() prima di ogni lettura del cronometro. "
    "memoria_video_mib e' il picco allocato (include i pesi: vedi memoria_pesi_mib). "
    "Confronto con gli hidden: errore massimo relativo = max|a-b| / max|riferimento| per documento."
)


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


def doc_id_dev(domande: Path) -> list[str]:
    visti: dict[str, None] = {}
    for riga in domande.read_text("utf-8").splitlines():
        if riga.strip():
            visti.setdefault(json.loads(riga)["doc_id"], None)
    return sorted(visti)


def processi_strata() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


def _sync() -> None:
    """Attende il GPU (``torch.cuda.synchronize``)."""
    import torch

    torch.cuda.synchronize()


def _ora() -> float:
    """Istante del cronometro, dopo aver atteso il GPU."""
    _sync()
    return time.perf_counter()


def chiavi_documento(bb, head, dt, ids: np.ndarray, finestra: int, sovrapposizione: int, t: dict):
    """Chiavi fp16 ``[N, d_I]`` (GPU) dei token ``ids``, a finestre come ``hidden_dev.py``.

    Per ogni finestra: ``bb.encode`` sull'intera finestra, poi ``head.keys`` sulla sola zona nuova
    ``[tieni, fine)`` a blocchi di ``BLOCCO_CHIAVI``. ``t`` accumula i secondi di ``backbone`` e
    di ``chiavi`` e si aggiorna anche se una finestra va in OOM.
    """
    import torch

    from ar.train.hidden import piano_finestre

    n = len(ids)
    piano = piano_finestre(n, finestra, sovrapposizione)
    out = torch.empty((n, head.dim), dtype=torch.float16, device="cuda")
    with torch.no_grad():
        for inizio, fine, tieni in piano:
            t0 = _ora()
            try:
                x = torch.from_numpy(ids[inizio:fine].astype(np.int64)).unsqueeze(0).cuda()
                h = bb.encode(x)[0]
            finally:
                t["backbone"] += _ora() - t0
            t1 = _ora()
            zona = h[tieni - inizio :]
            for i in range(0, zona.shape[0], BLOCCO_CHIAVI):
                k = head.keys(zona[i : i + BLOCCO_CHIAVI].to(dt)).to(torch.float16)
                out[tieni + i : tieni + i + k.shape[0]] = k
            t["chiavi"] += _ora() - t1
            del x, h, zona
            # Backbone.encode restituisce una vista di _catturato["h"] (tutta la finestra, hook sulla
            # norma finale): senza svuotarlo la finestra precedente resta allocata nel picco
            bb._catturato.pop("h", None)
    return out, len(piano)


def chiavi_con_ripiego(bb, head, dt, ids: np.ndarray, finestra: int, sovrapposizione: int) -> dict:
    """Chiavi a ``finestra``; se va in OOM e il documento supera ``FINESTRA_RIPIEGO``, si rifa'
    a quella finestra (come ``hidden_dev.py``). Il tempo dei tentativi falliti va in ``sprecato_s``.

    Restituisce ``chiavi`` (None se fallito), ``n_finestre``, ``finestra_usata``, ``ripiego``,
    ``t`` (secondi del tentativo riuscito), ``sprecato_s`` ed ``errore``.
    """
    import torch

    t: dict[str, float] = {"backbone": 0.0, "chiavi": 0.0}
    try:
        chiavi, n_fin = chiavi_documento(bb, head, dt, ids, finestra, sovrapposizione, t)
        return {
            "chiavi": chiavi,
            "n_finestre": n_fin,
            "finestra_usata": finestra,
            "ripiego": False,
            "t": t,
            "sprecato_s": 0.0,
            "errore": None,
        }
    except torch.OutOfMemoryError as e:
        errore = f"OOM a {finestra}: {str(e)[:120]}"
    # fuori dall'except: il traceback del tentativo (e i suoi tensori GPU) e' gia' liberato
    sprecato = t["backbone"] + t["chiavi"]
    bb._catturato.pop("h", None)
    torch.cuda.empty_cache()
    if len(ids) <= FINESTRA_RIPIEGO or finestra <= FINESTRA_RIPIEGO:
        return {
            "chiavi": None,
            "n_finestre": 0,
            "finestra_usata": finestra,
            "ripiego": False,
            "t": t,
            "sprecato_s": sprecato,
            "errore": errore,
        }
    t2: dict[str, float] = {"backbone": 0.0, "chiavi": 0.0}
    try:
        chiavi, n_fin = chiavi_documento(bb, head, dt, ids, FINESTRA_RIPIEGO, sovrapposizione, t2)
    except torch.OutOfMemoryError as e:
        bb._catturato.pop("h", None)
        torch.cuda.empty_cache()
        return {
            "chiavi": None,
            "n_finestre": 0,
            "finestra_usata": FINESTRA_RIPIEGO,
            "ripiego": True,
            "t": t2,
            "sprecato_s": sprecato + t2["backbone"] + t2["chiavi"],
            "errore": f"{errore}; OOM anche a {FINESTRA_RIPIEGO}: {str(e)[:120]}",
        }
    return {
        "chiavi": chiavi,
        "n_finestre": n_fin,
        "finestra_usata": FINESTRA_RIPIEGO,
        "ripiego": True,
        "t": t2,
        "sprecato_s": sprecato,
        "errore": None,
    }


def confronta_chiavi(hidden_dir: Path, head, d: str, n: int, testo: str, file_chiavi: Path) -> dict:
    """Chiavi salvate contro ``E.calcola_keys`` sugli hidden su disco (stesso percorso di eval_rapida).

    Prima controlla che il manifest degli hidden abbia lo stesso testo e lo stesso numero di token.
    Errore massimo relativo = max|a - b| / max|riferimento|: l'errore elemento per elemento
    esploderebbe dove il riferimento vale ~0.
    """
    import torch

    from ar.train import data as D
    from ar.train import eval_rapida as E
    from ar.train import hidden as H

    voce = H.leggi_manifest(hidden_dir).get("documenti", {}).get(d)
    if voce is None or not (hidden_dir / f"{d}.npy").is_file():
        return {"stato": "non confrontabile: hidden assenti dal manifest"}
    if voce["sha256_testo"] != D.sha256_testo(testo) or voce["n_token"] != n:
        return {"stato": "non confrontabile: testo o n_token diversi dal manifest"}
    if n == 0:
        return {"stato": "documento vuoto"}
    corpus = E.CorpusDev(
        hidden_dir, [d], np.array([0, 0], dtype=np.int64), [], np.zeros(0, dtype=bool), {}
    )
    with torch.no_grad():
        rif = E.calcola_keys(head, corpus, "cuda").float()
    prod = torch.from_numpy(np.load(file_chiavi)).to("cuda").float()
    if prod.shape != rif.shape:
        return {"stato": f"forma diversa: {tuple(prod.shape)} contro {tuple(rif.shape)}"}
    diff = (prod - rif).abs()
    max_ass = float(diff.max())
    max_rif = float(rif.abs().max())
    return {
        "stato": "ok",
        "n_token": n,
        "finestra_manifest": voce.get("finestra_usata"),
        "errore_max_assoluto": max_ass,
        "errore_max_relativo": max_ass / max(max_rif, 1e-12),
        "frazione_identici": float((prod == rif).float().mean()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nome", required=True, help="runs/2026-11-26-<nome>/")
    p.add_argument("--domande", default=str(DOMANDE_DEV), help="jsonl: solo per l'elenco dei doc_id")
    p.add_argument("--doc", nargs="*", help="solo questi doc_id")
    p.add_argument("--finestra", type=int, default=None, help="default long_doc_window (config)")
    p.add_argument("--sovrapposizione", type=int, default=None, help="default long_doc_overlap")
    p.add_argument("--checkpoint", default=str(CHECKPOINT_DEFAULT))
    p.add_argument("--copia", default=str(COPIA_L12), help="copia troncata del backbone")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--out-chiavi", default=None, help="default runs/2026-11-26-<nome>/chiavi")
    p.add_argument("--riscalda", action="store_true", help="un forward scartato su 8192 token casuali")
    p.add_argument("--confronta-hidden-dir", default=None, help="hidden su disco da confrontare")
    a = p.parse_args(argv)

    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print("ATTENZIONE: tempi a priorita' normale. PRIORITA' LETTA: " + priorita.upper(), flush=True)

    import pyarrow.parquet  # noqa: F401  (import fuori dal cronometro: lo usa pezzi_dei_blocchi)
    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.eval import difficolta  # noqa: F401  (import fuori dal cronometro: lo usa IndiceBM25)
    from ar.gpu_guard import rifiuta_se_strata
    from ar.indexer.head import IndexerHead
    from ar.model.backbone import Backbone
    from ar.train import data as D
    from ar.train import eval_rapida as E
    from ar.train import hidden as H
    from sistema_finale import DocBM25

    trovati = processi_strata()
    if trovati:
        print("Strata/llama-server in esecuzione: nessun job GPU.\n" + "\n".join(trovati))
        return 3
    rifiuta_se_strata("elaborazione_produzione.py")

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    finestra = a.finestra or bcfg.long_doc_window
    sovr = a.sovrapposizione if a.sovrapposizione is not None else bcfg.long_doc_overlap
    docs = a.doc or doc_id_dev(Path(a.domande))
    out = ROOT / "runs" / f"2026-11-26-{a.nome}"
    out_chiavi = Path(a.out_chiavi) if a.out_chiavi else out / "chiavi"
    out_chiavi.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    torch.cuda.set_per_process_memory_fraction(FRAZIONE_MEMORIA)
    bb = Backbone.da_copia(a.copia, device="cuda", attn_impl=a.attn)
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != a.attn:
        print(f"ATTENZIONE: attn_implementation={impl}, richiesta {a.attn}", file=sys.stderr)
        return 4
    head = IndexerHead.from_config(cfg).to("cuda")
    st = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    pesi_mib = round(torch.cuda.memory_allocated() / 2**20)
    print(
        f"backbone L={bb.L} attn={impl}, head caricata ({dt}), finestra {finestra}, "
        f"sovrapposizione {sovr}, {len(docs)} documenti",
        flush=True,
    )

    if a.riscalda:
        tok("riscaldamento", add_special_tokens=False)
        with torch.no_grad():
            x = torch.randint(
                0, bb.embed_tokens.num_embeddings, (1, RISCALDAMENTO_TOKEN), device="cuda"
            )
            head.keys(bb.encode(x)[0].to(dt))  # scartato: scalda backbone e head
        bb._catturato.pop("h", None)
        _sync()
        print("riscaldamento fatto (non cronometrato)", flush=True)

    # ---- elaborazione per documento --------------------------------------------------------------
    documenti: list[dict] = []
    falliti: dict[str, dict] = {}
    ok: list[str] = []
    offsets: list[np.ndarray] = []
    esclusi: list[np.ndarray] = []
    limiti: list[int] = [0]
    T = {"tokenizzazione": 0.0, "backbone": 0.0, "chiavi_head": 0.0, "scrittura_chiavi": 0.0}
    oom_sprecato = 0.0
    picco_globale = 0
    picco_riservato = 0
    t_inizio = _ora()
    for d in docs:
        t_doc = _ora()
        # tokenizzazione: cache nuova e vuota (nessun cache_dir, quindi nessun .npz)
        t0 = _ora()
        doc = D.CacheDocumenti(tok).get(d)
        t_tok = _ora() - t0
        n = len(doc.ids)

        torch.cuda.reset_peak_memory_stats()
        r = chiavi_con_ripiego(bb, head, dt, doc.ids, finestra, sovr)
        picco_doc = torch.cuda.max_memory_allocated()
        picco_globale = max(picco_globale, picco_doc)
        picco_riservato = max(picco_riservato, torch.cuda.max_memory_reserved())
        oom_sprecato += r["sprecato_s"]
        if r["chiavi"] is None:
            falliti[d] = {"n_token": n, "errore": r["errore"]}
            print(f"  {d}: FALLITO ({n} token): {r['errore']}", flush=True)
            continue
        if r["ripiego"]:
            print(f"  {d}: OOM a {finestra}, ripiego a {FINESTRA_RIPIEGO}", flush=True)

        chiavi = r["chiavi"]
        t0 = _ora()
        arr = chiavi.cpu().numpy()
        if arr.shape != (n, head.dim) or arr.dtype != np.float16:
            raise RuntimeError(f"{d}: chiavi {arr.shape} {arr.dtype}, attese ({n}, {head.dim}) float16")
        file_chiavi = out_chiavi / f"{d}.keys.npy"
        H.scrivi_npy_atomico(file_chiavi, arr)
        t_scr = _ora() - t0
        byte_chiavi = file_chiavi.stat().st_size

        t_bb = r["t"]["backbone"]
        t_chi = r["t"]["chiavi"]
        T["tokenizzazione"] += t_tok
        T["backbone"] += t_bb
        T["chiavi_head"] += t_chi
        T["scrittura_chiavi"] += t_scr
        rec = {
            "doc_id": d,
            "n_token": n,
            "n_caratteri": doc.n_caratteri,
            "n_finestre": r["n_finestre"],
            "finestra_usata": r["finestra_usata"],
            "ripiego_oom": r["ripiego"],
            "t_tokenizzazione_s": round(t_tok, 4),
            "t_backbone_s": round(t_bb, 4),
            "t_chiavi_head_s": round(t_chi, 4),
            "t_scrittura_chiavi_s": round(t_scr, 4),
            "t_totale_s": round(t_tok + t_bb + t_chi + t_scr, 4),
            "t_muro_s": round(_ora() - t_doc, 4),
            "sprecato_oom_s": round(r["sprecato_s"], 4),
            "picco_MiB": round(picco_doc / 2**20),
            "byte_chiavi": byte_chiavi,
        }
        documenti.append(rec)
        ok.append(d)
        offsets.append(doc.offsets)
        esclusi.append(doc.esclusi)
        limiti.append(limiti[-1] + n)
        print(
            f"  {d}: {n} token, {r['n_finestre']} finestre, tok {t_tok:.2f} s, "
            f"backbone {t_bb:.2f} s, chiavi {t_chi:.3f} s, scrittura {t_scr:.3f} s, "
            f"picco {rec['picco_MiB']} MiB",
            flush=True,
        )
        del chiavi, arr, doc, r

    if not ok:
        print("nessun documento elaborato", flush=True)
        return 1

    # ---- indici BM25 sul corpus elaborato -------------------------------------------------------
    testi = {d: D.leggi_testo(d) for d in ok}  # letti fuori dal cronometro (la tokenizzazione li legge)
    corpus = E.CorpusDev(
        out_chiavi,
        ok,
        np.asarray(limiti, dtype=np.int64),
        offsets,
        np.concatenate(esclusi) if esclusi else np.zeros(0, dtype=bool),
        testi,
    )
    t0 = _ora()
    indice = E.IndiceBM25(corpus, E.pezzi_dei_blocchi(corpus))
    t_bm_blocchi = _ora() - t0
    t0 = _ora()
    bmdoc = DocBM25(ROOT / "data" / "extracted")
    t_bm_documenti = _ora() - t0
    muro = _ora() - t_inizio

    n_tok = limiti[-1]
    elab = {
        "tokenizzazione": round(T["tokenizzazione"], 3),
        "backbone": round(T["backbone"], 3),
        "chiavi_head": round(T["chiavi_head"], 3),
        "scrittura_chiavi": round(T["scrittura_chiavi"], 3),
        "indice_bm25_blocchi": round(t_bm_blocchi, 3),
        "indice_bm25_documenti": round(t_bm_documenti, 3),
    }
    elab["TOTALE"] = round(sum(elab.values()), 3)
    token_s = {k: (round(n_tok / v, 1) if v > 0 else None) for k, v in elab.items()}

    # ---- confronto con gli hidden (dopo tutti i tempi) ------------------------------------------
    confronto = None
    if a.confronta_hidden_dir:
        hid = Path(a.confronta_hidden_dir)
        confronto = {}
        for rec in documenti:
            d = rec["doc_id"]
            confronto[d] = confronta_chiavi(
                hid, head, d, rec["n_token"], testi[d], out_chiavi / f"{d}.keys.npy"
            )
        riusciti = [v for v in confronto.values() if v.get("stato") == "ok"]
        riepilogo = {
            "n_confrontati": len(riusciti),
            "n_non_confrontabili": len(confronto) - len(riusciti),
            "errore_max_assoluto": max((v["errore_max_assoluto"] for v in riusciti), default=None),
            "errore_max_relativo": max((v["errore_max_relativo"] for v in riusciti), default=None),
        }
        print("confronto con gli hidden:", riepilogo, flush=True)

    tempi = {
        "priorita_processo": priorita,
        "token_corpus": n_tok,
        "n_documenti": len(ok),
        "n_documenti_falliti": len(falliti),
        "falliti": falliti,
        "finestra": finestra,
        "sovrapposizione": sovr,
        "finestra_ripiego": FINESTRA_RIPIEGO,
        "n_documenti_ripiego_oom": sum(1 for r in documenti if r["ripiego_oom"]),
        "riscaldamento": a.riscalda,
        "elaborazione_s": elab,
        "token_s": token_s,
        "muro_elaborazione_s": round(muro, 3),
        "oom_sprecato_s": round(oom_sprecato, 3),
        "memoria_video_mib": round(picco_globale / 2**20),
        "memoria_riservata_mib": round(picco_riservato / 2**20),
        "memoria_pesi_mib": pesi_mib,
        "dimensione_chiavi_GiB": round(sum(r["byte_chiavi"] for r in documenti) / 2**30, 4),
        "n_documenti_bm25": len(bmdoc.docs),
        "n_pezzi_blocchi": len(indice.pezzi),
        "documenti": documenti,
        "nota": NOTA,
    }
    if confronto is not None:
        tempi["confronto_hidden"] = {"per_documento": confronto, "riepilogo": riepilogo}
    out.mkdir(parents=True, exist_ok=True)
    (out / "tempi.json").write_text(json.dumps(tempi, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(elab, ensure_ascii=False, indent=1), flush=True)
    print(f"token {n_tok}, documenti {len(ok)}, falliti {len(falliti)}", flush=True)
    print("record:", out)
    return 1 if falliti else 0


if __name__ == "__main__":
    raise SystemExit(main())
