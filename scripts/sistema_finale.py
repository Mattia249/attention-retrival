"""Sistema finale (head + prior di documento BM25 + BM25 a blocchi, RRF) sul dev: qualita' e tempi.

Scrive in ``runs/2026-11-26-<nome>/``:
  per_question.jsonl  una riga per domanda, sistema ``rrf_prior`` (e ``head_prior``), stesso formato di
                      ``diagnosi_indexer`` e ``baseline_rag`` (bootstrap appaiato per qid)
  tempi.json          elaborazione (chiavi della head, indici BM25) e query (p50/p95 per fase, end-to-end
                      con il forward REALE del backbone sulla domanda, su TUTTO il corpus, senza routing)

Uso (GPU libera, priorita' alta):
  .venv/Scripts/python.exe -X utf8 scripts/sistema_finale.py --nome sistema-finale-p2r1 \
      [--domande <jsonl>] [--checkpoint runs/2026-11-25-indexer-32k/ultimo.pt] [--lam 0.5] [--latenza-n 220]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import statistics as stt
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

BUDGETS = (1024, 2048, 4096, 8192, 12288)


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


class DocBM25:
    """BM25 sui documenti interi (tutti i documenti estratti, come ``prior.py``): indice invertito."""

    TOK = re.compile(r"\w+", re.U)

    def __init__(self, cartella: Path, doc_ids=None):
        self.post: dict[str, dict[str, int]] = collections.defaultdict(dict)
        self.L: dict[str, int] = {}
        for d in sorted(os.listdir(cartella) if doc_ids is None else set(doc_ids)):
            p = cartella / d / "text.txt"
            if not p.is_file():
                if doc_ids is not None:
                    raise FileNotFoundError(p)
                continue
            c = collections.Counter(self.TOK.findall(p.read_text("utf-8", errors="ignore").lower()))
            self.L[d] = sum(c.values())
            for w, f in c.items():
                self.post[w][d] = f
        self.docs = sorted(self.L)
        self.pos = {d: i for i, d in enumerate(self.docs)}
        self.avg = sum(self.L.values()) / len(self.L)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}

    def punteggi(self, domanda: str) -> np.ndarray:
        sc = np.zeros(len(self.docs))
        for w in set(self.TOK.findall(domanda.lower())):
            p = self.post.get(w)
            if not p:
                continue
            for d, f in p.items():
                sc[self.pos[d]] += self.idf[w] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * self.L[d] / self.avg))
        return sc


def log_softmax_prior(s: np.ndarray) -> np.ndarray:
    """Forma ``lsm`` di ``prior.py``: punteggi normalizzati per la deviazione standard, poi log-softmax."""
    z = s / (s.std() + 1e-9)
    return z - (np.log(np.exp(z - z.max()).sum()) + z.max())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nome", required=True)
    p.add_argument("--checkpoint", default=str(RADICE / "runs/2026-11-25-indexer-32k/ultimo.pt"))
    p.add_argument("--hidden-dir", default=str(RADICE / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument(
        "--domande", default=str(RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--latenza-n", type=int, default=220)
    p.add_argument("--riscaldamento", type=int, default=20)
    a = p.parse_args(argv)
    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print(
            "ATTENZIONE: tempi a priorita' normale. PRIORITA' LETTA: " + priorita.upper(),
            flush=True,
        )

    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.gpu_guard import rifiuta_se_strata
    from ar.indexer.head import IndexerHead
    from ar.model.backbone import Backbone
    from ar.train import data as D
    from ar.train import eval_rapida as E
    from diagnosi_indexer import rrf

    rifiuta_se_strata("sistema_finale")
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    dev = "cuda"

    def sync():
        torch.cuda.synchronize()

    domande = D.leggi_jsonl(a.domande)
    doc_ids = sorted({q["doc_id"] for q in domande})
    corpus = E.CorpusDev.carica(a.hidden_dir, doc_ids)
    lim = corpus.limiti
    n_tok = int(lim[-1])
    hq = E.domande_in_cache(Path(a.hidden_dir) / "domande.pt", domande)
    if hq is None:
        raise SystemExit("cache delle domande mancante: lancia prima eval_rapida")
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    tempi: dict = {"token_corpus": n_tok, "n_documenti": len(doc_ids), "elaborazione_s": {}}

    # ---- elaborazione (una tantum, a corpus nuovo) ------------------------------------------------
    sync()
    t = time.perf_counter()
    keys = E.calcola_keys(head, corpus, dev)
    sync()
    tempi["elaborazione_s"]["chiavi_head_da_hidden"] = round(time.perf_counter() - t, 2)
    validi = torch.from_numpy(~corpus.esclusi).to(dev)
    lo, hi = E.indici_smoothing(lim, 15, dev)
    t = time.perf_counter()
    indice = E.IndiceBM25(corpus, E.pezzi_dei_blocchi(corpus))
    tempi["elaborazione_s"]["indice_bm25_blocchi"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    bmdoc = DocBM25(RADICE / "data" / "extracted")
    tempi["elaborazione_s"]["indice_bm25_documenti"] = round(time.perf_counter() - t, 2)
    tempi["n_documenti_bm25"] = len(bmdoc.docs)
    pos_dev = np.array([bmdoc.pos[d] for d in doc_ids])
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)

    def prior_per_token(domanda: str):
        lp = log_softmax_prior(bmdoc.punteggi(domanda))
        return torch.tensor(lp[pos_dev], dtype=torch.float32, device=dev)[dtok]

    def punteggio_head(qq, ww):
        sc = E.punteggi_token(head, qq, ww, keys)
        return E.smussa(sc, validi, lo, hi)

    # ---- passata qualita' (hidden delle domande dalla cache) -------------------------------------
    righe: dict[str, list[dict]] = {"rrf_prior": [], "head_prior": []}
    with torch.no_grad():
        for q in domande:
            h, ini = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            sm = punteggio_head(qq[ini:].float(), ww[ini:].float())
            sig = float(sm[validi].std())
            smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * prior_per_token(q["question"]))
            fh = E.scegli_finestre(smp, lim, 96, 150)
            fb = indice.finestre(q["question"], q["lingua"], 400)
            di = doc_ids.index(q["doc_id"])
            for nome, f in (("head_prior", fh), ("rrf_prior", rrf([fh, fb]))):
                r = E._base(q, nome)
                r.update(E._riga_metriche(f, corpus, q, list(BUDGETS), 2048))
                r["lung_doc"] = int(lim[di + 1] - lim[di])
                r["pos_relativa"] = q["answer_char_spans"][0][0] / max(1, len(corpus.testi[q["doc_id"]]))
                righe[nome].append(r)
    for nome, rs in righe.items():
        print(
            nome,
            {f"@{E._nome_budget(b)}": round(float(np.mean([r[f"recall@{E._nome_budget(b)}"] for r in rs])), 4) for b in BUDGETS},
            flush=True,
        )

    # ---- passata tempi (forward reale del backbone, tutto il corpus, nessun routing) --------------
    tok_ = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.da_copia(
        str(RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"),
        device=dev,
        attn_impl="sdpa",
    )
    campione = domande[:: max(1, len(domande) // a.latenza_n)][: a.latenza_n]
    T: dict[str, list[float]] = collections.defaultdict(list)

    def una(q, registra: bool):
        t0 = time.perf_counter()
        ids, ini = D.codifica_domanda(tok_, q["question"], D.TEMPLATE_DOMANDA, D.MAX_TOKEN_DOMANDA)
        t1 = time.perf_counter()
        x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(dev)
        h = bb.encode(x)[0]
        sync()
        t2 = time.perf_counter()
        qq, ww = head.queries(h.to(dt))
        qq, ww = qq[ini:].float(), ww[ini:].float()
        pr = prior_per_token(q["question"])
        sync()
        t3 = time.perf_counter()
        sm = punteggio_head(qq, ww)
        sig = float(sm[validi].std())
        smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * pr)
        fh = E.scegli_finestre(smp, lim, 96, 150)
        sync()
        t4 = time.perf_counter()
        fb = indice.finestre(q["question"], q["lingua"], 400)
        rrf([fh, fb])
        t5 = time.perf_counter()
        if registra:
            for k, v in (
                ("1 tokenizzazione della domanda", t1 - t0),
                ("2 forward della domanda nel backbone (12 layer)", t2 - t1),
                ("3 head.queries + BM25 sui documenti + prior", t3 - t2),
                ("4 punteggi su tutto il corpus + smoothing + picchi", t4 - t3),
                ("5 BM25 a blocchi + RRF", t5 - t4),
                ("TOTALE end-to-end", t5 - t0),
            ):
                T[k].append(v * 1e3)

    with torch.no_grad():
        for q in campione[: a.riscaldamento]:
            una(q, False)
        for q in campione:
            una(q, True)
    tempi["query_ms"] = {
        k: {"p50": round(stt.median(v), 1), "p95": round(sorted(v)[int(0.95 * len(v)) - 1], 1)}
        for k, v in T.items()
    }
    tempi["n_domande_latenza"] = len(campione)
    tempi["priorita_processo"] = priorita
    tempi["nota"] = (
        f"GPU RTX 3090, processo a priorita' {priorita} (letta), chiavi fp16, "
        "nessun routing (tutto il corpus)"
    )

    out = RADICE / "runs" / f"2026-11-26-{a.nome}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rs in righe.values():
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "tempi.json").write_text(json.dumps(tempi, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(tempi, ensure_ascii=False, indent=1))
    print("record:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
