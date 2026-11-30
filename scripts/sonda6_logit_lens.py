"""Sonda 6: embedding tied (logit lens) lato domanda (PREREG sonde §3.6, addendum §8).

Definizioni, CONGELATE in ``runs/2026-11-28-sonda6/costanti_congelate.json`` prima di qualsiasi numero (``--fase congela``):

* Modello: Qwen3.5-0.8B a 24 layer CON la testa tied (``lm_head.weight`` e ``embed_tokens.weight`` condividono la memoria,
  verificato), bf16, sdpa. All'ULTIMA posizione di ``domanda + suffisso`` si prende ``h`` al layer 12 (uscita del layer 12,
  hook) o all'uscita finale (ingresso della norma finale), si applica la norma finale (modulo del modello, peso (1+w)) e
  si calcolano i logit ``E . Norm(h)`` in fp32. Si sottraggono i logit RAW del solo suffisso (domanda vuota; stessa
  lingua, stesso layer). Ordine dei termini = ordine di ``delta = logit(q+suffisso) - logit(suffisso)``.
* Termine = token decodificato, senza spazi, minuscolo, solo lettere, almeno 3 (``norm_term``): le varianti con/senza
  spazio iniziale coincidono. Candidati = termini con questa forma. Esclusi i termini gia' presenti nella domanda (stessa
  normalizzazione: token della domanda e parole della domanda). Si prendono i primi ``K_TERMINI = 32`` termini DISTINTI.
* Punteggio di una finestra (vista di 96 token): somma, sui termini nuovi presenti tra i token della finestra (insieme,
  non conteggi), del peso idf del termine; idf = ln((N_l + 1) / (df_l + 1)) sui documenti di TRAINING della lingua l
  della domanda (primario); variante secondaria: peso 1. Parita' = 0,5 nell'accuratezza; si riporta la quota di pareggi.
* Controllo di arresto: per ogni termine nuovo si pesca un termine con la stessa forma, presente nei documenti di
  training della stessa lingua, nello stesso bin di frequenza documentale (``floor(log2(df_l))``, df 0 -> bin 0), non nella
  domanda e non tra i termini nuovi; 20 estrazioni con seme fisso; accuratezza di controllo = media sulle estrazioni.
* Configurazioni (6): suffisso {a_capo, parole_chiave, risposta} x {layer 12, uscita finale}. Scelta SOLO sul train:
  massima accuratezza a coppie (peso idf) sui negativi confondibili (neg_bm25 e neg_head insieme, escluse le finestre che
  si sovrappongono alla positiva); parita' -> la prima nell'ordine elencato.
* ARRESTO: sulla configurazione scelta, sui negativi confondibili (come sopra), si ferma se Delta = acc_nuovi - acc_controllo
  <= 0 (stima puntuale) oppure acc_nuovi <= 50%. Si riporta anche se il limite inferiore dell'IC 95% (bootstrap per
  documento) del Delta e' > 0 ("passa robusto").
* dev1 (solo se passa il train): una volta, configurazione bloccata; vedi ``dev1_comune``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from sonda6_comune import (  # noqa: I001
    FINESTRA,
    NEGATIVI,
    RADICE,
    SOGLIA_BASSA_SOVRAPPOSIZIONE,
    Documenti,
    Log,
    acc_coppia,
    bootstrap_cluster,
    carica_coppie,
    carica_lm,
    fmt,
    guardia_gpu,
    ids_finestra_coppia,
    priorita_letta,
    sovrapposta,
    tied,
    vista,
    verifica_sha,
)

OUT = RADICE / "runs/2026-11-28-sonda6"
K_TERMINI = 32
N_CONTROLLI = 20
SEME_CONTROLLO = 20261128
LAMBDA_PRIOR = 0.5
SUFFISSI = {
    "a_capo": {"it": "\n", "en": "\n"},
    "parole_chiave": {"it": "\nParole chiave:", "en": "\nKeywords:"},
    "risposta": {"it": "\nRisposta:", "en": "\nAnswer:"},
}
LAYERS = ("L12", "finale")
CONFIGS = [(s, l) for s in SUFFISSI for l in LAYERS]
CONFIDONDIBILI = ("neg_bm25", "neg_head")

COSTANTI = {
    "versione": "sonda6-v1",
    "congelato_il": None,  # riempito alla scrittura
    "k_termini": K_TERMINI,
    "n_controlli": N_CONTROLLI,
    "seme_controllo": SEME_CONTROLLO,
    "suffissi": SUFFISSI,
    "layers": list(LAYERS),
    "configurazioni": [f"{s}|{l}" for s, l in CONFIGS],
    "termine": "decode del token, strip, lower, solo lettere (str.isalpha), lunghezza >= 3; esclusi quelli della domanda",
    "punteggio_primario": "somma idf dei termini nuovi presenti nella vista di 96 token (insieme); idf=ln((N_l+1)/(df_l+1)), documenti di training della lingua",
    "punteggio_secondario": "peso 1 (numero di termini presenti)",
    "pareggi": 0.5,
    "controllo": "stessa forma, stessa lingua (documenti di training), stesso bin floor(log2(df_l)), 20 estrazioni",
    "regola_scelta": "max acc_nuovi (idf) su neg_bm25+neg_head escluse le sovrapposte; parita' -> prima configurazione elencata",
    "arresto": "Delta=acc_nuovi-acc_controllo <= 0 (puntuale) oppure acc_nuovi <= 0,5 sulla configurazione scelta, negativi confondibili; "
    "si riporta anche il limite inferiore IC95 (bootstrap per documento) > 0",
    "bassa_sovrapposizione": SOGLIA_BASSA_SOVRAPPOSIZIONE,
    "finestre_dev1": "vista di 96 token centrata sulla finestra RRF (le finestre piu' corte si estendono nel documento)",
    "dev1": {
        "k": 128,
        "lambda_prior": LAMBDA_PRIOR,
        "punteggio_con_prior": "punteggio + lambda*sigma*logp(doc) (riordino.punteggio_prior; sigma = std dei punteggi delle 128)",
        "parita": "ordine di produzione (ordinamento stabile)",
        "varianti": {
            "nuovo": "riordino col solo nuovo punteggio (+prior)",
            "RRF(prod,nuovo)": "RRF 1:1 k=60 tra rango di produzione e rango nuovo (riordina_s2 sul nuovo punteggio)",
            "S2": "S2 esistente (MaxSim) ricalcolato e riprodotto contro per_question.jsonl",
            "RRF(S2,nuovo)": "RRF 1:1 k=60 tra rango S2 e rango nuovo (PREREG sonde §4: aggiunta preregistrata a S2) = PRIMARIO",
        },
        "criterio_G": "primario RRF(S2,nuovo): >= +1 punto di recall@2K vs S2, limite inferiore IC95 appaiato per documento > 0, "
        "e Delta puntuale >= 0 vs produzione; letture descrittive: RRF(prod,nuovo) vs S2, nuovo da solo",
        "checkpoint": "primario: vecchio (dump-p4dev1-w32k); controllo: caldo (dump-p4dev1-caldo-w32k); 499 valide",
    },
    "latenza": "ms per domanda (forward domanda+suffisso fino al layer 12 o 24, logit, top-k, presenza nelle 128 viste) p50/p95",
    "budget": "forward query 12 layer ~20 ms (docs/14 §4); riordino <= 30 ms a K=128 (qrhead PREREG §0); 600 ms end-to-end 10M",
}


# ---------------------------------------------------------------------------------------- termini


def norm_term(s: str) -> str | None:
    t = s.strip().lower()
    return t if len(t) >= 3 and t.isalpha() else None


def tavola_termini(tok, n_vocab: int):
    """``nid`` [n_vocab] (-1 se il token non e' un termine), ``nomi`` (lista) e ``indice`` (str -> id)."""
    nid = np.full(n_vocab, -1, np.int32)
    nomi: list[str] = []
    indice: dict[str, int] = {}
    n_tok = len(tok)
    testi = tok.batch_decode([[v] for v in range(min(n_tok, n_vocab))])
    for v, s in enumerate(testi):
        t = norm_term(s)
        if t is None:
            continue
        j = indice.get(t)
        if j is None:
            j = len(nomi)
            indice[t] = j
            nomi.append(t)
        nid[v] = j
    return nid, nomi, indice


def parole(testo: str) -> list[str]:
    return [w for w in re.findall(r"[^\W\d_]+", testo.lower()) if len(w) >= 3]


def esclusi_domanda(tok, q: str, nid: np.ndarray, indice: dict) -> np.ndarray:
    """Insieme (array ordinato) dei termini della domanda: token della domanda e parole della domanda."""
    ids = tok(q, add_special_tokens=False)["input_ids"]
    s = {int(x) for x in nid[np.asarray(ids, dtype=np.int64)] if x >= 0}
    s |= {indice[w] for w in parole(q) if w in indice}
    return np.array(sorted(s), dtype=np.int32)


def top_termini(delta, nid_t, escl_t, k: int = K_TERMINI) -> np.ndarray:
    """I primi ``k`` termini DISTINTI per ``delta`` (torch [V]) tra i termini validi non esclusi. Ritorna id di termine."""
    import torch

    m = delta.clone()
    m[nid_t < 0] = float("-inf")
    if len(escl_t):
        m[torch.isin(nid_t, escl_t)] = float("-inf")
    n_cand = min(8 * k, len(m))
    vals, idx = m.topk(n_cand)
    out, visti = [], set()
    for v, i in zip(vals.tolist(), idx.tolist(), strict=True):
        if v == float("-inf"):
            break
        t = int(nid_t[i])
        if t in visti:
            continue
        visti.add(t)
        out.append(t)
        if len(out) == k:
            break
    return np.array(out, dtype=np.int32)


# ---------------------------------------------------------------------------------------- statistiche di training (idf, bin)


def statistiche_train(docs: Documenti, nid: np.ndarray, n_termini: int):
    """Per lingua: ``df`` [n_termini] e numero di documenti, sui documenti di TRAINING con lingua nota."""
    from ar.train import hidden as H

    lingua_doc: dict[str, set] = {}
    for p in (
        RADICE / "data/synth-v2/train-p4t-luna-full-puntuale/train-p4t-luna-full-puntuale.jsonl",
        RADICE / "data/synth-v2/train-p4t-luna-full-tabella/train-p4t-luna-full-tabella.jsonl",
    ):
        for r in map(json.loads, p.read_text("utf-8").splitlines()):
            lingua_doc.setdefault(r["doc_id"], set()).add(r["lingua"])
    train_docs = sorted(H.leggi_manifest(RADICE / "data/hidden/train-L12-w32k")["documenti"])
    df: dict[str, np.ndarray] = {}
    n_doc: dict[str, int] = {}
    senza = []
    for d in train_docs:
        ls = lingua_doc.get(d, set())
        if len(ls) != 1:
            senza.append((d, sorted(ls)))
            continue
        (lg,) = ls
        u = np.unique(nid[docs.ids(d)])
        u = u[u >= 0]
        df.setdefault(lg, np.zeros(n_termini, np.int32))[u] += 1
        n_doc[lg] = n_doc.get(lg, 0) + 1
    return df, n_doc, senza


def popolazioni_controllo(df: dict[str, np.ndarray]):
    """Per lingua e bin ``floor(log2(df))`` (df >= 1): array dei termini."""
    pop: dict[str, dict[int, np.ndarray]] = {}
    for lg, d in df.items():
        ok = np.nonzero(d >= 1)[0]
        bins = np.floor(np.log2(d[ok])).astype(int)
        pop[lg] = {int(b): ok[bins == b].astype(np.int32) for b in np.unique(bins)}
    return pop


def bin_df(df_l: np.ndarray, termini: np.ndarray) -> np.ndarray:
    return np.floor(np.log2(np.maximum(df_l[termini], 1))).astype(int)


def estrai_controlli(rng, termini: np.ndarray, df_l: np.ndarray, pop_l: dict, escl: np.ndarray, n: int = N_CONTROLLI) -> np.ndarray:
    """``[n, k]``: per ogni termine nuovo, un termine con lo stesso bin, non nella domanda e non tra i termini nuovi."""
    vietati = set(escl.tolist()) | set(termini.tolist())
    out = np.zeros((n, len(termini)), np.int32)
    for j, b in enumerate(bin_df(df_l, termini)):
        cand = pop_l[int(b)]
        for r in range(n):
            for _ in range(20):
                c = int(cand[rng.integers(len(cand))])
                if c not in vietati:
                    break
            out[r, j] = c
    return out


def idf_lingua(df_l: np.ndarray, n_l: int) -> np.ndarray:
    return np.log((n_l + 1.0) / (df_l + 1.0))


def punteggio_finestra(termini: np.ndarray, finestra_termini: np.ndarray, peso: np.ndarray | None) -> np.ndarray:
    """``termini`` [..., k]; ``finestra_termini`` insieme (array ordinato) dei termini della finestra. -> [...]"""
    pres = np.isin(termini, finestra_termini)
    return (pres * (1.0 if peso is None else peso[termini])).sum(-1)


def termini_della_finestra(ids: np.ndarray, nid: np.ndarray) -> np.ndarray:
    u = np.unique(nid[ids])
    return u[u >= 0]


# ---------------------------------------------------------------------------------------- modello: lente logit


class Lente:
    """Cattura h al layer 12 e all'uscita finale (ingresso della norma) e calcola ``E . Norm(h)`` in fp32."""

    def __init__(self, m, tok):
        import torch

        self.m, self.tok, self.torch = m, tok, torch
        self.E = m.lm_head.weight.float()  # [V, 1024], tied
        self.cat: dict = {}
        self.stop12 = False

        class _Stop(Exception):
            pass

        self._Stop = _Stop

        def h12(_mod, _args, out):
            o = out[0] if isinstance(out, tuple) else out
            self.cat["L12"] = o
            if self.stop12:
                raise _Stop

        def pre_norm(_mod, args):
            self.cat["finale"] = args[0]

        m.model.layers[11].register_forward_hook(h12)
        m.model.norm.register_forward_pre_hook(pre_norm)

    def forward(self, ids: list[int], solo12: bool = False) -> dict:
        torch = self.torch
        self.stop12 = solo12
        self.cat.clear()
        x = torch.tensor([ids], device="cuda")
        try:
            with torch.no_grad():
                self.m.model(input_ids=x, use_cache=False)
        except self._Stop:
            pass
        finally:
            self.stop12 = False
        return {k: v[0, -1].clone() for k, v in self.cat.items()}

    def logit(self, h):
        torch = self.torch
        with torch.no_grad():
            n = self.m.model.norm(h.view(1, 1, -1)).float().view(-1)
            return self.E @ n

    def logit_modello(self, ids: list[int]):
        """Logit dell'ultimo token dal modello (``lm_head``), per il controllo di coerenza."""
        torch = self.torch
        with torch.no_grad():
            hs = self.m.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).last_hidden_state[0, -1]
            return self.m.lm_head(hs).float()


def controlli_modello(lente: Lente, tok, log) -> dict:
    """(1) tied; (2) logit(norma(h finale)) coincide con ``lm_head`` del modello (argmax e scarto massimo)."""
    assert tied(lente.m), "lm_head non e' tied a embed_tokens"
    out = {"tied": True, "casi": []}
    for t in ("Quale sigla identifica il parametro della velocita' del motore?\nRisposta:", "What is the notice period?\nAnswer:"):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        hh = lente.forward(ids)
        mio = lente.logit(hh["finale"])
        ref = lente.logit_modello(ids)
        d = float((mio - ref).abs().max())
        top5_uguali = bool(set(mio.topk(5).indices.tolist()) == set(ref.topk(5).indices.tolist()))
        out["casi"].append({"scarto_max_abs": d, "top5_uguali": top5_uguali, "argmax_uguale": int(mio.argmax()) == int(ref.argmax())})
        assert out["casi"][-1]["argmax_uguale"] and d < 0.5, out["casi"][-1]
    log("controllo modello:", json.dumps(out))
    return out


# ---------------------------------------------------------------------------------------- fasi


def congela() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "costanti_congelate.json"
    if f.is_file():
        raise SystemExit("costanti_congelate.json esiste gia' (non si riscrive)")
    c = dict(COSTANTI)
    c["congelato_il"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    c["sha256_coppie"] = verifica_sha()
    f.write_text(json.dumps(c, ensure_ascii=False, indent=1), "utf-8")
    print("scritto", f)


def verifica_congelate() -> dict:
    f = OUT / "costanti_congelate.json"
    if not f.is_file():
        raise SystemExit("costanti_congelate.json assente: prima --fase congela")
    c = json.loads(f.read_text("utf-8"))
    atteso = dict(COSTANTI)
    for k, v in atteso.items():
        if k == "congelato_il":
            continue
        if json.loads(json.dumps(v, ensure_ascii=False)) != c[k]:
            raise SystemExit(f"costante '{k}' diversa da quella congelata")
    return c


def prepara(log: Log):
    """Modello, tavola dei termini, statistiche di training (cache)."""
    m, tok = carica_lm()
    n_vocab = m.lm_head.weight.shape[0]
    nid, nomi, indice = tavola_termini(tok, n_vocab)
    log(f"vocabolario {n_vocab}, token-termine {int((nid >= 0).sum())}, termini distinti {len(nomi)}")
    docs = Documenti(tok)
    t0 = time.perf_counter()
    df, n_doc, senza = statistiche_train(docs, nid, len(nomi))
    log(f"statistiche di training: documenti per lingua {n_doc}, senza lingua univoca {senza}, {time.perf_counter() - t0:.0f}s")
    return m, tok, nid, nomi, indice, docs, df, n_doc


def fase_train() -> None:
    import torch

    log = Log(OUT / "log_train.txt")
    c_ = verifica_congelate()
    log("costanti verificate; priorita' processo (letta):", priorita_letta())
    guardia_gpu("sonda6_logit_lens")
    righe, meta = carica_coppie()
    log(f"coppie {len(righe)} (SHA ok)")
    m, tok, nid, nomi, indice, docs, df, n_doc = prepara(log)
    lente = Lente(m, tok)
    nid_t = torch.from_numpy(nid).to("cuda").long()
    ctl = controlli_modello(lente, tok, log)
    idf = {lg: idf_lingua(df[lg], n_doc[lg]) for lg in df}
    pop = popolazioni_controllo(df)

    # ids delle finestre e loro insiemi di termini (positivo + 4 negativi)
    viste: list[dict] = []
    for r in righe:
        v = {"pos": termini_della_finestra(ids_finestra_coppia(docs, meta, r["positivo"]), nid)}
        for n in NEGATIVI:
            w = r[n]
            v[n] = None if w is None else termini_della_finestra(ids_finestra_coppia(docs, meta, w), nid)
        viste.append(v)
    ov = {n: [sovrapposta(r[n], r["positivo"]) if n != "neg_altro_doc" else False for r in righe] for n in NEGATIVI}
    log("sovrapposte alla positiva:", {n: int(sum(x)) for n, x in ov.items()}, "| neg_bm25 nulli:", sum(r["neg_bm25"] is None for r in righe))

    base: dict = {}
    # per configurazione: acc[var][tipo] -> array [N] (nan se negativo nullo); controllo idem; pareggi
    risultati = {}
    esempi = {}
    t0 = time.perf_counter()
    for ci, config in enumerate(CONFIGS):
        sfx_nome, layer = config
        acc = {v: {n: np.full(len(righe), np.nan) for n in NEGATIVI} for v in ("nuovi_idf", "ctrl_idf", "nuovi_uni", "ctrl_uni")}
        par = {n: np.full(len(righe), np.nan) for n in NEGATIVI}
        for qi, r in enumerate(righe):
            lg = r["lingua"]
            sfx = SUFFISSI[sfx_nome][lg]
            if (sfx_nome, lg) not in base:
                hb = lente.forward(tok(sfx, add_special_tokens=False)["input_ids"])
                base[(sfx_nome, lg)] = {ly: lente.logit(hb[ly]) for ly in LAYERS}
            q = r["domanda"].strip()
            ids = tok(q + sfx, add_special_tokens=False)["input_ids"]
            hh = lente.forward(ids)
            delta = lente.logit(hh[layer]) - base[(sfx_nome, lg)][layer]
            escl = esclusi_domanda(tok, q, nid, indice)
            term = top_termini(delta, nid_t, torch.from_numpy(escl).to("cuda").long())
            if qi < 4:
                esempi.setdefault(f"{sfx_nome}|{layer}", []).append(
                    {"q": q, "lingua": lg, "termini": [nomi[t] for t in term[:16]]}
                )
            rng = np.random.default_rng(int.from_bytes(f"{SEME_CONTROLLO}:{r['qid']}:{ci}".encode(), "little") % (2**63))
            ctrl = estrai_controlli(rng, term, df[lg], pop[lg], escl)
            for n in NEGATIVI:
                if viste[qi][n] is None:
                    continue
                for var, peso in (("idf", idf[lg]), ("uni", None)):
                    sp = punteggio_finestra(term, viste[qi]["pos"], peso)
                    sn = punteggio_finestra(term, viste[qi][n], peso)
                    acc[f"nuovi_{var}"][n][qi] = float(acc_coppia(sp, sn))
                    cp = punteggio_finestra(ctrl, viste[qi]["pos"], peso)
                    cn = punteggio_finestra(ctrl, viste[qi][n], peso)
                    acc[f"ctrl_{var}"][n][qi] = float(acc_coppia(cp, cn).mean())
                    if var == "idf":
                        par[n][qi] = float(sp == sn)
        risultati[f"{sfx_nome}|{layer}"] = {"acc": acc, "pareggi": par}
        log(f"config {sfx_nome}|{layer} fatta ({time.perf_counter() - t0:.0f}s)")

    cluster = np.array([r["doc_id"] for r in righe])

    def ok(n, escludi_sovrapposte: bool):
        m_ = np.array([r[n] is not None for r in righe])
        if escludi_sovrapposte:
            m_ &= ~np.array(ov[n])
        return m_

    def pool(accd, tipi, escludi=True):
        """Osservazioni (domanda, negativo) dei tipi dati, come lista di (valori, cluster)."""
        vs, cs = [], []
        for n in tipi:
            mk = ok(n, escludi)
            vs.append(accd[n][mk])
            cs.append(cluster[mk])
        return np.concatenate(vs), np.concatenate(cs)

    # ---- scelta (solo train)
    tab = {}
    for nome, res in risultati.items():
        v, _ = pool(res["acc"]["nuovi_idf"], CONFIDONDIBILI)
        tab[nome] = float(v.mean())
    scelto = max(tab, key=lambda k: (round(tab[k], 12), -list(tab).index(k)))
    scelta = {
        "scelto": scelto,
        "suffisso": scelto.split("|")[0],
        "layer": scelto.split("|")[1],
        "regola": COSTANTI["regola_scelta"],
        "accuratezza_nuovi_idf_confondibili_per_configurazione": {k: round(v, 4) for k, v in tab.items()},
        "k_termini": K_TERMINI,
        "sha256_coppie": verifica_sha(),
        "n_coppie": len(righe),
        "scritto": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "scelta_sonda6.json").write_text(json.dumps(scelta, ensure_ascii=False, indent=1), "utf-8")
    log("SCELTA:", json.dumps(scelta, ensure_ascii=False))

    # ---- tabelle complete
    out = {"controllo_modello": ctl, "scelta": scelta, "configurazioni": {}, "esempi_termini": esempi}
    for nome, res in risultati.items():
        acc, par = res["acc"], res["pareggi"]
        blocco = {}
        for tipo in NEGATIVI + ("confondibili",):
            tipi = CONFIDONDIBILI if tipo == "confondibili" else (tipo,)
            for escl_ in (False, True):
                if tipo == "neg_altro_doc" and escl_:
                    continue
                b = {}
                for var in ("idf", "uni"):
                    vn, cl = pool(acc[f"nuovi_{var}"], tipi, escl_)
                    vc, _ = pool(acc[f"ctrl_{var}"], tipi, escl_)
                    b[var] = {
                        "n": int(len(vn)),
                        "nuovi": bootstrap_cluster(vn, cl),
                        "controllo": bootstrap_cluster(vc, cl, seed=1),
                        "delta": bootstrap_cluster(vn - vc, cl, seed=2),
                    }
                vp, _ = pool(par, tipi, escl_)
                b["quota_pareggi_idf"] = float(vp.mean())
                blocco[f"{tipo}{'|senza_sovrapposte' if escl_ else '|tutte'}"] = b
        out["configurazioni"][nome] = blocco

    # dettagli per la configurazione scelta: lingua, tipo, bassa sovrapposizione
    res = risultati[scelto]
    acc = res["acc"]
    sov = np.array([r["sovrapposizione_lessicale"] for r in righe])
    bassa = sov <= SOGLIA_BASSA_SOVRAPPOSIZIONE
    dett = {}
    for nome_s, mask in (
        ("it", np.array([r["lingua"] == "it" for r in righe])),
        ("en", np.array([r["lingua"] == "en" for r in righe])),
        ("puntuale", np.array([r["tipo"] == "puntuale" for r in righe])),
        ("tabella", np.array([r["tipo"] == "tabella" for r in righe])),
        ("bassa_sovrapposizione", bassa),
        ("alta_sovrapposizione", ~bassa),
    ):
        d = {}
        for tipo in NEGATIVI + ("confondibili",):
            tipi = CONFIDONDIBILI if tipo == "confondibili" else (tipo,)
            vs, cs, vc = [], [], []
            for n in tipi:
                mk = ok(n, n != "neg_altro_doc") & mask
                vs.append(acc["nuovi_idf"][n][mk])
                vc.append(acc["ctrl_idf"][n][mk])
                cs.append(cluster[mk])
            vn, vc_, cl = np.concatenate(vs), np.concatenate(vc), np.concatenate(cs)
            d[tipo] = {
                "n": int(len(vn)),
                "nuovi": bootstrap_cluster(vn, cl),
                "controllo": bootstrap_cluster(vc_, cl, seed=1),
                "delta": bootstrap_cluster(vn - vc_, cl, seed=2),
            }
        dett[nome_s] = d
    out["dettagli_configurazione_scelta"] = dett

    # arresto
    b = out["configurazioni"][scelto]["confondibili|senza_sovrapposte"]["idf"]
    nuovi, delta = b["nuovi"], b["delta"]
    arresto = bool(delta[0] <= 0 or nuovi[0] <= 0.5)
    out["arresto"] = {
        "regola": COSTANTI["arresto"],
        "acc_nuovi": nuovi,
        "delta": delta,
        "arresto_scattato": arresto,
        "passa_robusto_lim_inf_delta_gt_0": bool(delta[1] > 0 and not arresto),
    }
    # latenza del solo lato modello (sulla configurazione scelta)
    out["latenza"] = latenza(lente, tok, nid_t, nid, indice, righe, scelto, base)
    out["sha256_coppie"] = verifica_sha()
    out["priorita_processo_riletta"] = priorita_letta()
    (OUT / "risultati_train.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    stampa_train(out, log)


def latenza(lente: Lente, tok, nid_t, nid, indice, righe, scelto: str, base: dict, n: int = 100) -> dict:
    """ms per domanda del lato modello (forward fino al layer 12 o all'uscita, logit, sottrazione, top-k)."""
    import torch

    sfx_nome, layer = scelto.split("|")
    ms_forward, ms_tot = [], []
    for i, r in enumerate(righe[: n + 10]):
        lg = r["lingua"]
        q = r["domanda"].strip()
        ids = tok(q + SUFFISSI[sfx_nome][lg], add_special_tokens=False)["input_ids"]
        escl = esclusi_domanda(tok, q, nid, indice)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hh = lente.forward(ids, solo12=(layer == "L12"))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        delta = lente.logit(hh[layer]) - base[(sfx_nome, lg)][layer]
        top_termini(delta, nid_t, torch.from_numpy(escl).to("cuda").long())
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= 10:
            ms_forward.append(1e3 * (t1 - t0))
            ms_tot.append(1e3 * (t2 - t0))
    f = lambda v: {"p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2), "n": len(v)}
    return {
        "configurazione": scelto,
        "forward_ms": f(ms_forward),
        "forward_logit_topk_ms": f(ms_tot),
        "nota": "lato modello, una domanda alla volta; NON include la presenza dei termini nelle 128 finestre (indice invertito "
        "termine->finestre non costruito) ne' il prior; baseline del solo suffisso memoizzata (costo una tantum)",
    }


def fase_dev1_sonda6() -> None:
    """dev1 UNA volta, configurazione bloccata (``scelta_sonda6.json``); solo se l'arresto del train non e' scattato."""
    import hashlib

    import torch

    import sonda6_dev1 as DV

    verifica_congelate()
    sc_path = OUT / "scelta_sonda6.json"
    rt = OUT / "risultati_train.json"
    if not sc_path.is_file() or not rt.is_file():
        raise SystemExit("scelta_sonda6.json / risultati_train.json assenti: prima la fase train")
    if json.loads(rt.read_text("utf-8"))["arresto"]["arresto_scattato"]:
        raise SystemExit("arresto scattato sul train: dev1 non si esegue")
    if (OUT / "risultati_dev1.json").is_file():
        raise SystemExit("dev1 si guarda UNA volta: risultati_dev1.json esiste gia'")
    scelta = json.loads(sc_path.read_text("utf-8"))
    sfx_nome, layer = scelta["suffisso"], scelta["layer"]
    log = Log(OUT / "log_dev1.txt")
    log("configurazione bloccata:", json.dumps(scelta, ensure_ascii=False), "| priorita':", priorita_letta())
    guardia_gpu("sonda6_logit_lens")
    m, tok, nid, nomi, indice, docs_tr, df, n_doc = prepara(log)
    lente = Lente(m, tok)
    nid_t = torch.from_numpy(nid).to("cuda").long()
    controlli_modello(lente, tok, log)
    idf = {lg: idf_lingua(df[lg], n_doc[lg]) for lg in df}
    base: dict = {}

    def score_fn(qid, q, lingua, ids_list):
        q = q.strip()
        sfx = SUFFISSI[sfx_nome][lingua]
        if (sfx_nome, lingua) not in base:
            hb = lente.forward(tok(sfx, add_special_tokens=False)["input_ids"])
            base[(sfx_nome, lingua)] = {ly: lente.logit(hb[ly]) for ly in LAYERS}
        hh = lente.forward(tok(q + sfx, add_special_tokens=False)["input_ids"])
        delta = lente.logit(hh[layer]) - base[(sfx_nome, lingua)][layer]
        escl = esclusi_domanda(tok, q, nid, indice)
        term = top_termini(delta, nid_t, torch.from_numpy(escl).to("cuda").long())
        return np.array([punteggio_finestra(term, termini_della_finestra(x, nid), idf[lingua]) for x in ids_list])

    punteggi = DV.fase_punteggi(OUT, "sonda6", score_fn, tok, log)
    ris = DV.fase_riordini(OUT, "sonda 6 (logit lens)", punteggi, tok, log)
    ris["scelta"] = scelta
    ris["priorita_processo_riletta"] = priorita_letta()
    (OUT / "risultati_dev1.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1, default=float), "utf-8")
    (OUT / "dev1_guardato.json").write_text(
        json.dumps({"scritto": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "scelta_sha256": hashlib.sha256(sc_path.read_bytes()).hexdigest()}, indent=1),
        "utf-8",
    )
    DV.stampa(ris, log)


def stampa_train(out: dict, log: Log) -> None:
    log("\n=== SONDA 6, train: accuratezza a coppie (peso idf), nuovi / controllo / delta, IC95 per documento ===")
    for nome, blocco in out["configurazioni"].items():
        for chiave in ("neg_bm25|senza_sovrapposte", "neg_head|senza_sovrapposte", "confondibili|senza_sovrapposte", "neg_casuale|senza_sovrapposte", "neg_altro_doc|tutte"):
            b = blocco[chiave]["idf"]
            log(f"{nome:22s} {chiave:34s} n={b['n']:4d} nuovi {fmt(b['nuovi'])}  ctrl {fmt(b['controllo'])}  delta {fmt(b['delta'])}  pareggi {100 * blocco[chiave]['quota_pareggi_idf']:.0f}%")
    log("\nSCELTA:", out["scelta"]["scelto"])
    log("ARRESTO:", json.dumps(out["arresto"], ensure_ascii=False, default=float))
    log("LATENZA:", json.dumps(out["latenza"], ensure_ascii=False))
    for chiave, v in out["esempi_termini"].items():
        if chiave == out["scelta"]["scelto"]:
            for e in v:
                log("esempio:", json.dumps(e, ensure_ascii=False))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fase", choices=("congela", "train", "dev1"), required=True)
    a = p.parse_args(argv)
    if a.fase == "congela":
        congela()
    elif a.fase == "train":
        fase_train()
    else:
        fase_dev1_sonda6()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
