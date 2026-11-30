"""Versione "senza nome" dei dev set: il nome dell'emittente viene tolto dalla domanda.

Le domande dev nominano quasi sempre l'emittente del documento ("...nella Relazione 2023 di
Cementir Holding?"), mentre le domande reali di norma no. Lo script produce una copia dei dev set
in cui quel nome e' rimosso, o sostituito con "la societa'" / "the company" quando fa da soggetto a
inizio frase o da complemento di una testa come "documento" seguita da punteggiatura, per misurare
il sistema nel regime realistico.

Per ogni domanda la riga di output conserva tutti i campi originali, con:
  qid                   prefisso + qid originale (NUOVO: la cache ``domande.pt`` e' indicizzata per qid)
  question              domanda senza il nome
  question_originale    domanda originale
  qid_originale         qid originale
  senza_nome_modifiche  frammenti rimossi/sostituiti (lista vuota se il nome non c'era)
  senza_nome_sospetta   True se la domanda modificata e' troppo corta (< 25), non finisce con '?'
                        o ha un residuo grammaticale (preposizione/articolo prima di punteggiatura)
  senza_nome_ambigua   True se il testo dell'oro compare in un altro documento dev o in un altro
                        documento estratto dello stesso tipo e lingua

Regola di rimozione: varianti del nome dell'emittente di ``documents.csv`` (stringa intera, nome
senza forme societarie, parole di >= 4 lettere non comuni, acronimi maiuscoli di 2-3 lettere). Il
sintagma di attribuzione ("di/del/della/dell'/dei/da/dal X", "of/by/for/at/from X", "in X's") e il
possessivo ("X's") si rimuovono per intero. Le altre occorrenze si rimuovono, salvo i casi in cui la
frase non regge senza soggetto (inizio frase; testa "documento/societa'/azienda/..." seguita da
punteggiatura): lì il nome viene sostituito con "la societa'" / "the company".

Controlli (``controlli.json``, stampati):
  (1) FUGA: accuratezza top-1/top-3 del prior di documento BM25 con e senza nome, sull'indice di
      tutti i documenti estratti e su quello ristretto ai 51 dev; identificatori forti residui nelle
      domande senza nome (parole del titolo, tipo di documento) e sintagmi capitalizzati piu'
      frequenti; emittente ancora presente.
  (2) AMBIGUITA': ``ambigue.json`` con i qid il cui oro compare in un altro documento, scomposti in
      "stesso gruppo" (fratelli dello stesso emittente, gia' ambigui con il nome) e "altro gruppo"
      (ambiguita' introdotta dalla rimozione); controllo di copertura dell'oro nel proprio documento.
  (3) Conteggio delle modifiche: modificate, invariate, sospette, ambigue, pulite.

Output in ``--out-dir``: ``<base>-senza-nome.jsonl``, ``<base>-senza-nome-pulito.jsonl`` (esclude
ambigue e sospette), ``ambigue.json``, ``controlli.json``. ``<base>`` e' ``dev-p2r1`` e
``dev-lunadev`` per i due dev set noti, altrimenti il nome del file.

Uso (solo CPU, nessun modello, nessuna GPU; niente commit):
  .venv/Scripts/python.exe -X utf8 scripts/dev_senza_nome.py \\
      --domande data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl \\
      --domande data/synth/dev-p3-luna-luna-dev8/dev-p3-luna-luna-dev8.jsonl \\
      [--out-dir data/synth/dev-senza-nome] [--prefisso-qid sn-]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sistema_finale import DocBM25  # noqa: E402  (solo numpy: nessun modello, nessuna GPU)

DOCUMENTI_CSV = RADICE / "data" / "splits" / "documents.csv"
ESTRATTI = RADICE / "data" / "extracted"
OUT_DEFAULT = RADICE / "data" / "synth" / "dev-senza-nome"
SEME = 20261126
SOGLIA_CORTA = 25
SOGLIA_RISPOSTA_CORTA = 40
ALIAS_NOME = {"dev-p2r1.v1": "dev-p2r1", "dev-p3-luna-luna-dev8": "dev-lunadev"}

PAGINA_RE = re.compile(r"\[\[pagina \d+\]\]")
FORME_SOCIETARIE = {
    "spa", "s.p.a", "inc", "group", "holding", "plc", "ltd", "corp", "corporation",
    "srl", "s.r.l", "sa", "ag", "nv", "n.v", "co", "llc", "gmbh",
}
PAROLE_COMUNI = set(
    """
    dati della delle degli dello dell nella nelle negli nei sono essere come quale quali quanto
    quanti quante quando dove anche questo questa questi queste tutto tutti tutte dopo prima nuovo
    nuova anno anni bilancio relazione rapporto annuale gruppo società azienda documento centro nord
    sud italia italiana italiano divisione settore mercato sistema servizi prodotti manuale scheda
    tecnica guida uso governo governance sostenibilità presentazione ricerca contratto politica
    risultati valore totale the and for from with that this which what when where how many much
    about into over under between during their these those there have has been were will would
    could should other annual report reports group holding company companies bank financial global
    international italian italy sustainability investor investors presentation research sector market
    markets trends section table page data results product products system services service manual
    user guide technical sheet datasheet governance policy board directors electronics
    semiconductors pharmaceuticals professional consolidated integrated statement statements shares
    value year years percentage total net sales revenue revenues
    """.split()
)
PREPOSIZIONI = r"(?:di|del|della|dei|delle|degli|dello|dal|dalla|da|a|con|per|presso|of|by|from|for|at)"
TESTE_SOGGETTO = {
    "documento", "document", "società", "azienda", "impresa", "gruppo", "emittente", "company",
    "issuer", "group",
}
FUNZIONALI = set(
    """
    quale quali qual quanto quanti quante quando come cosa dove perché perche chi che in nel nella
    nei nelle negli secondo per di da il lo la gli le i un una uno sono dell della dei dal sul sulla
    tra fra con al alla a e o ed se questo questa questi queste what which when where how who why
    according the an is are does do did was were for from of to at by on and or if this that its it
    their her his please entro
    """.split()
)
TIPI_DOCUMENTO = {
    "rapporto", "report", "annual", "relazione", "bilancio", "manuale", "manual", "scheda",
    "sostenibilità", "sostenibilita", "sustainability", "governance", "investor", "presentation",
    "contratto", "consolidato", "consolidated", "integrato", "integrated", "datasheet", "brochure",
}
# residuo grammaticale: parola-funzione isolata (preceduta da spazio) a fine frase o prima di
# punteggiatura; "S.p.A.", "RC800-A?" e "stand-by?" non sono parole-funzione
TESTE_DANGLING = re.compile(
    r"(?i)(?:^|(?<=\s))(?:di|del|della|dei|nel|nella|nei|per|da|dal|dalla|con|presso|a|of|for|by|at"
    r"|from|the|in|an|il|lo|la|gli|le|un|una|sul|sulla|secondo)\s*(?:[,;:?!)]|\.|[-–—](?=\s|$)|$)"
)


# ----------------------------------------------------------------------------- utilita' testo

def _norm(s: str) -> str:
    """Normalizzazione per il confronto: minuscolo, apostrofi unificati, spazi singoli."""
    return re.sub(r"\s+", " ", s.replace("’", "'").lower()).strip()


def _leggi_documenti() -> dict[str, dict]:
    with DOCUMENTI_CSV.open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def _testo_documento(doc_id: str) -> str | None:
    p = ESTRATTI / doc_id / "text.txt"
    return p.read_text("utf-8", errors="ignore") if p.is_file() else None


def _titolo(doc_id: str) -> str:
    """Prime 3 righe non vuote del testo, saltando i marcatori ``[[pagina N]]``."""
    p = ESTRATTI / doc_id / "text.txt"
    if not p.is_file():
        return ""
    righe: list[str] = []
    with p.open(encoding="utf-8", errors="ignore") as f:
        for riga in f:
            s = riga.strip()
            if not s or PAGINA_RE.fullmatch(s):
                continue
            righe.append(s)
            if len(righe) == 3:
                break
    return " ".join(righe)


def _pulisci(testo: str, originale: str) -> str:
    """Spazi e punteggiatura doppi, maiuscola iniziale se la domanda originale l'aveva."""
    s = re.sub(r"(['‘’\"«“])\s*(['’‘\"»”])", "", testo)  # virgolette rimaste vuote dopo il nome
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"\s+([,;:?!.])", r"\1", s)
    s = re.sub(r"([,;])(\s*[,;])+", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = s.strip(" ,;:").strip()
    if s[:1].islower() and originale[:1].isupper():
        s = s[:1].upper() + s[1:]
    return s


# ----------------------------------------------------------------------------- varianti del nome

def varianti(emittente: str) -> list[tuple[str, str]]:
    """Varianti (testo, tipo) del nome, dalla piu' lunga. Tipi: intero, senza_forme, parola, acronimo."""
    em = " ".join((emittente or "").split())
    if not em:
        return []
    nucleo_tok = [t for t in em.split(" ") if t.lower().rstrip(".,") not in FORME_SOCIETARIE]
    nucleo = " ".join(nucleo_tok) or em
    out: dict[str, str] = {}
    out.setdefault(em, "intero")
    if nucleo != em:
        out.setdefault(nucleo, "senza_forme")
    for w in re.findall(r"\w+", nucleo):
        if len(w) >= 4 and w.lower() not in PAROLE_COMUNI:
            out.setdefault(w, "parola")
        elif 2 <= len(w) <= 3 and w.isupper() and w.lower() not in PAROLE_COMUNI:
            out.setdefault(w, "acronimo")
    # sigla delle iniziali per nomi con almeno tre parole maiuscole ("Monte dei Paschi di Siena" -> MPS)
    maiuscole = [t for t in nucleo_tok if t[:1].isupper()]
    if len(maiuscole) >= 3:
        out.setdefault("".join(t[0] for t in maiuscole).upper(), "iniziali")
    return sorted(out.items(), key=lambda kv: -len(kv[0]))


def _pezzo(v: str) -> str:
    """Regex di una variante: spazi flessibili, ``Endress+Hauser`` con o senza spazi attorno al ``+``."""
    parti = []
    for p in re.split(r"(\s+|\+)", v):
        if not p:
            continue
        if p == "+":
            parti.append(r"\s*\+\s*")
        elif p.isspace():
            parti.append(r"\s+")
        else:
            parti.append(re.escape(p))
    return "".join(parti)


PREP_ART = {
    "nel", "nella", "nei", "nelle", "negli", "sul", "sulla", "presso", "di", "del", "della", "dei",
    "delle", "degli", "da", "dal", "dalla", "per", "of", "for", "by", "at", "from", "in", "the", "a",
    "an", "il", "la", "lo", "gli", "le", "un", "una",
}


# prefisso generico "Gruppo X" / "Group X" (il nome e' X); possessivo "'s", oppure "’" tipografico nudo
# (l'apostrofo ASCII nudo puo' essere una virgoletta di chiusura: non si tocca)
PREFISSO_GRUPPO = r"(?:(?:gruppo|group)\s+)?"
POSSESSIVO = r"(?:['’]s|’)"


# forma societaria subito dopo il nome intero ("Cementir Holding N.V.", "Diasorin S.p.A.")
SUFFISSO_FORME = (
    r"(?:\s+(?:N\.V\.?|S\.p\.A\.?|S\.A\.?|SpA|S\.r\.l\.?|Inc\.?|Group|Holding|Plc|Ltd\.?|Corp\.?"
    r"|Corporation))*"
)


def _stadio(alt: str, con_forme: bool = False) -> dict:
    """Regex di uno stadio (nomi interi oppure parole): attribuzione, possessivo, nome nudo."""
    nome = rf"{PREFISSO_GRUPPO}(?P<core>{alt})" + (SUFFISSO_FORME if con_forme else "")
    return {
        "in_poss": re.compile(rf"(?<!\w)(?P<pref>in\s+)(?P<nome>{nome}){POSSESSIVO}(?!\w)", re.I),
        "prep": re.compile(
            rf"(?<!\w)(?:{PREPOSIZIONI})\s+(?:(?:the|il|la|lo|gli|le|i)\s+)?(?P<nome>{nome})"
            rf"(?:{POSSESSIVO})?(?!\w)",
            re.I,
        ),
        "dell": re.compile(rf"(?<!\w)dell['’]\s*(?P<nome>{nome})(?:{POSSESSIVO})?(?!\w)", re.I),
        "poss": re.compile(rf"(?<!\w)(?P<nome>{nome}){POSSESSIVO}(?!\w)", re.I),
        "nudo": re.compile(rf"(?<!\w)(?P<nome>{nome})(?!\w)", re.I),
    }


def _rimuovi(rx: re.Pattern, testo: str, mods: list[str]) -> str:
    """Toglie il sintagma; con il prefisso ``in`` lo conserva (si toglie solo il nome)."""

    def rep(m: re.Match) -> str:
        if not m.group("core")[:1].isupper():
            return m.group(0)
        pref = m.groupdict().get("pref") or ""
        mods.append("rimosso '" + " ".join(m.group(0)[len(pref):].split()) + "'")
        return pref if pref else " "

    return rx.sub(rep, testo)


def _sostituisci(rx: re.Pattern, testo: str, lingua: str, mods: list[str]) -> str:
    """Occorrenze residue: soggetto generico dove la frase non regge, altrimenti rimozione."""
    it = lingua == "it"
    out: list[str] = []
    ultimo = 0
    for m in rx.finditer(testo):
        if not m.group("core")[:1].isupper():
            continue
        out.append(testo[ultimo : m.start()])
        prima = "".join(out)
        nome = " ".join(m.group("nome").split())
        succ = testo[m.end() :].lstrip()[:1]
        inizio = prima.rstrip() == "" or prima.rstrip()[-1] in ".?!:"
        parola = re.search(r"(\w+)\s*$", prima)
        testa = parola.group(1).lower() if parola else ""
        soggetto = inizio or (testa in TESTE_SOGGETTO and (not succ or succ in ",;:?!)"))
        prossima = re.match(r"\s*(\w+)", testo[m.end() :])
        pross = prossima.group(1).lower() if prossima else ""
        if soggetto:
            if inizio:
                sost = "La società" if it else "The company"
            else:
                sost = "la società" if it else "the company"
            out.append(sost)
            mods.append(f"sostituito '{nome}' con '{sost}'")
        elif parola and testa in PREP_ART and pross in PREP_ART:
            # "nel <nome> nel 2025": si toglie anche la preposizione, che resterebbe doppia
            out[:] = [prima[: parola.start(1)] + " "]
            mods.append(f"rimosso '{parola.group(1)} {nome}'")
        else:
            out.append(" ")
            mods.append(f"rimosso '{nome}'")
        ultimo = m.end()
    out.append(testo[ultimo:])
    return "".join(out)


class Nome:
    """Regole di rimozione del nome di un emittente. Il nome conta solo se la prima lettera e' maiuscola.

    Due stadi: prima il nome intero (e senza forme societarie), poi parole e acronimi, cosi' che
    "Monte dei Paschi di Siena" non venga spezzato in "dei Paschi" e "di Siena".
    """

    def __init__(self, emittente: str) -> None:
        self.varianti = varianti(emittente)
        self.alt: str | None = None
        self.tutti: re.Pattern | None = None
        self.stadi: list[dict] = []
        if not self.varianti:
            return
        self.alt = "|".join(f"(?:{_pezzo(v)})" for v, _ in self.varianti)
        self.tutti = re.compile(rf"(?<!\w)(?P<nome>{PREFISSO_GRUPPO}(?P<core>{self.alt}))(?!\w)", re.I)
        for gruppo, con_forme in (
            ([v for v, k in self.varianti if k in ("intero", "senza_forme")], True),
            ([v for v, k in self.varianti if k in ("parola", "acronimo", "iniziali")], False),
        ):
            if gruppo:
                self.stadi.append(_stadio("|".join(f"(?:{_pezzo(v)})" for v in gruppo), con_forme))

    def contiene(self, testo: str) -> bool:
        if self.tutti is None:
            return False
        return any(m.group("core")[:1].isupper() for m in self.tutti.finditer(testo))

    def senza_nome(self, domanda: str, lingua: str) -> tuple[str, list[str]]:
        if not self.stadi:
            return domanda, []
        mods: list[str] = []
        t = domanda
        for st in self.stadi:
            t = _rimuovi(st["in_poss"], t, mods)
            t = _rimuovi(st["prep"], t, mods)
            t = _rimuovi(st["dell"], t, mods)
            t = _rimuovi(st["poss"], t, mods)
            t = _sostituisci(st["nudo"], t, lingua, mods)
        if not mods:
            return domanda, []
        return _pulisci(t, domanda), mods


def _sospetta(nuova: str, modificata: bool) -> tuple[bool, bool]:
    """(criterio dello spec, residuo grammaticale) per una domanda modificata."""
    if not modificata:
        return False, False
    criterio = len(nuova) < SOGLIA_CORTA or not nuova.rstrip().endswith("?")
    return criterio, TESTE_DANGLING.search(nuova) is not None


# ----------------------------------------------------------------------------- ambiguita'

def _ambiguita(recs: list[dict], dev_ids: set[str], meta: dict[str, dict]) -> list[dict]:
    """Per ogni domanda: l'oro compare nel proprio documento? In quali altri documenti?

    Candidati: tutti i 51 dev, e i documenti estratti con la stessa coppia (tipo, lingua).
    Un documento e' letto una sola volta, in streaming.
    """
    n = len(recs)
    per_chiave: dict[tuple, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(recs):
        if r["chiave"] is not None:
            per_chiave[r["chiave"]].append(i)
    stesso: list[list[str]] = [[] for _ in range(n)]
    altro: list[list[str]] = [[] for _ in range(n)]
    propria = [False] * n
    docs = sorted(d for d in set(meta) | dev_ids if (ESTRATTI / d / "text.txt").is_file())
    for d in docs:
        raw = _testo_documento(d)
        if raw is None:
            continue
        testo = _norm(PAGINA_RE.sub(" ", raw))
        cand: set[int] = set()
        if d in dev_ids:
            cand.update(range(n))
        if d in meta:
            cand.update(per_chiave.get((meta[d].get("tipo"), meta[d].get("lingua")), []))
        g_d = meta.get(d, {}).get("gruppo")
        for i in cand:
            r = recs[i]
            if not r["gold"]:
                continue
            if r["doc"] == d:
                if r["gold"] in testo:
                    propria[i] = True
                continue
            if r["gold"] in testo:
                (stesso if (g_d is not None and g_d == r["gruppo"]) else altro)[i].append(d)
    esiti = []
    for i, r in enumerate(recs):
        esiti.append(
            {
                "ambigua": bool(stesso[i] or altro[i]),
                "solo_stesso_gruppo": bool(stesso[i]) and not altro[i],
                "con_altro_gruppo": bool(altro[i]),
                "propria": propria[i],
                "match_stesso_gruppo": stesso[i],
                "match_altro_gruppo": altro[i],
            }
        )
    return esiti


# ----------------------------------------------------------------------------- prior BM25

def _ristretto(pieno: DocBM25, ids: list[str]) -> DocBM25:
    """Indice BM25 sugli stessi documenti ``ids``: postings filtrate, L/avg/idf ricalcolati come nella classe."""
    keep = set(ids)
    r = DocBM25.__new__(DocBM25)
    r.L = {d: pieno.L[d] for d in ids}
    r.docs = sorted(r.L)
    r.pos = {d: i for i, d in enumerate(r.docs)}
    r.avg = sum(r.L.values()) / len(r.L)
    r.post = collections.defaultdict(dict)
    for w, p in pieno.post.items():
        sub = {d: f for d, f in p.items() if d in keep}
        if sub:
            r.post[w] = sub
    n = len(r.docs)
    r.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in r.post.items()}
    return r


def _esiti_prior(bm: DocBM25, coppie: list[tuple[str, str]]) -> list[tuple[bool, bool, bool]]:
    """Per ogni (doc oro, domanda): (top-1 corretto, top-3 corretto, punteggio tutto zero)."""
    out = []
    for gold, q in coppie:
        sc = bm.punteggi(q)
        ordine = np.argsort(-sc, kind="stable")[: min(3, len(sc))]
        top = [bm.docs[i] for i in ordine]
        out.append((bool(top and top[0] == gold), gold in top, bool(sc.max() <= 0)))
    return out


def _riepilogo_prior(esiti: list[tuple[bool, bool, bool]]) -> dict:
    n = len(esiti)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "top1": round(sum(e[0] for e in esiti) / n, 4),
        "top3": round(sum(e[1] for e in esiti) / n, 4),
        "senza_punteggio_tutti_zero": sum(e[2] for e in esiti),
    }


# ----------------------------------------------------------------------------- residui

def _identificatori(domanda: str, titolo: str) -> tuple[list[str], list[str]]:
    """Parole capitalizzate >= 4 lettere presenti nel titolo; parole capitalizzate di tipo documento."""
    parole_titolo = {w.lower() for w in re.findall(r"\w+", titolo) if len(w) >= 4}
    dal_titolo, di_tipo = [], []
    for w in re.findall(r"\w+", domanda):
        if not w[:1].isupper():
            continue
        lw = w.lower()
        if len(w) >= 4 and lw in parole_titolo:
            dal_titolo.append(w)
        if lw in TIPI_DOCUMENTO:
            di_tipo.append(w)
    return sorted(set(dal_titolo)), sorted(set(di_tipo))


def _sintagmi(domanda: str) -> set[str]:
    """Sintagmi di 1-3 parole capitalizzate consecutive (escluse le parole funzionali iniziali)."""
    out: set[str] = set()
    corsa: list[str] = []
    for t in re.findall(r"\w+", domanda) + [""]:
        if t[:1].isupper() and t.lower() not in FUNZIONALI:
            corsa.append(t)
            continue
        for k in (1, 2, 3):
            for i in range(len(corsa) - k + 1):
                s = " ".join(corsa[i : i + k])
                if len(s) >= 3:
                    out.add(s)
        corsa = []
    return out


def _foglie(obj, percorso: str = ""):
    """Tutte le stringhe annidate, con il percorso (escluse le chiavi di testo principali)."""
    escluse = {"question", "question_originale", "answer_text", "qid", "qid_originale", "doc_id"}
    if isinstance(obj, str):
        yield percorso, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if percorso == "" and k in escluse:
                continue
            yield from _foglie(v, f"{percorso}.{k}" if percorso else k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _foglie(v, percorso + "[]")


# ----------------------------------------------------------------------------- I/O

def _scrivi_jsonl(path: Path, righe: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in righe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _conteggi(voci: list[dict]) -> dict:
    n = len(voci)
    modificate = sum(1 for v in voci if v["mods"])
    sospette_spec = sum(1 for v in voci if v["sospetta_spec"])
    residui = sum(1 for v in voci if v["residuo"])
    sospette = sum(1 for v in voci if v["nuova"]["senza_nome_sospetta"])
    ambigue = sum(1 for v in voci if v["amb"]["ambigua"])
    pulite = sum(
        1 for v in voci if not v["nuova"]["senza_nome_ambigua"] and not v["nuova"]["senza_nome_sospetta"]
    )
    return {
        "domande": n,
        "modificate": modificate,
        "invariate": n - modificate,
        "sospette_criterio_spec": sospette_spec,
        "sospette_residuo_grammaticale": residui,
        "sospette_totale": sospette,
        "ambigue": ambigue,
        "ambigue_solo_stesso_gruppo": sum(1 for v in voci if v["amb"]["solo_stesso_gruppo"]),
        "ambigue_con_altro_gruppo": sum(1 for v in voci if v["amb"]["con_altro_gruppo"]),
        "pulite": pulite,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domande", action="append", required=True, metavar="JSONL",
                   help="dev set da rendere senza nome (ripetibile)")
    p.add_argument("--out-dir", default=str(OUT_DEFAULT), help="cartella di output (default: %(default)s)")
    p.add_argument("--prefisso-qid", default="sn-", help="prefisso del nuovo qid (default: %(default)s)")
    a = p.parse_args(argv)
    t0 = time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = _leggi_documenti()
    dev_ids = {d for d, r in meta.items() if r.get("split") == "dev"}

    # 1. lettura dei dev set e rimozione del nome
    print("[1/5] rimozione del nome dalle domande", flush=True)
    file_in: list[tuple[str, list[dict]]] = []
    for f in a.domande:
        pth = Path(f) if Path(f).is_file() else RADICE / f
        if not pth.is_file():
            raise SystemExit(f"dev set non trovato: {f}")
        nome_file = pth.name.removesuffix(".jsonl")
        base = ALIAS_NOME.get(nome_file, nome_file.replace(".", "-"))
        righe = [json.loads(x) for x in pth.read_text(encoding="utf-8").splitlines() if x.strip()]
        file_in.append((base, righe))
    bases = [b for b, _ in file_in]
    if len(set(bases)) != len(bases):
        raise SystemExit(f"nomi di output duplicati: {bases}")

    nomi: dict[str, Nome] = {}

    def nome_di(doc_id: str) -> Nome:
        if doc_id not in nomi:
            nomi[doc_id] = Nome(meta.get(doc_id, {}).get("emittente", ""))
        return nomi[doc_id]

    voci: list[dict] = []
    for base, righe in file_in:
        for r in righe:
            lingua = "en" if r.get("lingua") == "en" else "it"
            dom, mods = nome_di(r["doc_id"]).senza_nome(r["question"], lingua)
            sosp, resid = _sospetta(dom, bool(mods))
            nr = dict(r)
            nr["qid"] = a.prefisso_qid + r["qid"]
            nr["qid_originale"] = r["qid"]
            nr["question_originale"] = r["question"]
            nr["question"] = dom
            nr["senza_nome_modifiche"] = mods
            nr["senza_nome_sospetta"] = bool(sosp or resid)
            nr["senza_nome_ambigua"] = False
            voci.append({"file": base, "orig": r, "nuova": nr, "mods": mods,
                         "sospetta_spec": sosp, "residuo": resid, "amb": None})
    if len({v["nuova"]["qid"] for v in voci}) != len(voci):
        raise SystemExit("qid nuovi duplicati: il prefisso non rende univoci i qid")

    # 2. ambiguita' (streaming sui documenti)
    print(f"[2/5] ambiguita' ({len(voci)} domande, documenti letti uno alla volta)", flush=True)
    recs = []
    for v in voci:
        m = meta.get(v["orig"]["doc_id"], {})
        recs.append({
            "doc": v["orig"]["doc_id"],
            "gold": _norm(v["orig"].get("answer_text") or ""),
            "gruppo": m.get("gruppo"),
            "chiave": (m.get("tipo"), m.get("lingua")) if m else None,
            "tipo": v["orig"].get("type"),
        })
    esiti = _ambiguita(recs, dev_ids, meta)
    for v, e in zip(voci, esiti):
        v["amb"] = e
        v["nuova"]["senza_nome_ambigua"] = e["ambigua"]

    # 3. file di output
    print("[3/5] scrittura dei dev set senza nome", flush=True)
    for base in bases:
        righe_b = [v["nuova"] for v in voci if v["file"] == base]
        _scrivi_jsonl(out / f"{base}-senza-nome.jsonl", righe_b)
        pulite = [x for x in righe_b if not x["senza_nome_ambigua"] and not x["senza_nome_sospetta"]]
        _scrivi_jsonl(out / f"{base}-senza-nome-pulito.jsonl", pulite)
    ambigue_json = {
        "conteggio": _conteggi(voci),
        "ambigue": [
            {
                "qid": v["nuova"]["qid"],
                "qid_originale": v["nuova"]["qid_originale"],
                "file": v["file"],
                "doc_id": v["orig"]["doc_id"],
                "tipo": v["orig"].get("type"),
                "gruppo": recs[i]["gruppo"],
                "risposta_corta": len(v["orig"].get("answer_text") or "") < SOGLIA_RISPOSTA_CORTA,
                "match_stesso_gruppo": v["amb"]["match_stesso_gruppo"],
                "match_altro_gruppo": v["amb"]["match_altro_gruppo"],
            }
            for i, v in enumerate(voci)
            if v["amb"]["ambigua"]
        ],
    }
    (out / "ambigue.json").write_text(
        json.dumps(ambigue_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4. prior BM25 con e senza nome (indice di tutti i documenti e ristretto ai 51 dev)
    print("[4/5] prior BM25: indice su tutti i documenti estratti (una volta sola)", flush=True)
    pieno = DocBM25(ESTRATTI)
    dev_disp = sorted(d for d in dev_ids if d in pieno.pos)
    if len(dev_disp) != len(dev_ids):
        print(f"ATTENZIONE: dev senza testo estratto: {sorted(dev_ids - set(dev_disp))}", flush=True)
    ristretto = _ristretto(pieno, dev_disp)
    print(f"      indice pieno: {len(pieno.docs)} documenti; ristretto: {len(ristretto.docs)}", flush=True)
    fuga: dict[str, dict] = {}
    for nome_pool, bm in (("tutti_i_documenti", pieno), ("dev51", ristretto)):
        fuga[nome_pool] = {}
        for variante in ("con_nome", "senza_nome"):
            testi = [v["orig"]["question"] if variante == "con_nome" else v["nuova"]["question"] for v in voci]
            coppie = [(v["orig"]["doc_id"], t) for v, t in zip(voci, testi)]
            esiti_p = _esiti_prior(bm, coppie)
            fuga[nome_pool][variante] = {
                "totale": _riepilogo_prior(esiti_p),
                **{b: _riepilogo_prior([e for e, v in zip(esiti_p, voci) if v["file"] == b]) for b in bases},
            }
        print(f"      {nome_pool}: top-1 con nome "
              f"{fuga[nome_pool]['con_nome']['totale']['top1']} -> senza nome "
              f"{fuga[nome_pool]['senza_nome']['totale']['top1']}", flush=True)

    # 5. residui, campi annidati, esempi, controlli.json
    print("[5/5] residui e controlli", flush=True)
    titoli: dict[str, str] = {}
    n_forti = n_titolo = n_tipo = n_forti_mod = 0
    ngrammi: collections.Counter = collections.Counter()
    ngrammi_titolo: collections.Counter = collections.Counter()
    residui_emittente: list[dict] = []
    for v in voci:
        d = v["orig"]["doc_id"]
        if d not in titoli:
            titoli[d] = _titolo(d)
        dom = v["nuova"]["question"]
        dal_titolo, di_tipo = _identificatori(dom, titoli[d])
        if dal_titolo or di_tipo:
            n_forti += 1
            n_forti_mod += bool(v["mods"])
        n_titolo += bool(dal_titolo)
        n_tipo += bool(di_tipo)
        sint = _sintagmi(dom)
        ngrammi.update(sint)
        tl = titoli[d].lower()
        ngrammi_titolo.update(s for s in sint if s.lower() in tl)
        if nome_di(d).contiene(dom):
            residui_emittente.append({"qid": v["nuova"]["qid"], "domanda": dom})
    top30 = [
        {"sintagma": s, "domande": c, "nel_titolo_del_proprio_documento": ngrammi_titolo.get(s, 0)}
        for s, c in sorted(ngrammi.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    ]

    campi_con_nome: collections.Counter = collections.Counter()
    for v in voci:
        nome = nome_di(v["orig"]["doc_id"])
        if nome.alt is None:
            continue
        for percorso, s in _foglie(v["orig"]):
            if nome.contiene(s):
                campi_con_nome[percorso] += 1

    esempi_pool = [v for v in voci if v["mods"]]
    campione = random.Random(SEME).sample(esempi_pool, min(10, len(esempi_pool)))
    esempi = [
        {"qid": v["nuova"]["qid"], "qid_originale": v["nuova"]["qid_originale"],
         "originale": v["orig"]["question"], "senza_nome": v["nuova"]["question"],
         "modifiche": v["mods"]}
        for v in campione
    ]

    controlli = {
        "parametri": {"domande": a.domande, "out_dir": str(out), "prefisso_qid": a.prefisso_qid,
                      "seme_esempi": SEME, "soglia_corta": SOGLIA_CORTA,
                      "soglia_risposta_corta": SOGLIA_RISPOSTA_CORTA},
        "conteggio_modifiche": {"totale": _conteggi(voci),
                                **{b: _conteggi([v for v in voci if v["file"] == b]) for b in bases}},
        "fuga_prior_bm25": fuga,
        "residui": {
            "domande_senza_nome": len(voci),
            "con_identificatore_forte": n_forti,
            "di_cui_modificate": n_forti_mod,
            "con_parola_del_titolo": n_titolo,
            "con_parola_di_tipo_documento": n_tipo,
            "sintagmi_top30": top30,
            "emittente_ancora_presente": len(residui_emittente),
            "emittente_ancora_presente_esempi": residui_emittente[:20],
        },
        "ambiguita": {
            "risposta_nel_proprio_documento": {
                "ok": sum(1 for r, e in zip(recs, esiti) if r["gold"] and e["propria"]),
                "non_ok": sum(1 for r, e in zip(recs, esiti) if r["gold"] and not e["propria"]),
                "qid_non_ok": [v["nuova"]["qid"] for v, r, e in zip(voci, recs, esiti)
                               if r["gold"] and not e["propria"]][:50],
                "senza_risposta_testuale": sum(1 for r in recs if not r["gold"]),
            },
            "ambigue": ambigue_json["conteggio"]["ambigue"],
            "ambigue_con_risposta_corta": sum(1 for x in ambigue_json["ambigue"] if x["risposta_corta"]),
            "ambigue_per_tipo": dict(collections.Counter(x["tipo"] for x in ambigue_json["ambigue"])),
        },
        "campi_annidati_con_nome_originale": dict(campi_con_nome),
        "varianti_per_documento": {
            d: {"emittente": meta.get(d, {}).get("emittente", ""),
                "varianti": [[t, k] for t, k in nome_di(d).varianti]}
            for d in sorted({v["orig"]["doc_id"] for v in voci})
        },
        "stoplist_parole_comuni": sorted(PAROLE_COMUNI),
        "esempi": esempi,
        "secondi": round(time.time() - t0, 1),
    }
    (out / "controlli.json").write_text(json.dumps(controlli, ensure_ascii=False, indent=2), encoding="utf-8")

    # riepilogo a video
    c = controlli["conteggio_modifiche"]
    print("\n=== (3) CONTEGGIO MODIFICHE ===")
    for k, val in c["totale"].items():
        print(f"  {k}: {val}")
    print("\n=== (1) FUGA: top-1 / top-3 del prior ===")
    for nome_pool in ("tutti_i_documenti", "dev51"):
        for variante in ("con_nome", "senza_nome"):
            r = fuga[nome_pool][variante]["totale"]
            print(f"  {nome_pool:17s} {variante:10s} n={r['n']} top1={r['top1']} top3={r['top3']} "
                  f"tutti_zero={r['senza_punteggio_tutti_zero']}")
    print("\n=== (1) RESIDUI nelle domande senza nome ===")
    print(f"  con identificatore forte (parola del titolo o tipo di documento): {n_forti} "
          f"(di cui modificate: {n_forti_mod})")
    print(f"  con parola del titolo: {n_titolo}; con parola di tipo documento: {n_tipo}")
    print(f"  emittente ancora presente: {len(residui_emittente)}")
    print("  30 sintagmi residui piu' frequenti (domande; di cui nel titolo del proprio documento):")
    for x in top30:
        print(f"    {x['domande']:4d}  {x['nel_titolo_del_proprio_documento']:4d}  {x['sintagma']}")
    print("\n=== (2) AMBIGUITA' ===")
    amb = controlli["ambiguita"]["risposta_nel_proprio_documento"]
    print(f"  oro nel proprio documento: ok={amb['ok']} non_ok={amb['non_ok']} "
          f"senza_testo={amb['senza_risposta_testuale']}")
    print(f"  ambigue: {c['totale']['ambigue']} (solo stesso gruppo: {c['totale']['ambigue_solo_stesso_gruppo']}, "
          f"con altro gruppo: {c['totale']['ambigue_con_altro_gruppo']}); "
          f"con risposta corta (<{SOGLIA_RISPOSTA_CORTA}): {controlli['ambiguita']['ambigue_con_risposta_corta']}")
    print(f"  pulite: {c['totale']['pulite']}")
    print("\n=== ESEMPI (seme fisso) ===")
    for e in esempi:
        print(f"- [{e['qid']}]\n    orig: {e['originale']}\n    sn:   {e['senza_nome']}")
    print(f"\ncampi annidati con nome: {dict(campi_con_nome)}")
    print(f"file scritti in {out} ({controlli['secondi']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
