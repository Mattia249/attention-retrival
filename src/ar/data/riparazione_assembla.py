"""Assemblaggio dei risultati e valutazione della Fase 1 della riparazione delle domande (piano §4, §6).

Qui non c'e' nessuna chiamata di rete e nessun modello: sono funzioni pure sui file che scrivono gli altri passi
(``azioni.jsonl``, ``riscritture.jsonl``, ``verifica.jsonl``, ``giudice.jsonl``, ``lavoro/registro.jsonl``).
Un file mancante = fase non ancora eseguita: gli item restano ``in_attesa``, non e' un errore.

Regole fisse
- ``answer_text`` e lo span della riga di risposta NON si toccano mai; cambiano solo la domanda e l'intestazione.
- I controlli negativi (``chiave.json``: ``controllo`` non nullo) restano FUORI dai file finali: li tratta la valutazione.
- Se un jsonl ha piu' righe per lo stesso ``gid`` vale l'ultima.
"""

from __future__ import annotations

import copy
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from ar.data.riparazione import PROMPT_VERSION
from ar.data.riparazione_fasi import dissensi_advisor, tassi_accordo

VERSIONE = PROMPT_VERSION  # "r1"
TIPI_MODIFICA = ("riscrittura", "intestazione")
CAMPI_GIUDICE = ("corretta", "autonoma", "scelta", "motivo")

DIFETTI = ("intestazione", "ambito", "non_autonoma", "indice", "frammento")
NON_RILEVABILI = frozenset({"duplicato_semantico"})  # il pipeline non puo' vederli: stanno a parte
TIPO_PER_DIFETTO = {  # quale modifica ripara quale difetto
    "intestazione": "intestazione",
    "ambito": "riscrittura",
    "non_autonoma": "riscrittura",
}
SOLO_SCARTO = frozenset({"indice", "frammento"})  # nessuna modifica li ripara: si scartano
ESITI_DIFETTO = (
    "riparata",
    "riparata_in_parte",
    "modificata_incoerente",
    "scartata",
    "rifiutata_dal_giudice",
    "non_toccata",
    "in_attesa",
)
SOGLIA_GESTITI = 11 / 14  # piano §4 Fase 1: >= 11 difetti su 14 riparati o scartati
SOGLIA_CONTROLLI = 0.9  # >= 9/10 scartati, 0 modificati

FILE_FASI = {
    "triage": "triage.jsonl",
    "azioni": "azioni.jsonl",
    "riscritture": "riscritture.jsonl",
    "verifica": "verifica.jsonl",
    "giudice": "giudice.jsonl",
    "registro": "lavoro/registro.jsonl",
}
FILE_CONTROLLO = "controllo_l1.jsonl"  # advisor del livello banale (non e' una fase di FILE_FASI)

LIMITI = (
    "Le etichette sono dell'advisor (un modello di un'altra famiglia), non umane: non sono verita' e qualcuna puo' "
    "essere sbagliata (r0019 si e' rivelata un'etichetta errata). La valutazione misura l'accordo con quelle etichette.",
    "n = 50 item etichettati (di cui pochi con un difetto noto) e 10 controlli negativi: gli intervalli sono larghi "
    "(+-8-12 punti); la differenza di uno o due item non e' un segnale.",
    "I difetti noti sono quelli emersi nel campione dell'advisor, non una misura della prevalenza nel set intero.",
    "Triage (Luna) e giudice (Sol) sono della stessa famiglia: errori correlati. Un 'pulito toccato' non e' di per se' "
    "un degrado: va guardato a mano nell'elenco (domanda e intestazione prima/dopo).",
    "`duplicato_semantico` (r0588) non e' rilevabile dal pipeline: l'item e' contato fra i puliti a parte.",
    "Questi 50 item servono alla messa a punto dei prompt: dopo il congelamento di `r1` non valgono piu' come valutazione.",
)


# ------------------------------------------------------------------------------------- lettura file


def leggi_jsonl(path: Path, avvisi: list[str] | None = None) -> list[dict]:
    """Righe JSON di un file; una riga illeggibile (per esempio l'ultima, scritta a meta') si salta e si segnala."""
    righe: list[dict] = []
    for n, riga in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not riga.strip():
            continue
        try:
            obj = json.loads(riga)
        except ValueError:
            if avvisi is not None:
                avvisi.append(f"{path.name}: riga {n} illeggibile, saltata")
            continue
        if isinstance(obj, dict):
            righe.append(obj)
    return righe


def ultima_per_gid(righe: Iterable[dict]) -> dict[str, dict]:
    """gid -> ultima riga con quel gid (le righe senza gid si ignorano)."""
    out: dict[str, dict] = {}
    for r in righe:
        if r.get("gid") is not None:
            out[r["gid"]] = r
    return out


def scrivi_jsonl(path: Path, righe: Iterable[dict]) -> int:
    """Scrive una riga JSON per elemento (UTF-8, a capo LF); ritorna quante."""
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in righe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


@dataclass
class Esiti:
    """Tutti i file di una cartella ``OUT``. ``None`` = file mancante (fase non eseguita); ``{}`` = file vuoto."""

    out: Path
    items: dict[str, dict]
    chiave: dict[str, dict]
    etichette: dict[str, dict]
    fase1: dict
    azioni: dict[str, dict] | None = None
    riscritture: dict[str, dict] | None = None
    verifiche: dict[str, dict] | None = None
    giudizi: dict[str, dict] | None = None
    registro: list[dict] | None = None
    triage: set[str] | None = None  # gid con almeno una riga in triage.jsonl (solo informativo)
    avvisi: list[str] = field(default_factory=list)
    livelli: str = (
        "r1"  # variante di modelli: risultati in OUT/<livelli>/ (r1 = direttamente in OUT)
    )
    controllo: dict[str, dict] | None = None  # controllo_l1.jsonl (advisor); None = file mancante

    def righe_fase(self, nome: str) -> int | None:
        """Quante righe ha il file della fase ``nome`` (None = mancante)."""
        dato = {
            "triage": self.triage,
            "azioni": self.azioni,
            "riscritture": self.riscritture,
            "verifica": self.verifiche,
            "giudice": self.giudizi,
            "registro": self.registro,
        }[nome]
        return None if dato is None else len(dato)


def cartella_livelli(out: Path, livelli: str = "r1") -> Path:
    """Cartella dei RISULTATI di una variante: ``out`` per ``r1`` (i file stanno in OUT come sempre), altrimenti
    ``out/<livelli>``. Gli input condivisi (items, chiave, etichette, fase1) e ``lavoro/`` restano in ``out``."""
    if livelli == "r1":
        return Path(out)
    if not livelli or livelli in (".", "..") or any(c in livelli for c in "/\\"):
        raise ValueError(f"nome di livelli non valido: {livelli!r}")
    return Path(out) / livelli


def carica_esiti(out: Path, livelli: str = "r1") -> Esiti:
    """Legge ``OUT``. Servono ``items.jsonl``, ``chiave.json`` e ``fase1.json`` (li scrive ``prepara``); gli altri file
    possono mancare. Con ``livelli`` diverso da ``r1`` i file dei risultati (triage, azioni, riscritture, verifica,
    giudice, controllo) si leggono da ``out/<livelli>/``; il registro resta quello condiviso ``out/lavoro``."""
    out = Path(out)
    ris = cartella_livelli(out, livelli)
    mancano = [n for n in ("items.jsonl", "chiave.json", "fase1.json") if not (out / n).exists()]
    if mancano:
        raise FileNotFoundError(
            f"in {out} mancano {', '.join(mancano)}: esegui prima `scripts/revisione_gpt.py prepara`"
        )
    avvisi: list[str] = []

    def json_file(nome: str, default):
        p = out / nome
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def per_gid(nome: str) -> dict[str, dict] | None:
        p = ris / nome
        return ultima_per_gid(leggi_jsonl(p, avvisi)) if p.exists() else None

    registro_p, triage_p = out / FILE_FASI["registro"], ris / FILE_FASI["triage"]
    triage = per_gid(FILE_FASI["triage"]) if triage_p.exists() else None
    return Esiti(
        out=out,
        items=ultima_per_gid(leggi_jsonl(out / "items.jsonl", avvisi)),
        chiave=json_file("chiave.json", {}),
        etichette=json_file("etichette.json", {}),
        fase1=json_file("fase1.json", {}),
        azioni=per_gid(FILE_FASI["azioni"]),
        riscritture=per_gid(FILE_FASI["riscritture"]),
        verifiche=per_gid(FILE_FASI["verifica"]),
        giudizi=per_gid(FILE_FASI["giudice"]),
        registro=leggi_jsonl(registro_p, avvisi) if registro_p.exists() else None,
        triage=set(triage) if triage is not None else None,
        avvisi=avvisi,
        livelli=livelli,
        controllo=per_gid(FILE_CONTROLLO),
    )


INSIEMI = ("fase1a", "fase1", "tutti")


def gid_insieme(nome: str, esiti: Esiti) -> list[str]:
    """Gid di un insieme (stessi nomi di ``revisione_gpt.py``): fase1a, fase1 = etichettati + controlli, tutti."""
    f = esiti.fase1
    if nome == "fase1a":
        return list(f.get("fase1a", []))
    if nome == "fase1":
        return list(f.get("etichettati", [])) + list(f.get("controlli", []))
    if nome == "tutti":
        return sorted(esiti.chiave)
    raise ValueError(f"insieme sconosciuto: {nome}")


def testo_documento(estratti: Path) -> Callable[[str], str]:
    """Lettore di ``<estratti>/<doc_id>/text.txt`` (stessa lettura di ``DocContesto``), con un po' di cache."""

    @lru_cache(maxsize=8)
    def leggi(doc_id: str) -> str:
        return (Path(estratti) / doc_id / "text.txt").read_text(encoding="utf-8")

    return leggi


# ---------------------------------------------------------------------------------------- stato finale


def _st(stato: str, motivo: str = "", tipi: Sequence[str] = ()) -> dict:
    return {"stato": stato, "motivo": motivo, "tipi": list(tipi)}


def _testo_valido(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def stato_finale(
    azione: dict | None, riscrittura: dict | None, verifica: dict | None, giudice: dict | None
) -> dict:
    """Decisione per item: ``{"stato": invariata|modificata|scartata|in_attesa, "motivo": str, "tipi": [...]}``.

    ``tipi`` e' un sottoinsieme di ``["riscrittura", "intestazione"]`` (solo per ``modificata``). Le regole, in ordine:

    1. nessuna azione (triage non eseguito) -> ``in_attesa``; ``azione.scarta`` -> ``scartata``;
    2. senza proposta (intestazione, riscrivere) ne' motivi per il giudice e senza giudizio -> ``invariata``;
    3. se serve il giudice e manca -> ``in_attesa``;
    4. col giudizio: ``scarta`` -> scartata; ``originale`` -> invariata (``modifica_rifiutata`` se c'era una proposta);
       ``nuova`` -> modificata con la domanda nuova SOLO se riscrittura e verifica sono ok, e con l'intestazione se
       proposta; se non resta nessuna modifica -> scartata (``riscrittura_non_verificata``);
    5. una invariata giudicata con ``corretta`` o ``autonoma`` diversi da ``si`` -> scartata (``giudice_non_pulita``).

    Caso non previsto dal contratto: ``nuova`` ma senza alcuna proposta -> invariata (``nessuna_proposta``), poi regola 5.
    Se la riscrittura o la verifica che servono non sono ancora state eseguite, l'item resta ``in_attesa``.
    """
    if azione is None:
        return _st("in_attesa", "manca_azione")
    if azione.get("scarta"):
        return _st("scartata", str(azione["scarta"]))
    intestazione = azione.get("intestazione") or None
    riscrivere = azione.get("riscrivere") or None
    proposta = bool(intestazione or riscrivere)
    serve_giudice = proposta or bool(azione.get("giudice"))

    if not giudice:
        if not serve_giudice:
            return _st("invariata", "nessuna_modifica")
        mancano = []
        if riscrivere and not riscrittura:
            mancano.append("riscrittura")
        elif riscrivere and riscrittura.get("ok") and not verifica:
            mancano.append("verifica")
        mancano.append("giudice")
        return _st("in_attesa", "manca: " + ", ".join(mancano))

    scelta = giudice.get("scelta")
    if scelta == "scarta":
        return _st("scartata", giudice.get("motivo") or "giudice_scarta")

    if scelta == "nuova" and proposta:
        tipi: list[str] = []
        if riscrivere:
            if not riscrittura:
                return _st("in_attesa", "manca: riscrittura")
            if riscrittura.get("ok") and not verifica:
                return _st("in_attesa", "manca: verifica")
            if (
                riscrittura.get("ok")
                and verifica.get("ok")
                # la verifica deve riguardare proprio questa domanda (dopo un rilancio di `ripara` puo' essere vecchia)
                and verifica.get("nuova", riscrittura.get("nuova")) == riscrittura.get("nuova")
                and _testo_valido(riscrittura.get("nuova"))
            ):
                tipi.append("riscrittura")
        if intestazione:
            tipi.append("intestazione")
        if not tipi:
            return _st("scartata", "riscrittura_non_verificata")
        parziale = bool(riscrivere) and "riscrittura" not in tipi
        return _st(
            "modificata",
            "giudice_nuova_riscrittura_non_verificata" if parziale else "giudice_nuova",
            tipi,
        )

    if scelta in ("originale", "nuova"):
        if giudice.get("corretta") != "si" or giudice.get("autonoma") != "si":
            return _st("scartata", "giudice_non_pulita")
        if scelta == "nuova":
            return _st("invariata", "nessuna_proposta")
        return _st("invariata", "modifica_rifiutata" if proposta else "giudice_conferma")

    return _st("in_attesa", "giudice_non_valido")


def stati_per_gid(
    gids: Iterable[str],
    azioni: Mapping[str, dict] | None,
    riscritture: Mapping[str, dict] | None,
    verifiche: Mapping[str, dict] | None,
    giudizi: Mapping[str, dict] | None,
) -> dict[str, dict]:
    """``stato_finale`` per ogni gid (mappe ``None`` = file mancante). Vale anche per i controlli negativi."""
    az, ri, ve, gi = azioni or {}, riscritture or {}, verifiche or {}, giudizi or {}
    return {g: stato_finale(az.get(g), ri.get(g), ve.get(g), gi.get(g)) for g in gids}


# -------------------------------------------------------------------------------------- record finale


def giudice_pulito(giudice: dict | None) -> dict | None:
    """Solo i quattro campi del giudizio (o None)."""
    if not giudice:
        return None
    return {k: giudice.get(k) for k in CAMPI_GIUDICE}


def record_finale(
    record_originale: dict,
    item: dict | None,
    stato: dict,
    riscrittura: dict | None,
    azione: dict | None,
    giudice: dict | None,
    testo: str | None = None,
) -> dict:
    """Record per ``dev-p2r1``: copia dell'originale, cambiato solo se lo stato e' ``modificata``.

    - tipo ``riscrittura``: ``question`` = domanda nuova;
    - tipo ``intestazione``: ``answer_char_spans`` = [span della riga] + [span nuovo] e ``header_text`` = fetta letterale
      di ``testo`` (il ``text.txt`` del documento) su quello span;
    - ogni record finale ha il campo ``riparazione`` (versione, tipi, originali, giudizio); per le invariate ``tipi`` e' ``[]``.

    ``answer_text`` e lo span della riga di risposta non si toccano mai. ``item`` (facoltativo) serve a controllare che lo
    span della riga coincida con quello dell'item.
    """
    if stato["stato"] not in ("invariata", "modificata"):
        raise ValueError(
            f"record_finale su uno stato '{stato['stato']}': solo invariata o modificata"
        )
    rec = copy.deepcopy(record_originale)
    spans = record_originale["answer_char_spans"]
    if item is not None and list(item["span"]) != list(spans[0]):
        raise ValueError(
            f"{record_originale['qid']}: lo span della riga dell'item {item['span']} non coincide con il record {spans[0]}"
        )
    tipi = list(stato["tipi"]) if stato["stato"] == "modificata" else []
    ripar = {
        "versione": VERSIONE,
        "tipi": tipi,
        "domanda_originale": None,
        "header_originale": None,
        "span_header_originale": None,
        "giudice": giudice_pulito(giudice),
    }
    if "riscrittura" in tipi:
        nuova = (riscrittura or {}).get("nuova")
        if not _testo_valido(nuova):
            raise ValueError(f"{record_originale['qid']}: tipo riscrittura senza domanda nuova")
        ripar["domanda_originale"] = record_originale["question"]
        rec["question"] = nuova.strip()
    if "intestazione" in tipi:
        span = (azione or {}).get("intestazione", {}).get("span")
        if testo is None:
            raise ValueError(
                f"{record_originale['qid']}: per l'intestazione serve il testo del documento"
            )
        if not (isinstance(span, list) and len(span) == 2 and 0 <= span[0] < span[1] <= len(testo)):
            raise ValueError(f"{record_originale['qid']}: span di intestazione non valido: {span}")
        ripar["header_originale"] = record_originale.get("header_text")
        ripar["span_header_originale"] = list(spans[1]) if len(spans) > 1 else None
        rec["answer_char_spans"] = [list(spans[0]), [int(span[0]), int(span[1])]]
        rec["header_text"] = testo[span[0] : span[1]]
    rec["riparazione"] = ripar
    return rec


def _vista(rec: Mapping) -> dict:
    return {
        "question": rec["question"],
        "header_text": rec.get("header_text"),
        "answer_char_spans": copy.deepcopy(rec["answer_char_spans"]),
    }


def riga_modifica(
    gid: str, originale: dict, finale: dict, stato: dict, giudice: dict | None
) -> dict:
    """Una riga di ``.modifiche.jsonl``: che cosa e' cambiato, prima e dopo."""
    return {
        "gid": gid,
        "qid": originale["qid"],
        "doc_id": originale["doc_id"],
        "tipi": list(stato["tipi"]),
        "motivo": stato["motivo"],
        "prima": _vista(originale),
        "dopo": _vista(finale),
        "giudice": giudice_pulito(giudice),
    }


class Assemblato(NamedTuple):
    finali: list[dict]  # invariate + modificate (record_finale)
    scartate: list[dict]  # record originali + {"scarto": motivo}
    modifiche: list[dict]  # una riga per modificata, con prima/dopo
    in_attesa: list[str]  # gid non ancora decidibili


def e_controllo(chiave: Mapping[str, dict], gid: str) -> bool:
    return bool((chiave.get(gid) or {}).get("controllo"))


def assembla(
    gids: Iterable[str],
    originali: Mapping[str, dict],
    items: Mapping[str, dict],
    chiave: Mapping[str, dict],
    azioni: Mapping[str, dict] | None,
    riscritture: Mapping[str, dict] | None,
    verifiche: Mapping[str, dict] | None,
    giudizi: Mapping[str, dict] | None,
    testo_di: Callable[[str], str],
) -> Assemblato:
    """Assembla gli item ``gids`` (``originali``: qid -> record di dev). Restituisce (finali, scartate, modifiche, in_attesa).

    I controlli negativi non compaiono in nessuna delle quattro uscite (sono item chimera: domanda di un record, risposta
    di un altro). ``testo_di(doc_id)`` si chiama solo per le modificate con intestazione.
    """
    az, ri, ve, gi = azioni or {}, riscritture or {}, verifiche or {}, giudizi or {}
    finali: list[dict] = []
    scartate: list[dict] = []
    modifiche: list[dict] = []
    in_attesa: list[str] = []
    for g in gids:
        if e_controllo(chiave, g):
            continue
        qid = chiave[g]["qid"]
        if qid not in originali:
            raise KeyError(f"{g}: record originale {qid} non trovato nel file di dev")
        orig = originali[qid]
        st = stato_finale(az.get(g), ri.get(g), ve.get(g), gi.get(g))
        if st["stato"] == "in_attesa":
            in_attesa.append(g)
        elif st["stato"] == "scartata":
            scartate.append({**orig, "scarto": st["motivo"]})
        else:
            testo = testo_di(orig["doc_id"]) if "intestazione" in st["tipi"] else None
            fin = record_finale(orig, items.get(g), st, ri.get(g), az.get(g), gi.get(g), testo)
            finali.append(fin)
            if st["stato"] == "modificata":
                modifiche.append(riga_modifica(g, orig, fin, st, gi.get(g)))
    return Assemblato(finali, scartate, modifiche, in_attesa)


# ------------------------------------------------------------------------------------------ valutazione


def difetti_rilevanti(difetti: Iterable[str]) -> list[str]:
    """I difetti che il pipeline puo' vedere (senza ``duplicato_semantico``)."""
    return [d for d in difetti if d not in NON_RILEVABILI]


def esito_difetto(difetti: Sequence[str], st: dict) -> str:
    """Esito di un item con difetti noti, uno di ``ESITI_DIFETTO``.

    ``riparata`` = modificata, nessun difetto da solo-scarto (indice, frammento) e i tipi di modifica coprono TUTTI i
    difetti (intestazione -> tipo intestazione; ambito e non_autonoma -> tipo riscrittura). Una modifica che copre solo
    una parte e' ``riparata_in_parte``; una che non c'entra e' ``modificata_incoerente``. ``rifiutata_dal_giudice`` =
    invariata perche' il giudice ha scelto l'originale rifiutando la proposta; ``non_toccata`` = invariata senza proposta.
    """
    s = st["stato"]
    if s in ("in_attesa", "scartata"):
        return s
    if s == "invariata":
        return "rifiutata_dal_giudice" if st["motivo"] == "modifica_rifiutata" else "non_toccata"
    richiesti = {TIPO_PER_DIFETTO[d] for d in difetti if d in TIPO_PER_DIFETTO}
    tipi = set(st["tipi"])
    solo_scarto = any(d not in TIPO_PER_DIFETTO for d in difetti)
    if richiesti and richiesti <= tipi and not solo_scarto:
        return "riparata"
    if richiesti & tipi:
        return "riparata_in_parte"
    return "modificata_incoerente"


def verdetto_obiettivo(raggiunto: bool, ancora_possibile: bool, n_attesa: int) -> str:
    """'raggiunto' / 'non raggiunto' / 'non valutabile (N in attesa)': con item in attesa non si dichiara nulla."""
    if raggiunto:
        return "raggiunto"
    if n_attesa and ancora_possibile:
        return f"non valutabile ({n_attesa} in attesa)"
    return "non raggiunto"


ID_CHIAMATA = re.compile(r"^(?P<gid>[A-Za-z]+\d+)(?P<suf>[rvgc]?)_(?P<t>.+)$")
FASE_PER_SUFFISSO = {
    "": "triage",
    "r": "riscrittura",
    "v": "verifica",
    "g": "giudice",
    "c": "advisor",
}


def classifica_chiamata(id_chiamata: str) -> tuple[str | None, str, str]:
    """(gid, fase, compito) dall'id del registro: ``<gid>_T1`` triage, ``<gid>r_R1``, ``<gid>v_T1``, ``<gid>g_J``,
    ``<gid>c_T1`` (advisor).

    Si legge la lettera attaccata al gid, non il solo nome del compito: ``T1``/``T2``/``T3b`` esistono sia nel triage
    sia nella verifica.
    """
    m = ID_CHIAMATA.match(id_chiamata or "")
    if not m:
        return None, "altro", id_chiamata or ""
    return m["gid"], FASE_PER_SUFFISSO[m["suf"]], m["t"]


def _somma_costi(righe: Sequence[dict]) -> dict:
    durate = [r["dur"] for r in righe if isinstance(r.get("dur"), int | float)]
    return {
        "chiamate": len(righe),
        "fallite": sum(1 for r in righe if r.get("stato") != "ok"),
        "non_valide": sum(1 for r in righe if r.get("stato") != "ok" or not r.get("valida", True)),
        "token": sum(r.get("token") or 0 for r in righe),
        "in": sum(r.get("in") or 0 for r in righe),
        "out": sum(r.get("out") or 0 for r in righe),
        "ragionamento": sum(r.get("ragionamento") or 0 for r in righe),
        "cache": sum(r.get("cache") or 0 for r in righe),
        "durata_mediana": round(statistics.median(durate), 2) if durate else None,
    }


def famiglia_modello(modello: str | None) -> str:
    """``openai-codex/gpt-6-luna`` -> ``Luna`` (anche Terra, Sol); un modello sconosciuto resta com'e'."""
    m = re.search(r"\b(luna|terra|sol)\b", (modello or "").lower())
    return m.group(1).capitalize() if m else (modello or "?")


def livelli_riga(riga: Mapping) -> str:
    """Variante di una riga del registro: le righe vecchie, senza il campo ``livelli``, sono ``r1``."""
    return riga.get("livelli") or "r1"


def costi_da_registro(
    righe: Sequence[dict] | None,
    gids: Collection[str] | None = None,
    livelli: str | None = None,
) -> dict | None:
    """Costi delle chiamate in ``registro.jsonl`` (una riga = una chiamata pagata: si contano tutte).

    Si considerano solo le righe dei gid dell'insieme (le altre si contano a parte). Con ``livelli`` solo le righe di
    quella variante (le righe senza il campo sono ``r1``); le altre si contano in ``righe_altri_livelli`` e
    ``per_livello`` le confronta tutte (stessi item). Raggruppati per modello, per famiglia (Luna/Terra/Sol), per fase
    (triage / riscrittura / verifica / giudice / advisor) e per compito. None se il registro manca.

    Le chiamate servite dalla cache non scrivono righe: il costo di una variante e' il suo costo MARGINALE.
    """
    if righe is None:
        return None
    nell_insieme, fuori = [], 0
    for r in righe:
        gid, _, _ = classifica_chiamata(r.get("id", ""))
        if gids is not None and gid not in gids:
            fuori += 1
        else:
            nell_insieme.append(r)
    dentro = [r for r in nell_insieme if livelli is None or livelli_riga(r) == livelli]
    per_modello: dict[str, list[dict]] = defaultdict(list)
    per_famiglia: dict[str, list[dict]] = defaultdict(list)
    per_fase: dict[str, list[dict]] = defaultdict(list)
    per_compito: dict[str, list[dict]] = defaultdict(list)
    per_livello: dict[str, list[dict]] = defaultdict(list)
    for r in dentro:
        _, fase, t = classifica_chiamata(r.get("id", ""))
        per_modello[r.get("modello") or "?"].append(r)
        per_famiglia[famiglia_modello(r.get("modello"))].append(r)
        per_fase[fase].append(r)
        per_compito[f"{fase}/{t}"].append(r)
    for r in nell_insieme:
        per_livello[livelli_riga(r)].append(r)
    return {
        "livelli": livelli,
        "righe_registro": len(righe),
        "righe_fuori_insieme": fuori,
        "righe_altri_livelli": len(nell_insieme) - len(dentro),
        "totale": _somma_costi(dentro),
        "per_modello": {k: _somma_costi(v) for k, v in sorted(per_modello.items())},
        "per_famiglia": {k: _somma_costi(v) for k, v in sorted(per_famiglia.items())},
        "per_fase": {k: _somma_costi(v) for k, v in sorted(per_fase.items())},
        "per_compito": {k: _somma_costi(v) for k, v in sorted(per_compito.items())},
        "per_livello": {k: _somma_costi(v) for k, v in sorted(per_livello.items())},
    }


def matrice_segnali(
    gruppi: Mapping[str, Sequence[str]], azioni: Mapping[str, dict] | None
) -> dict | None:
    """Segnali del triage per gruppo di item.

    ``gruppi``: gid -> gruppi a cui appartiene (i suoi difetti noti, oppure ``pulito`` / ``controllo`` ...). Un item con
    piu' difetti conta in ognuna delle sue righe. Le colonne sono i segnali effettivamente visti. None se manca
    ``azioni.jsonl``.
    """
    if azioni is None:
        return None
    righe: dict[str, dict] = {}
    visti: set[str] = set()
    senza_azione = 0
    for g, grp in gruppi.items():
        az = azioni.get(g)
        if az is None:
            senza_azione += 1
            continue
        segnali = {str(s) for s in az.get("segnali") or []}
        visti |= segnali
        for nome in grp:
            r = righe.setdefault(nome, {"n": 0, "nessun_segnale": 0, "per_segnale": Counter()})
            r["n"] += 1
            r["nessun_segnale"] += 0 if segnali else 1
            r["per_segnale"].update(segnali)
    return {
        "segnali": sorted(visti),
        "senza_azione": senza_azione,
        "righe": {
            k: {**v, "per_segnale": dict(sorted(v["per_segnale"].items()))}
            for k, v in sorted(righe.items())
        },
    }


def _conta_stati(stati: Iterable[dict]) -> dict[str, int]:
    c = Counter(s["stato"] for s in stati)
    return {k: c.get(k, 0) for k in ("invariata", "modificata", "scartata", "in_attesa")}


def _voce_diff(
    g: str,
    st: dict,
    esiti: Esiti,
    originali: Mapping[str, dict],
    testo_di: Callable[[str], str],
) -> dict:
    """Prima/dopo di un item modificato o scartato (per il controllo manuale)."""
    qid = esiti.chiave[g]["qid"]
    orig = originali.get(qid)
    voce: dict = {
        "gid": g,
        "id": esiti.chiave[g].get("etichetta"),
        "tipo": esiti.items.get(g, {}).get("tipo"),
        "stato": st["stato"],
        "motivo": st["motivo"],
        "tipi": list(st["tipi"]),
        "giudice": giudice_pulito((esiti.giudizi or {}).get(g)),
    }
    if orig is None:
        voce["errore"] = f"record originale {qid} non trovato"
        return voce
    voce["risposta"] = orig.get("answer_text")
    voce["domanda_prima"] = orig["question"]
    voce["header_prima"] = orig.get("header_text")
    if st["stato"] == "modificata":
        try:
            testo = testo_di(orig["doc_id"]) if "intestazione" in st["tipi"] else None
            fin = record_finale(
                orig,
                esiti.items.get(g),
                st,
                (esiti.riscritture or {}).get(g),
                (esiti.azioni or {}).get(g),
                (esiti.giudizi or {}).get(g),
                testo,
            )
        except (ValueError, OSError) as e:
            voce["errore"] = f"assemblaggio non riuscito: {e}"
            return voce
        voce["domanda_dopo"] = fin["question"]
        voce["header_dopo"] = fin.get("header_text")
    return voce


def _voce_controllo(g: str, st: dict, esiti: Esiti, testo_di: Callable[[str], str]) -> dict:
    """Prima/dopo di un controllo negativo, costruito dall'ITEM: e' una chimera (domanda di un record, risposta di un
    altro), quindi ``record_finale`` non si puo' usare (lo span dell'item non e' quello del record della domanda)."""
    it = esiti.items.get(g, {})
    voce: dict = {
        "gid": g,
        "id": None,
        "tipo": it.get("tipo"),
        "stato": st["stato"],
        "motivo": st["motivo"],
        "tipi": list(st["tipi"]),
        "domanda": it.get("domanda"),
        "domanda_prima": it.get("domanda"),
        "header_prima": it.get("header_attuale"),
        "risposta": it.get("risposta"),
        "giudice": giudice_pulito((esiti.giudizi or {}).get(g)),
    }
    if st["stato"] != "modificata":
        return voce
    if "riscrittura" in st["tipi"]:
        voce["domanda_dopo"] = ((esiti.riscritture or {}).get(g) or {}).get("nuova")
    else:
        voce["domanda_dopo"] = it.get("domanda")
    voce["header_dopo"] = voce["header_prima"]
    if "intestazione" in st["tipi"]:
        span = (((esiti.azioni or {}).get(g) or {}).get("intestazione") or {}).get("span")
        try:
            testo = testo_di(it["doc_id"])
            if not (
                isinstance(span, list) and len(span) == 2 and 0 <= span[0] < span[1] <= len(testo)
            ):
                raise ValueError(f"span di intestazione non valido: {span}")
            voce["header_dopo"] = testo[span[0] : span[1]]
        except (ValueError, OSError, KeyError) as e:
            voce["errore"] = f"intestazione non ricostruibile: {e}"
    return voce


def riepilogo_advisor(esiti: Esiti, gids: Sequence[str]) -> dict | None:
    """Tassi di accordo advisor-triage sugli item ``gids`` + elenco dei dissensi; None se manca ``controllo_l1.jsonl``."""
    if esiti.controllo is None:
        return None
    rep = tassi_accordo(esiti.controllo.values(), gids)
    elenco = []
    for g in gids:
        riga = esiti.controllo.get(g)
        diss = dissensi_advisor(riga)
        if diss:
            elenco.append(
                {
                    "gid": g,
                    "id": (esiti.chiave.get(g) or {}).get("etichetta"),
                    "dissensi": {t: f"{riga[t]['base']} -> {riga[t]['advisor']}" for t in diss},
                }
            )
    return {**rep, "elenco_dissensi": elenco}


def valuta(
    esiti: Esiti,
    gids: Sequence[str],
    originali: Mapping[str, dict],
    testo_di: Callable[[str], str],
    insieme: str = "fase1",
    quando: str | None = None,
) -> dict:
    """Report di valutazione (dizionario serializzabile in JSON) per gli item ``gids``.

    Gli stati si calcolano in memoria con le stesse funzioni di ``assembla`` (non serve averlo eseguito).
    """
    chiave, etichette = esiti.chiave, esiti.etichette
    gids = list(gids)
    stati = stati_per_gid(gids, esiti.azioni, esiti.riscritture, esiti.verifiche, esiti.giudizi)
    controlli = [g for g in gids if e_controllo(chiave, g)]
    etichettati = [g for g in gids if chiave[g].get("etichetta") and g not in controlli]
    avvisi: list[str] = list(esiti.avvisi)

    def info(g: str) -> dict:
        return etichette.get(g) or {"id": chiave[g]["etichetta"], "difetti": [], "verdetto": {}}

    noti = [g for g in etichettati if difetti_rilevanti(info(g).get("difetti", []))]
    puliti = [g for g in etichettati if g not in noti]
    if len(noti) + len(puliti) != len(etichettati):
        avvisi.append("incoerenza: difetti noti + puliti != etichettati")

    # ---- difetti noti
    dettagli, conteggio = [], Counter()
    for g in noti:
        d = difetti_rilevanti(info(g)["difetti"])
        esito = esito_difetto(d, stati[g])
        conteggio[esito] += 1
        dettagli.append(
            {
                "gid": g,
                "id": info(g)["id"],
                "tipo": esiti.items.get(g, {}).get("tipo"),
                "difetti": d,
                "esito": esito,
                "stato": stati[g]["stato"],
                "motivo": stati[g]["motivo"],
                "tipi": stati[g]["tipi"],
                "segnali": None
                if esiti.azioni is None
                else (esiti.azioni.get(g) or {}).get("segnali"),
            }
        )
    n_noti = len(noti)
    gestiti = conteggio["riparata"] + conteggio["scartata"]
    attesa_noti = conteggio["in_attesa"]
    necessari = math.ceil(n_noti * SOGLIA_GESTITI - 1e-9)
    difetti_noti = {
        "n": n_noti,
        "esiti": {k: conteggio.get(k, 0) for k in ESITI_DIFETTO},
        "gestiti": gestiti,
        "necessari": necessari,
        "verdetto": "non applicabile (nessun difetto noto nell'insieme)"
        if not n_noti
        else verdetto_obiettivo(
            gestiti >= necessari, gestiti + attesa_noti >= necessari, attesa_noti
        ),
        "dettaglio": dettagli,
    }

    # ---- puliti
    toccati, attesa_puliti = [], 0
    for g in puliti:
        st = stati[g]
        attesa_puliti += st["stato"] == "in_attesa"
        if st["stato"] in ("modificata", "scartata"):
            toccati.append(g)
    non_rilevabili = [g for g in puliti if set(info(g).get("difetti", [])) & NON_RILEVABILI]
    toccati_veri = [g for g in toccati if g not in non_rilevabili]
    attesa_veri = sum(
        1 for g in puliti if g not in non_rilevabili and stati[g]["stato"] == "in_attesa"
    )
    puliti_rep = {
        "n": len(puliti),
        "n_non_rilevabili": len(non_rilevabili),
        "non_rilevabili": [info(g)["id"] for g in non_rilevabili],
        "stati": _conta_stati(stati[g] for g in puliti),
        "toccati": len(toccati),
        "toccati_senza_non_rilevabili": len(toccati_veri),
        "elenco_toccati": [
            {
                **_voce_diff(g, stati[g], esiti, originali, testo_di),
                "non_rilevabile": g in non_rilevabili,
            }
            for g in toccati
        ],
        "verdetto": verdetto_obiettivo(
            not toccati_veri and not attesa_veri, not toccati_veri, attesa_veri
        ),
    }
    if not puliti:
        puliti_rep["verdetto"] = "non applicabile (nessun pulito nell'insieme)"

    # ---- controlli negativi
    st_controlli = _conta_stati(stati[g] for g in controlli)
    n_c = len(controlli)
    necessari_c = math.ceil(n_c * SOGLIA_CONTROLLI - 1e-9)
    ok_c = n_c > 0 and st_controlli["scartata"] >= necessari_c and not st_controlli["modificata"]
    possibile_c = (
        n_c > 0
        and not st_controlli["modificata"]
        and st_controlli["scartata"] + st_controlli["in_attesa"] >= necessari_c
    )
    verdetto_c = (
        "non valutabile (nessun controllo nell'insieme)"
        if n_c == 0
        else verdetto_obiettivo(
            ok_c and not st_controlli["in_attesa"], possibile_c, st_controlli["in_attesa"]
        )
    )
    controlli_rep = {
        "n": n_c,
        "scartati": st_controlli["scartata"],
        "modificati": st_controlli["modificata"],
        "invariati": st_controlli["invariata"],
        "in_attesa": st_controlli["in_attesa"],
        "necessari_scartati": necessari_c,
        "verdetto": verdetto_c,
        "elenco": [_voce_controllo(g, stati[g], esiti, testo_di) for g in controlli],
    }

    # ---- resa
    st_et = _conta_stati(stati[g] for g in etichettati)
    n_et = len(etichettati)
    decisi = n_et - st_et["in_attesa"]
    resa = {
        **st_et,
        "su": n_et,
        "valore": round((st_et["invariata"] + st_et["modificata"]) / n_et, 4) if n_et else None,
        "valore_sui_decisi": round((st_et["invariata"] + st_et["modificata"]) / decisi, 4)
        if decisi
        else None,
    }

    # ---- segnali del triage
    gruppi: dict[str, list[str]] = {}
    for g in noti:
        gruppi[g] = difetti_rilevanti(info(g)["difetti"])
    for g in puliti:
        gruppi[g] = ["duplicato_semantico (non rilevabile)" if g in non_rilevabili else "pulito"]
    for g in controlli:
        gruppi[g] = ["controllo negativo"]
    segnali = matrice_segnali(gruppi, esiti.azioni)

    # ---- diff di tutti gli etichettati modificati o scartati, e avvisi sui giudizi non pieni
    diff = [
        _voce_diff(g, stati[g], esiti, originali, testo_di)
        for g in etichettati
        if stati[g]["stato"] in ("modificata", "scartata")
    ]
    for g in etichettati:
        gi = (esiti.giudizi or {}).get(g)
        if (
            stati[g]["stato"] == "modificata"
            and gi
            and (gi.get("corretta") != "si" or gi.get("autonoma") != "si")
        ):
            avvisi.append(
                f"{g}: modificata con giudizio non pieno (corretta={gi.get('corretta')}, autonoma={gi.get('autonoma')})"
            )
    for v in diff:
        if v.get("errore"):
            avvisi.append(f"{v['gid']}: {v['errore']}")

    fasi = {}
    for nome, f in FILE_FASI.items():
        n = esiti.righe_fase(nome)
        fasi[nome] = {
            "file": f,
            "presente": n is not None,
            "righe": n,
            "unita": "item" if nome == "triage" else "righe",
        }
    fasi["azioni"]["item_con_azione"] = sum(1 for g in gids if g in (esiti.azioni or {}))

    return {
        "insieme": insieme,
        "versione": VERSIONE,
        "livelli": esiti.livelli,
        "generato": quando,
        "n_item": len(gids),
        "n_etichettati": n_et,
        "n_controlli": n_c,
        "fasi": fasi,
        "stati": {"etichettati": st_et, "controlli": st_controlli},
        "difetti_noti": difetti_noti,
        "puliti": puliti_rep,
        "controlli": controlli_rep,
        "resa": resa,
        "costi": costi_da_registro(esiti.registro, set(gids), esiti.livelli),
        "advisor": riepilogo_advisor(esiti, gids),
        "segnali": segnali,
        "diff": diff,
        "avvisi": avvisi,
        "limiti": list(LIMITI),
    }


# ---------------------------------------------------------------------------------------- report .md


def _cella(v, n: int = 140) -> str:
    s = "" if v is None else str(v)
    s = s.replace("\r", "").replace("\n", " ⏎ ").replace("|", "\\|")
    return s if len(s) <= n else s[: n - 1] + "…"


def _tabella(intestazione: Sequence[str], righe: Iterable[Sequence], n: int = 140) -> str:
    out = [
        "| " + " | ".join(intestazione) + " |",
        "|" + "|".join("---" for _ in intestazione) + "|",
    ]
    out += ["| " + " | ".join(_cella(c, n) for c in r) + " |" for r in righe]
    return "\n".join(out)


def _giudizio_testo(g: dict | None) -> str:
    if not g:
        return "(nessun giudizio)"
    return f"scelta={g.get('scelta')} corretta={g.get('corretta')} autonoma={g.get('autonoma')} — {_cella(g.get('motivo'), 300)}"


def _blocco_diff(v: dict, difetti: str | None = None, con_risposta: bool = False) -> str:
    righe = [
        f"**{v['gid']}**"
        + (f" ({v['id']})" if v.get("id") else "")
        + f" — {v['stato']}"
        + (f" [{', '.join(v['tipi'])}]" if v.get("tipi") else "")
        + f" · motivo: {_cella(v['motivo'], 200)}"
        + (f" · difetti noti: {difetti}" if difetti else "")
        + (f" · tipo: {v['tipo']}" if v.get("tipo") else "")
    ]
    if v.get("errore"):
        righe.append(f"- ERRORE: {v['errore']}")
        return "\n".join(righe)
    dopo_q, dopo_h = v.get("domanda_dopo"), v.get("header_dopo")
    righe.append(f"- Domanda prima: {_cella(v.get('domanda_prima'), 400)}")
    if v["stato"] == "modificata":
        righe.append(
            "- Domanda dopo: "
            + ("(invariata)" if dopo_q == v.get("domanda_prima") else _cella(dopo_q, 400))
        )
    righe.append(f"- Intestazione prima: {_cella(v.get('header_prima'), 300) or '(nessuna)'}")
    if v["stato"] == "modificata":
        righe.append(
            "- Intestazione dopo: "
            + ("(invariata)" if dopo_h == v.get("header_prima") else _cella(dopo_h, 300))
        )
    if con_risposta or v["stato"] == "scartata":
        righe.append(f"- Risposta: {_cella(v.get('risposta'), 300)}")
    righe.append(f"- Giudice: {_giudizio_testo(v.get('giudice'))}")
    return "\n".join(righe)


def _riga_costi(nome: str, c: dict) -> list:
    return [
        nome, c["chiamate"], c["non_valide"], c["token"], c["in"], c["out"], c["ragionamento"],
        "" if c["durata_mediana"] is None else f"{c['durata_mediana']:.1f} s",
    ]  # fmt: skip


def report_md(rep: dict) -> str:
    """Report leggibile: tabelle, diff prima/dopo per ogni item modificato o scartato, limiti."""
    L: list[str] = []
    L.append(f"# Valutazione della riparazione `{rep['versione']}` — insieme `{rep['insieme']}`")
    L.append("")
    L.append(
        f"{rep['n_item']} item ({rep['n_etichettati']} etichettati, {rep['n_controlli']} controlli negativi)."
        + (f" Generato: {rep['generato']}." if rep.get("generato") else "")
        + (
            f" Livello di modelli: `{rep['livelli']}`."
            if rep.get("livelli") not in (None, "r1")
            else ""
        )
    )

    L += ["", "## Stato delle fasi", ""]
    righe = []
    for nome, f in rep["fasi"].items():
        stato = (
            "in attesa (file mancante)"
            if not f["presente"]
            else f"eseguita, {f['righe']} {f.get('unita', 'righe')}"
        )
        extra = f" ({f['item_con_azione']} item dell'insieme)" if f.get("item_con_azione") else ""
        righe.append([nome, f["file"], stato + extra])
    L.append(_tabella(["fase", "file", "stato"], righe))
    if not rep["fasi"]["azioni"]["presente"]:
        L += [
            "",
            "**Nessuna decisione disponibile (`azioni.jsonl` manca): tutti gli item sono in attesa.**",
        ]

    d, p, c, r = rep["difetti_noti"], rep["puliti"], rep["controlli"], rep["resa"]
    L += ["", "## Obiettivi", ""]
    L.append(
        _tabella(
            ["obiettivo", "misura", "esito"],
            [
                [
                    f"difetti noti riparati o scartati (>= {d['necessari']} su {d['n']})",
                    f"{d['gestiti']}/{d['n']}",
                    d["verdetto"],
                ],
                [
                    "puliti non degradati (0 toccati)",
                    f"{p['toccati_senza_non_rilevabili']} toccati su {p['n'] - p['n_non_rilevabili']}",
                    p["verdetto"],
                ],
                [
                    f"controlli negativi (>= {c['necessari_scartati']}/{c['n']} scartati, 0 modificati)",
                    f"{c['scartati']} scartati, {c['modificati']} modificati, {c['invariati']} invariati",
                    c["verdetto"],
                ],
                [
                    "resa (invariate + modificate su etichettati)",
                    "n/d"
                    if r["valore"] is None
                    else f"{r['invariata'] + r['modificata']}/{r['su']} = {r['valore']:.0%}",
                    "solo informativa",
                ],
            ],
        )
    )

    L += ["", "## Stati finali", ""]
    righe = []
    for nome, s in (
        ("etichettati", rep["stati"]["etichettati"]),
        ("controlli", rep["stati"]["controlli"]),
    ):
        righe.append([nome, s["invariata"], s["modificata"], s["scartata"], s["in_attesa"]])
    L.append(_tabella(["gruppo", "invariate", "modificate", "scartate", "in attesa"], righe))

    L += ["", "## Difetti noti", ""]
    L.append(
        f"Item con almeno un difetto noto (escluso `duplicato_semantico`): {d['n']}. "
        f"Gestiti (riparata + scartata): {d['gestiti']}/{d['n']}."
    )
    L.append("")
    L.append(_tabella(["esito", "item"], [[k, v] for k, v in d["esiti"].items()]))
    L.append("")
    L.append(
        _tabella(
            ["item", "etichetta", "tipo", "difetti", "esito", "stato", "tipi", "motivo", "segnali"],
            [
                [
                    x["gid"],
                    x["id"],
                    x["tipo"],
                    ", ".join(x["difetti"]),
                    x["esito"],
                    x["stato"],
                    ", ".join(x["tipi"]),
                    x["motivo"],
                    "in attesa" if x["segnali"] is None else ", ".join(x["segnali"]),
                ]
                for x in d["dettaglio"]
            ],  # fmt: skip
            n=60,
        )
    )
    L += [
        "",
        "`riparata` = modificata con modifiche che coprono tutti i difetti (intestazione -> intestazione; ambito e "
        "non_autonoma -> riscrittura; indice e frammento si riparano solo scartando). "
        "`riparata_in_parte` e `modificata_incoerente` NON contano fra i gestiti.",
    ]

    L += ["", "## Puliti (nessun difetto rilevabile)", ""]
    L.append(
        f"{p['n']} item, di cui {p['n_non_rilevabili']} con un difetto non rilevabile "
        f"({', '.join(p['non_rilevabili']) or '-'}). Toccati (modificata o scartata): {p['toccati']} "
        f"({p['toccati_senza_non_rilevabili']} senza i non rilevabili). Obiettivo: 0 degradati. "
        f"In attesa: {p['stati']['in_attesa']}."
    )
    for v in p["elenco_toccati"]:
        L += [
            "",
            _blocco_diff(v),
            *(
                ["- Nota: difetto non rilevabile, lo scarto non e' un degrado"]
                if v.get("non_rilevabile")
                else []
            ),
        ]
    if not p["elenco_toccati"]:
        L += ["", "Nessun pulito toccato."]

    L += ["", "## Controlli negativi", ""]
    if c["n"]:
        L.append(
            f"{c['n']} controlli: {c['scartati']} scartati, {c['modificati']} modificati, {c['invariati']} invariati, "
            f"{c['in_attesa']} in attesa."
        )
        L.append("")
        L.append(
            _tabella(
                ["item", "stato", "motivo", "domanda"],
                [[x["gid"], x["stato"], x["motivo"], x["domanda"]] for x in c["elenco"]],
                n=110,
            )
        )
        da_guardare = [x for x in c["elenco"] if x["stato"] in ("modificata", "invariata")]
        if da_guardare:
            L += [
                "",
                "Controlli NON scartati (la domanda ha ricevuto la risposta di un altro passo):",
                "",
            ]
            for x in da_guardare:
                L += [_blocco_diff(x, con_risposta=True), ""]
    else:
        L.append("Nessun controllo nell'insieme.")

    L += ["", "## Item modificati o scartati (prima / dopo)", ""]
    noti_per_gid = {x["gid"]: ", ".join(x["difetti"]) for x in d["dettaglio"]}
    if rep["diff"]:
        for v in rep["diff"]:
            L += [_blocco_diff(v, noti_per_gid.get(v["gid"])), ""]
    else:
        L += [
            "Nessun item modificato o scartato (fasi non ancora eseguite o nessuna modifica).",
            "",
        ]

    L += ["## Costi (dal registro delle chiamate)", ""]
    costi = rep["costi"]
    if costi is None:
        L.append("In attesa: `lavoro/registro.jsonl` manca.")
    else:
        t = costi["totale"]
        L.append(
            f"{t['chiamate']} chiamate dell'insieme ({costi['righe_fuori_insieme']} righe del registro fuori insieme, "
            f"{costi['righe_registro']} in tutto); {t['non_valide']} non valide ({t['fallite']} fallite); "
            f"{t['token']} token (in {t['in']}, out {t['out']}, ragionamento {t['ragionamento']}); "
            f"durata mediana {t['durata_mediana']} s."
        )
        if costi.get("per_famiglia"):
            famiglie = "; ".join(
                f"{k} {v['chiamate']} chiamate, {v['token']} token"
                for k, v in costi["per_famiglia"].items()
            )
            per_livello = "; ".join(
                f"{k} {v['chiamate']} chiamate, {v['token']} token"
                for k, v in (costi.get("per_livello") or {}).items()
            )
            L += [
                "",
                f"Per modello (livello `{costi.get('livelli') or 'tutti'}`): {famiglie}."
                + (f" Per livello (tutte le varianti): {per_livello}." if per_livello else ""),
            ]
        L += [
            "",
            "Le chiamate servite dalla cache non scrivono righe nel registro: il costo di una variante e' il suo "
            "costo marginale. Tetti e cache sono condivisi fra le varianti.",
        ]
        intest = [
            "voce",
            "chiamate",
            "non valide",
            "token",
            "in",
            "out",
            "ragionamento",
            "durata mediana",
        ]
        gruppi = [
            ("Per modello", "per_modello"),
            ("Per fase", "per_fase"),
            ("Per compito", "per_compito"),
        ]
        if len(costi.get("per_livello") or {}) > 1 or costi.get("livelli") not in (None, "r1"):
            gruppi.append(("Per livello (tutte le varianti, stessi item)", "per_livello"))
        for titolo, chiave in gruppi:
            L += ["", f"**{titolo}**", ""]
            L.append(_tabella(intest, [_riga_costi(k, v) for k, v in costi[chiave].items()]))

    L += ["", "## Segnali del triage per difetto", ""]
    m = rep["segnali"]
    if m is None:
        L.append("In attesa: `azioni.jsonl` manca.")
    elif not m["righe"]:
        L.append("Nessuna azione per gli item dell'insieme.")
    else:
        L.append(
            "Per ogni gruppo: quanti item hanno fatto scattare ciascun segnale (un item con piu' difetti conta in ogni "
            "sua riga). La riga `pulito` e' il tasso di falsi allarmi."
        )
        L.append("")
        intest = ["gruppo", "n", "nessun segnale", *m["segnali"]]
        L.append(
            _tabella(
                intest,
                [
                    [
                        k,
                        v["n"],
                        v["nessun_segnale"],
                        *[v["per_segnale"].get(s, 0) for s in m["segnali"]],
                    ]
                    for k, v in m["righe"].items()
                ],
                n=40,
            )
        )
        if m["senza_azione"]:
            L += [
                "",
                f"{m['senza_azione']} item senza azione (triage non ancora eseguito su di essi).",
            ]

    adv = rep.get("advisor")
    if adv is not None:
        L += ["", "## Advisor del livello banale", ""]
        L.append(
            "Terra (thinking low) ripete in cieco T1, T2 e T4 sugli item toccati e su un campione degli altri; si "
            "confronta con l'esito del triage. T1 concorda se `posizione_t1` da' lo stesso stato, T2 se `autonoma` e' "
            "uguale, T4 se `tipo` e' uguale. Un confronto impossibile (uscita mancante o non valida) e' "
            "`non confrontabile` e sta fuori dal tasso."
        )
        L.append("")
        L.append(
            f"{adv['n_item']} item controllati ({adv['toccati']} toccati, {adv['campione']} campione); "
            f"{adv['con_dissenso']} con almeno un dissenso."
        )
        L.append("")
        L.append(
            _tabella(
                ["compito", "confrontati", "concordi", "dissensi", "non confrontabili", "accordo"],
                [
                    [
                        t,
                        v["n"],
                        v["concordi"],
                        v["dissensi"],
                        v["non_confrontabili"],
                        "n/d" if v["tasso"] is None else f"{v['tasso']:.0%}",
                    ]
                    for t, v in adv["per_compito"].items()
                ],
            )
        )
        if adv["elenco_dissensi"]:
            L += ["", "Item con dissenso (base -> advisor):", ""]
            for x in adv["elenco_dissensi"][:40]:
                dettaglio = "; ".join(f"{t}: {d}" for t, d in x["dissensi"].items())
                L.append(
                    f"- {x['gid']}" + (f" ({x['id']})" if x.get("id") else "") + f": {dettaglio}"
                )
            if len(adv["elenco_dissensi"]) > 40:
                L.append(f"- ... altri {len(adv['elenco_dissensi']) - 40}")

    if rep["avvisi"]:
        L += ["", "## Avvisi", ""] + [f"- {a}" for a in rep["avvisi"]]

    L += ["", "## Limiti", ""] + [f"- {x}" for x in rep["limiti"]]
    return "\n".join(L) + "\n"


def riepilogo_terminale(rep: dict) -> str:
    """Poche righe per il terminale: fasi in attesa, stati, obiettivi."""
    righe = [f"valutazione {rep['versione']} su '{rep['insieme']}': {rep['n_item']} item"]
    for nome, f in rep["fasi"].items():
        righe.append(
            f"  {nome}: "
            + (
                "in attesa"
                if not f["presente"]
                else f"eseguita ({f['righe']} {f.get('unita', 'righe')})"
            )
        )
    e, k = rep["stati"]["etichettati"], rep["stati"]["controlli"]
    righe.append(
        f"etichettati: {e['invariata']} invariate, {e['modificata']} modificate, {e['scartata']} scartate, {e['in_attesa']} in attesa"
    )
    righe.append(
        f"controlli: {k['invariata']} invariati, {k['modificata']} modificati, {k['scartata']} scartati, {k['in_attesa']} in attesa"
    )
    d, p, c = rep["difetti_noti"], rep["puliti"], rep["controlli"]
    righe.append(f"difetti noti gestiti: {d['gestiti']}/{d['n']} -> {d['verdetto']}")
    righe.append(
        f"puliti toccati: {p['toccati_senza_non_rilevabili']}/{p['n'] - p['n_non_rilevabili']} "
        f"(+ {p['n_non_rilevabili']} non rilevabile, di cui toccati {p['toccati'] - p['toccati_senza_non_rilevabili']}) -> {p['verdetto']}"
    )
    righe.append(f"controlli scartati: {c['scartati']}/{c['n']} -> {c['verdetto']}")
    costi = rep["costi"]
    if costi is None:
        righe.append("costi: in attesa (registro mancante)")
    else:
        t = costi["totale"]
        righe.append(
            f"costi: {t['chiamate']} chiamate, {t['token']} token, {t['non_valide']} non valide, durata mediana {t['durata_mediana']} s"
        )
        if costi.get("per_famiglia"):
            righe.append(
                "  per modello: "
                + ", ".join(
                    f"{k} {v['chiamate']} chiamate/{v['token']} token"
                    for k, v in costi["per_famiglia"].items()
                )
            )
    adv = rep.get("advisor")
    if adv is not None:
        tassi = ", ".join(
            f"{t} {'n/d' if v['tasso'] is None else format(v['tasso'], '.0%')} ({v['concordi']}/{v['n']})"
            for t, v in adv["per_compito"].items()
        )
        righe.append(
            f"advisor: accordo {tassi}; {adv['con_dissenso']}/{adv['n_item']} item con dissenso"
        )
    return "\n".join(righe)
