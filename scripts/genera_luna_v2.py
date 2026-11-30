"""Domande di training v2 (prompt ``p4``, o ``p4t`` con ``--prompt p4t``) con Luna: senza il nome del documento, a bassa sovrapposizione lessicale.

Fetta interna (``docs/13-spec-fetta-interna.md``): ``--prompt p5s --fetta sviluppo|conferma``. Domande per FORME
(``--forme breve,richiesta,preambolo,lunga,tabella,coppia``, quote ``--quote forma=peso,...``), solo sui documenti di
``data/slice-interna/split.json`` (intersezione con i principali del dev), scartando le finestre che si sovrappongono
anche di un carattere a uno span oro noto (``--escludi-oro``; default: dev1, p2r1-dev, Luna-dev). Pilota: 150
finestre (``budget.json``). Cartella ``data/synth-v2/fetta-<fetta>-p5s-luna-<run>/``. ``--stampa-prompt N`` stampa
N prompt senza chiamare nessun servizio. ``--fetta`` non si combina con ``--split train`` ne' ``--split test``.

``--prompt p5s2`` = ``p5s`` corretto dopo il pilota 1 (cartella ``fetta-<fetta>-p5s2-luna-<run>``; ``p5s`` resta
riproducibile): testi in ``p5s_prompt``, filtro deittico in ``synth_v2``, e qui nel codice di selezione:
``--escludi-finestre-run RUN`` (finestre di un altro run da non riusare), ``--min-per-forma N``, assegnazione delle
finestre a COPERTURA dei documenti (``assegna_a_copertura``), forma ``tabella`` solo per finestre con >= 3 righe della
stessa tabella con intestazione nota, che si passa al modello (``tabella_principale``), preferenza per la prosa nelle
altre forme. ``--dry-run`` stampa la matrice documento x forma e i documenti senza finestre con il motivo.

Prompt, filtri e record: ``ar.data.synth_v2``. Questo file e' il giro: finestre (o coppie di passaggi) -> compiti Luna
con ``ar.data.riparazione_run.esegui_compiti`` (cache, tetti di ``budget.json``, registro, interruttore e PAUSA.json)
-> domande con filtri letterali. Le funzioni pure del runner p3 (``scripts/genera_luna.py``: stratifica, cache,
stima, quota) si riusano caricandolo come modulo; i suoi percorsi, il suo run.json e i suoi sottocomandi NON si usano.

Tipi (``--tipo``): ``puntuale`` (finestre di ``--token-finestra`` token), ``tabella`` (le finestre che contengono
righe di tabella), ``multihop2`` (coppie di passaggi di ``--token-passaggio`` token, distanti, con termini rari in
comune), ``tutti``. Il tetto ``--max-finestre`` (o il pilota, 300) e' il totale delle chiamate e si divide fra i tipi.

Documenti: ``ruolo == principale`` di ``data/splits/documents.csv`` per lo split (train, dev, test) meno
``esclusi_estrazione.json``. I ``controllo_facile`` (CUAD) non entrano mai. Disgiunzione verificata a ogni avvio e su
ogni record: train da dev, test e dev congelato (``DEV_V1``); dev da train e test; test da train, dev e ``DEV_V1``.

Il TEST e' sigillato: ``--split test`` si rifiuta, anche con ``--dry-run``, senza ``--confermo-test-sigillato``
(il test non si apre prima del gate G3). Niente GPU, niente commit.

Cartella: ``data/synth-v2/<split>-<prompt>-luna-<run>/`` (``<prompt>`` = ``p4``, o ``p4t`` con ``--prompt p4t``; p4 non
cambia) con ``lavoro/`` (budget.json, cache.jsonl, registro.jsonl,
PAUSA.json, stato.json), ``run.json`` (parametri bloccati), ``<split>-<prompt>-luna-<run>.jsonl`` (domande),
``.tentativi.jsonl`` (una riga per finestra o coppia), ``riepilogo.json`` (tassi di tenuta per tipo e motivo di
scarto, sovrapposizione lessicale, token per domanda tenuta).

Sottocomandi
  esegui        finestre -> chiamate a Luna -> domande. ``--dry-run``: solo conteggi e stime, nessun file.
                Codici: 0 tutto fatto, 3 fermo per scelta (tetti, STOP, PAUSA, interruttore), 4 finite le chiamate
                ma alcune finestre senza risultato (rilanciare), 1 errore, 2 uso sbagliato.
  ricostruisci  riscrive le uscite dalla cache, senza chiamate.
  stima         domande tenute per tipo, token per domanda, estrapolazione a ``--target``.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ar.data import p5s_prompt as P5  # noqa: E402
from ar.data import riparazione as R  # noqa: E402
from ar.data import riparazione_run as RR  # noqa: E402
from ar.data import synth  # noqa: E402
from ar.data import synth_v2 as V2  # noqa: E402


def _carica_runner_p3():
    """``genera_luna.py`` (p3) come modulo: si riusano le sue funzioni pure, non i suoi percorsi ne' il suo run.json."""
    path = Path(__file__).resolve().parent / "genera_luna.py"
    spec = importlib.util.spec_from_file_location("genera_luna_p3_per_p4", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _carica_runner_p3()

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTI = ROOT / "data" / "splits" / "documents.csv"
ESCLUSI = ROOT / "data" / "splits" / "esclusi_estrazione.json"
ESTRATTI = ROOT / "data" / "extracted"
OUT_ROOT = ROOT / "data" / "synth-v2"
DEV_V1 = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
SPLIT_AMMESSI = ("train", "dev", "test")
SPLIT_SIGILLATO = "test"
SLICE_SPLIT = ROOT / "data" / "slice-interna" / "split.json"  # documenti della fetta: doc_id -> sviluppo|conferma
FETTE = ("sviluppo", "conferma")
ORO_DEFAULT_FETTA = (  # span oro noti: le finestre che li toccano non si generano
    ROOT / "data" / "synth-v2" / "dev-p4-luna-dev1" / "dev-p4-luna-dev1.jsonl",
    ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl",
    ROOT / "data" / "synth" / "dev-p3-luna-luna-dev8" / "dev-p3-luna-luna-dev8.jsonl",  # Luna-dev
)
PILOTA_P5S = 150  # finestre (= chiamate) totali del pilota della fetta
LUNGA_TRATTO_MIN = 900  # caratteri di prosa continua che una finestra deve avere per la forma ``lunga``
ORDINE_ASSEGNAZIONE = ("tabella", "lunga", "coppia", "preambolo", "richiesta", "breve")  # dalla piu' vincolata
# p5s2, forma tabella: una finestra vale solo se contiene almeno TABELLA_RIGHE_MIN righe della STESSA tabella (stessa
# intestazione, riconosciuta e valida per la riga) e quelle righe sono almeno TABELLA_FRAZIONE_MIN della finestra
# (pilota 1: con meno righe o meno tabella il modello ha citato prosa: nessuna domanda tenuta)
TABELLA_RIGHE_MIN = 3
TABELLA_FRAZIONE_MIN = 0.10
FORME_CON_PROSA_PRIMA = ("breve", "richiesta", "preambolo", "coppia")  # p5s2: finestre con meno tabella per prime
INTESTAZIONE_MAX_CARATTERI = 250  # p5s2: un'intestazione piu' lunga non si passa al modello (di solito e' prosa: non vale)
TABELLA_CIFRE_MIN = 0.6  # p5s2: frazione delle righe valide di una tabella che deve avere almeno una cifra
MINIMO_PER_FORMA_PILOTA = 20
TOKEN_USCITA_FORMA = {"breve": 110, "richiesta": 110, "preambolo": 200, "lunga": 330, "tabella": 110, "coppia": 240}
MODELLO = R.MODELLO_LUNA
THINKING = "low"
TIMEOUT_S = 300
MAX_PARALLEL_DEFAULT = 32
MAX_PARALLEL_LIMITE = 50  # estremo superiore accettato
SOGLIA_RATE_LIMIT = (
    16  # il runner p3 limita a 16: 24 e 50 hanno dato "Rate limit exceeded"; sopra si avvisa
)
TOKEN_FINESTRA = 3000  # puntuale e tabella
TOKEN_PASSAGGIO = 1000  # un passaggio multihop (~3.000 caratteri)
COPPIE_PER_DOCUMENTO = 6
PILOTA_FINESTRE = 300  # totale di chiamate del pilota (si divide fra i tipi)
TOKEN_USCITA = {"puntuale": 170, "tabella": 170, "multihop2": 280}  # ipotesi per la stima a secco
CHIAVI_BLOCCATE = (
    "prompt",
    "domande_per_finestra",
    "token_finestra",
    "token_passaggio",
    "modello",
    "thinking",
    "split",
    "tipi",
)
CHIAVI_P5S = ("fetta", "forme", "quote", "escludi_oro")  # bloccate solo nei run p5s: i run p4/p4t non le hanno
CHIAVI_P5S2 = ("min_per_forma", "escludi_finestre")  # bloccate solo nei run p5s2 (il lock di p5s non le ha)


def _ora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def leggi_jsonl(p: Path) -> list[dict]:
    return G.leggi_jsonl(p)


# ------------------------------------------------------------------------------------- documenti


def verifica_disgiunzione(
    principali: set[str],
    altri: set[str],
    gruppi_principali: set[str],
    gruppi_altri: set[str],
    nome_a: str,
    nome_b: str,
) -> None:
    """Un documento (o un gruppo) di ``nome_a`` non puo' comparire in ``nome_b``: si ferma il run."""
    comuni = sorted(principali & altri)
    if comuni:
        raise ValueError(
            f"documenti di {nome_a} presenti in {nome_b}: {comuni[:5]} ({len(comuni)})"
        )
    gruppi = sorted(gruppi_principali & gruppi_altri)
    if gruppi:
        raise ValueError(f"gruppi di {nome_a} presenti in {nome_b}: {gruppi[:5]} ({len(gruppi)})")


def insiemi_documenti(split: str) -> tuple[list[dict], set[str]]:
    """Righe ``principale`` dello split (meno le esclusioni) e gli id da cui devono essere disgiunte."""
    if split not in SPLIT_AMMESSI:
        raise ValueError(f"split {split!r} non ammesso: {SPLIT_AMMESSI}")
    esclusi = (
        set(json.loads(ESCLUSI.read_text("utf-8")).get("esclusi", {}))
        if ESCLUSI.is_file()
        else set()
    )
    with DOCUMENTI.open(encoding="utf-8", newline="") as f:
        righe = list(csv.DictReader(f))
    principali = [
        r
        for r in righe
        if r["split"] == split and r["ruolo"] == "principale" and r["doc_id"] not in esclusi
    ]
    if any(r["tipo"] == "contratto" for r in principali):
        raise ValueError(
            "contratti fra i documenti principali: sono CUAD (controllo_facile), vietati"
        )
    altri = [r for r in righe if r["split"] in SPLIT_AMMESSI and r["split"] != split]
    ids_altri = {r["doc_id"] for r in altri}
    if split != "dev":  # il dev congelato e' dev: si confronta con train e test, non con se stesso
        ids_altri |= {r["doc_id"] for r in leggi_jsonl(DEV_V1)}
    verifica_disgiunzione(
        {r["doc_id"] for r in principali},
        ids_altri,
        {r["gruppo"] for r in principali},
        {r["gruppo"] for r in altri},
        split,
        "altri split",
    )
    return principali, ids_altri


def carica_documenti(split: str) -> tuple[list[synth.DocumentoSintesi], set[str]]:
    principali, ids_altri = insiemi_documenti(split)
    manifest: dict[str, dict] = {}
    if MANIFEST.is_file():
        for r in leggi_jsonl(MANIFEST):
            manifest.setdefault(r["doc_id"], r)
    docs = []
    for r in sorted(principali, key=lambda x: x["doc_id"]):
        cart = ESTRATTI / r["doc_id"]
        if not (cart / "text.txt").is_file():
            raise FileNotFoundError(f"testo estratto mancante per {r['doc_id']}: {cart}")
        if r["lingua"] not in V2.LINGUE:
            raise ValueError(f"lingua {r['lingua']!r} non gestita da p4: {r['doc_id']}")
        m = manifest.get(r["doc_id"], {})
        docs.append(
            synth.DocumentoSintesi(
                doc_id=r["doc_id"],
                testo=(cart / "text.txt").read_text("utf-8"),
                meta={
                    "emittente": m.get("emittente") or r.get("emittente"),
                    "titolo": m.get("titolo"),
                    "anno": m.get("anno"),
                    "tipo": m.get("tipo") or r.get("tipo"),
                },
                lingua=r["lingua"],
                split=split,
                cartella=cart,
            )
        )
    return docs, ids_altri


def gate_test(a: argparse.Namespace) -> str | None:
    """Il test sigillato non si apre senza il flag esplicito: il controllo precede ogni lettura di documenti."""
    if getattr(a, "split", "train") == SPLIT_SIGILLATO and not getattr(
        a, "confermo_test_sigillato", False
    ):
        return "il test e' sigillato: serve --confermo-test-sigillato (il test non si apre prima del gate G3)"
    return None


# ------------------------------------------------------------------------------- finestre e coppie


class Voce:
    """Una finestra (o una coppia di passaggi) pianificata: tipo, documento, passaggi, prompt e contesto."""

    __slots__ = ("contesto", "d", "fins", "forma", "header_span", "header_testo", "indice", "prompt", "tid", "tipo")

    def __init__(
        self, tipo: str, d: synth.DocumentoSintesi, fins: list, indice: bool, forma: str | None = None
    ):
        self.tipo, self.d, self.fins, self.indice, self.forma = tipo, d, fins, indice, forma
        self.prompt, self.contesto = "", []
        # p5s2, forma tabella: intestazione di colonna della tabella scelta per la finestra (span e testo), calcolata
        # quando le tabelle del documento sono in memoria; il testo va al modello, lo span serve al filtro
        self.header_span: tuple[int, int] | None = None
        self.header_testo: str | None = None
        self.tid = tid_di(tipo, d, fins, forma)


def tid_di(tipo: str, d: synth.DocumentoSintesi, fins: list, forma: str | None = None) -> str:
    """Id del compito: un solo ``_`` (``raggruppa`` tiene ogni compito come un item), suffisso per tipo (p5s: per forma)."""
    suffisso = P5.SUFFISSO_FORMA[forma] if forma else V2.SUFFISSO[tipo]
    if tipo == "multihop2":
        fa, fb = fins
        return f"{d.doc_id}-{fa.start}-{fa.end}-{fb.start}-{fb.end}-{suffisso}_G"
    return f"{d.doc_id}-{fins[0].start}-{fins[0].end}-{suffisso}_G"


def _campiona(finestre: list, per_documento: int, rng: random.Random) -> list:
    """Come ``synth.pianifica_finestre``: una finestra a caso per intervallo, senza doppioni."""
    if not per_documento or len(finestre) <= per_documento:
        return list(finestre)
    passo = len(finestre) / per_documento
    return [
        finestre[rng.randrange(int(i * passo), max(int(i * passo) + 1, int((i + 1) * passo)))]
        for i in range(per_documento)
    ]


def _a_turni(liste: list[list]) -> list:
    """Round robin fra i documenti: il tetto di chiamate non cade tutto sul primo documento."""
    out = []
    for gruppo in itertools.zip_longest(*liste):
        out.extend(x for x in gruppo if x is not None)
    return out


def _ha_righe(fin: synth.Finestra, righe: list[tuple[int, int]]) -> bool:
    return any(a < fin.end and fin.start < b for a, b in righe)


def pianifica_finestre(
    docs: list[synth.DocumentoSintesi], tipo: str, *, token: int, per_documento: int, seme: int
) -> list[tuple[synth.DocumentoSintesi, list]]:
    """Finestre per ``puntuale`` (tutte) o ``tabella`` (solo quelle con righe di tabella), a turni fra i documenti."""
    rng = random.Random(seme)
    liste = []
    for d in docs:
        if tipo == "tabella":
            G.completa_tabelle(d)
        fin = synth.finestre_documento(d.doc_id, d.testo, token_finestra=token)
        if tipo == "tabella":
            fin = [f for f in fin if _ha_righe(f, d.righe_tabella)]
            G.libera(d)
        liste.append([(d, [f]) for f in _campiona(fin, per_documento, rng)])
    return _a_turni(liste)


def pianifica_multihop(
    docs: list[synth.DocumentoSintesi], *, token: int, coppie_per_documento: int, seme: int
) -> list[tuple[synth.DocumentoSintesi, list]]:
    liste = []
    for d in docs:
        coppie = V2.coppie_multihop(d, coppie_per_documento, seme, token_passaggio=token)
        liste.append([(d, [fa, fb]) for fa, fb, _ in coppie])
    return _a_turni(liste)


def tetto_per_tipo(a: argparse.Namespace, n_tipi: int) -> int | None:
    """Il tetto di chiamate del giro si divide in parti uguali fra i tipi scelti (``None`` = nessun tetto)."""
    totale = a.max_finestre
    if totale is None and a.piloto:
        totale = PILOTA_FINESTRE
    if totale is None:
        return None
    return max(1, totale // max(n_tipi, 1))


def finestre_per_documento(a: argparse.Namespace, tetto: int | None, n_docs: int) -> int:
    if a.finestre_per_documento:
        return a.finestre_per_documento
    if a.piloto and tetto:
        return math.ceil(1.3 * tetto / max(n_docs, 1)) + 1  # come il pilota di synth/genera_luna
    return 10**9


def tipi_scelti(a: argparse.Namespace) -> list[str]:
    if _prompt_di(a) in V2.PROMPT_FETTA:  # p5s: i tipi (puntuale, tabella) delle forme scelte
        return sorted({P5.TIPO_DI_FORMA[f] for f in forme_scelte(a)})
    return list(V2.TIPI) if a.tipo == "tutti" else [a.tipo]


def _etichetta(lettera: str, fin: synth.Finestra) -> str:
    p0, p1 = fin.pagine
    return f"Passage {lettera} (page {p0})" if p0 == p1 else f"Passage {lettera} (pages {p0}-{p1})"


def prepara_prompt(v: Voce, domande_per_finestra: int, prompt: str = V2.PROMPT) -> None:
    d = v.d
    if v.tipo == "multihop2":
        fa, fb = v.fins
        ctx = V2.unisci_contesto(synth.contesto_finestra(d, fa), synth.contesto_finestra(d, fb))
        passaggi = [
            (_etichetta("A", fa), d.testo[fa.start : fa.end]),
            (_etichetta("B", fb), d.testo[fb.start : fb.end]),
        ]
    else:
        fin = v.fins[0]
        ctx = synth.contesto_finestra(d, fin)
        passaggi = [("", d.testo[fin.start : fin.end])]
    v.contesto = ctx
    extra = {"forma": v.forma, "meta": d.meta} if v.forma else {}
    if prompt == V2.PROMPT_SLICE2 and v.forma == "tabella":
        extra["intestazione"] = v.header_testo
    v.prompt = V2.prompt_p4(
        v.tipo,
        d.lingua,
        domande_per_finestra,
        tipo_documento=d.meta.get("tipo") or "?",
        passaggi=passaggi,
        contesto=ctx,
        prompt=prompt,
        **extra,
    )


def _per_documento(voci: list[Voce]) -> list[list[Voce]]:
    gruppi: dict[str, list[Voce]] = {}
    for v in voci:
        gruppi.setdefault(v.d.doc_id, []).append(v)
    return list(gruppi.values())


def costruisci_voci(
    docs: list[synth.DocumentoSintesi], tipi: list[str], a: argparse.Namespace
) -> list[Voce]:
    """Le voci di tutti i tipi, con i prompt. Le finestre d'indice restano in lista ma senza chiamata."""
    tetto = tetto_per_tipo(a, len(tipi))
    per_doc = finestre_per_documento(a, tetto, len(docs))
    voci: list[Voce] = []
    for tipo in tipi:
        if tipo == "multihop2":
            elenco = pianifica_multihop(
                docs,
                token=a.token_passaggio,
                coppie_per_documento=a.coppie_per_documento,
                seme=a.seme,
            )
        else:
            elenco = pianifica_finestre(
                docs, tipo, token=a.token_finestra, per_documento=per_doc, seme=a.seme
            )
        chiamate = 0
        for d, fins in elenco:
            if tetto is not None and chiamate >= tetto:
                break
            indice = tipo != "multihop2" and synth.finestra_di_indice(
                d.testo[fins[0].start : fins[0].end]
            )
            if not indice:
                chiamate += 1
            voci.append(Voce(tipo, d, fins, indice))
    for gruppo in _per_documento(voci):
        for v in gruppo:
            if not v.indice:
                prepara_prompt(v, a.domande_per_finestra, _prompt_di(a))
        G.libera(gruppo[0].d)
    return voci


def compiti_di(voci: list[Voce]) -> list[dict]:
    return [
        {
            "id": v.tid,
            "prompt": v.prompt,
            "model": MODELLO,
            "thinking": THINKING,
            "tools": ["none"],
            "timeout": TIMEOUT_S,
            "retries": 0,
        }
        for v in voci
        if not v.indice
    ]


def valida_compito(tid: str, output: str) -> bool:
    forma = V2.forma_da_id(tid)
    if forma is not None:
        return V2.valida_uscita_p5s(output, forma)
    return V2.valida_uscita(output, V2.tipo_da_id(tid))


# ------------------------------------------------------------------------------ valutazione risposte


def _intestazione(d: synth.DocumentoSintesi, span: tuple[int, int]) -> tuple[int, int] | None:
    if d.contesto() is not None:
        return synth.intestazione_di_tabella_p3(d, span)
    return synth.intestazione_della_risposta(span, d.intestazioni)


def _trova_due(
    testo: str, fa: synth.Finestra, fb: synth.Finestra, citazioni: list[str]
) -> tuple[list[tuple[int, int] | None], list[synth.Finestra]]:
    """Citazione A nel passaggio A e B nel passaggio B; se non si trovano cosi', si prova lo scambio.

    Ritorna (span di A e B nell'ordine delle citazioni, passaggi nello stesso ordine). Se nessuna combinazione
    regge: ([None, None], [fa, fb]).
    """
    a, b = citazioni
    for fx, fy in ((fa, fb), (fb, fa)):
        sa = synth.trova_citazione(testo, fx, a)
        sb = synth.trova_citazione(testo, fy, b)
        if sa and sb:
            return [sa, sb], [fx, fy]
    return [None, None], [fa, fb]


def _valuta_coppia(
    v: Voce,
    c: dict,
    run: str,
    split: str,
    visti: set[str],
    prompt: str = V2.PROMPT,
) -> tuple[dict | None, list[str]]:
    """(record, motivi): il record e' ``None`` se la domanda cade. Puro rispetto a ``visti`` (il chiamante lo aggiorna)."""
    d = v.d
    testo = d.testo
    dom, alt = c["domanda"], c["domanda_alt"]
    if v.tipo == "multihop2":
        fa, fb = v.fins
        spans, fins = _trova_due(testo, fa, fb, c["citazioni"])
        brano = f"{testo[fa.start : fa.end]}\n{testo[fb.start : fb.end]}"
        motivi = V2.motivi_di_scarto_p4(
            dom,
            c["citazioni"],
            d.lingua,
            tipo=v.tipo,
            meta=d.meta,
            brano=brano,
            contesto=v.contesto,
            spans=spans,
            domanda_alt=alt,
            visti=visti,
        )
        if motivi:
            return None, motivi
        testi = [testo[s:e] for s, e in spans]
        rec = V2.record_p4(
            run=run,
            split=split,
            doc_id=d.doc_id,
            lingua=d.lingua,
            tipo=v.tipo,
            domanda=dom,
            domanda_alt=alt,
            testi=testi,
            spans=spans,
            finestre=fins,
            prompt=prompt,
        )
        return rec, []
    fin = v.fins[0]
    brano = testo[fin.start : fin.end]
    span = synth.trova_citazione(testo, fin, c["citazioni"][0])
    in_tab = [bool(span and synth.tipo_della_risposta(span, d.righe_tabella) == "tabella")]
    header = _intestazione(d, span) if (v.tipo == "tabella" and span and in_tab[0]) else None
    ht = testo[header[0] : header[1]] if header else None
    motivi = V2.motivi_di_scarto_p4(
        dom,
        c["citazioni"],
        d.lingua,
        tipo=v.tipo,
        meta=d.meta,
        brano=brano,
        contesto=v.contesto,
        spans=[span],
        in_tabella=in_tab,
        header_text=ht,
        domanda_alt=alt,
        visti=visti,
    )
    if motivi:
        return None, motivi
    rec = V2.record_p4(
        run=run,
        split=split,
        doc_id=d.doc_id,
        lingua=d.lingua,
        tipo=v.tipo,
        domanda=dom,
        domanda_alt=alt,
        testi=[testo[span[0] : span[1]]],
        spans=[span],
        finestre=[fin],
        header_span=header,
        header_text=ht,
        prompt=prompt,
    )
    return rec, []


def _valuta_p5s(
    v: Voce, c: dict, run: str, split: str, visti: set[str], fetta: str | None, prompt: str = V2.PROMPT_SLICE
) -> tuple[list[dict], list[dict]]:
    """(record, scarti) di una voce ``p5s``. Forme a una domanda: un record o uno scarto. ``coppia``: due record (con
    ``pair_id``) solo se ENTRAMBE le varianti reggono; altrimenti nessuno e due scarti (la variante buona porta
    ``coppia_scartata_per_l_altra_variante``). Puro rispetto a ``visti`` (il chiamante lo aggiorna).

    ``prompt`` ``p5s2``: filtri in piu' di ``p5s`` (deittici in ``synth_v2``) e, per la tabella, la riga citata deve
    stare sotto l'intestazione data al modello (``tabella_diversa_da_quella_indicata``)."""
    d = v.d
    testo = d.testo
    fin = v.fins[0]
    brano = testo[fin.start : fin.end]
    span = synth.trova_citazione(testo, fin, c["citazioni"][0])
    in_tab = [bool(span and synth.tipo_della_risposta(span, d.righe_tabella) == "tabella")]
    header = _intestazione(d, span) if (v.tipo == "tabella" and span and in_tab[0]) else None
    ht = testo[header[0] : header[1]] if header else None
    coppia = v.forma == "coppia"
    domande = (
        [("senza_nome", c["domande"]["senza_nome"]), ("con_nome", c["domande"]["con_nome"])]
        if coppia
        else [(None, c["domanda"])]
    )
    esiti = []
    for var, dom in domande:
        motivi = V2.motivi_di_scarto_p4(
            dom,
            c["citazioni"],
            d.lingua,
            tipo=v.tipo,
            meta=d.meta,
            brano=brano,
            contesto=v.contesto,
            spans=[span],
            in_tabella=in_tab,
            header_text=ht,
            visti=visti,
            forma=v.forma,
            variante=var,
            prompt=prompt,
        )
        if (
            prompt == V2.PROMPT_SLICE2
            and v.forma == "tabella"
            and header is not None
            and v.header_span is not None
            and tuple(header) != tuple(v.header_span)
        ):
            motivi = [*motivi, "tabella_diversa_da_quella_indicata"]
        esiti.append((var, dom, motivi))
    if coppia and V2.chiave_domanda(domande[0][1]) == V2.chiave_domanda(domande[1][1]):
        esiti = [(var, dom, [*motivi, "coppia_uguale"]) for var, dom, motivi in esiti]
    if any(motivi for _, _, motivi in esiti):
        scarti = []
        for var, dom, motivi in esiti:
            if coppia:
                motivi = [f"{var}:{m}" for m in motivi] or ["coppia_scartata_per_l_altra_variante"]
            scarti.append(
                {
                    "domanda": dom[:300],
                    "citazioni": [x[:300] for x in c["citazioni"]],
                    "motivi": motivi,
                    **({"variante": var} if var else {}),
                }
            )
        return [], scarti
    pair_id = (
        "pair-" + hashlib.sha1(f"{run}:{d.doc_id}:{span}:{domande[0][1]}".encode()).hexdigest()[:10]
        if coppia
        else None
    )
    records = [
        V2.record_p4(
            run=run,
            split=split,
            doc_id=d.doc_id,
            lingua=d.lingua,
            tipo=v.tipo,
            domanda=dom,
            testi=[testo[span[0] : span[1]]],
            spans=[span],
            finestre=[fin],
            header_span=header,
            header_text=ht,
            prompt=prompt,
            forma=v.forma,
            pair_id=pair_id,
            variante=var,
            fetta=fetta,
        )
        for var, dom, _ in esiti
    ]
    return records, []


def elabora(
    v: Voce,
    grezzo: str,
    *,
    run: str,
    split: str,
    visti: set[str],
    prompt: str = V2.PROMPT,
    fetta: str | None = None,
) -> tuple[list[dict], dict]:
    """Il corpo del giro su una risposta gia' ricevuta: domande tenute e riga del log della finestra/coppia."""
    obj = synth.estrai_json(grezzo)
    riga = {
        "wid": v.tid,
        "tipo": v.tipo,
        "doc_id": v.d.doc_id,
        "pagine": [list(f.pagine) for f in v.fins],
        "versione": prompt,
        "grezzo": grezzo[:8000],
        "proposte": 0,
        "accettate": 0,
        "scarti": [],
        "motivi": {},
    }
    if v.forma:
        riga["forma"] = v.forma
    if obj is None:
        riga["scarti"].append("json_non_valido")
    accettate: list[dict] = []
    for c in V2.coppie_p5s(obj, v.forma) if v.forma else V2.coppie_p4(obj, v.tipo):
        if v.forma:
            riga["proposte"] += 2 if v.forma == "coppia" else 1
            recs, scarti = _valuta_p5s(v, c, run, split, visti, fetta, prompt)
            riga["scarti"].extend(scarti)
            for rec in recs:
                accettate.append(rec)
                visti.add(V2.chiave_domanda(rec["question"]))
                riga["accettate"] += 1
            continue
        riga["proposte"] += 1
        rec, motivi = _valuta_coppia(v, c, run, split, visti, prompt)
        if rec is None:
            riga["scarti"].append(
                {
                    "domanda": c["domanda"][:300],
                    "citazioni": [x[:300] for x in c["citazioni"]],
                    "motivi": motivi,
                }
            )
            continue
        accettate.append(rec)
        visti.add(V2.chiave_domanda(rec["question"]))
        riga["accettate"] += 1
    conta = Counter(m for s in riga["scarti"] if isinstance(s, dict) for m in s["motivi"])
    if obj is None:
        conta["json_non_valido"] += 1
    riga["motivi"] = dict(conta)
    return accettate, riga


def ricostruisci(
    voci: list[Voce],
    lavoro: Path,
    run: str,
    split: str,
    ids_altri: set[str],
    prompt: str = V2.PROMPT,
    fetta: str | None = None,
) -> tuple[list[dict], list[dict], int]:
    """Rilegge le risposte dalla cache e rifa le domande, documento per documento (idempotente)."""
    cache = RR.Cache(lavoro / "cache.jsonl")
    reg = G.riga_registro_per_id(lavoro)
    domande: list[dict] = []
    log: list[dict] = []
    visti: set[str] = set()
    mancanti = 0
    ammessi = {v.d.doc_id for v in voci}
    for gruppo in _per_documento(voci):
        d = gruppo[0].d
        G.completa_tabelle(d)
        for v in gruppo:
            if v.indice:
                log.append(
                    {
                        "wid": v.tid,
                        "tipo": v.tipo,
                        "doc_id": d.doc_id,
                        "pagine": [list(f.pagine) for f in v.fins],
                        "versione": prompt,
                        "proposte": 0,
                        "accettate": 0,
                        "scarti": ["finestra_di_indice"],
                        "motivi": {"finestra_di_indice": 1},
                        "token": None,
                    }
                )
                continue
            grezzo = cache.get(RR.chiave_cache(MODELLO, THINKING, v.prompt))
            if grezzo is None:
                mancanti += 1
                continue
            acc, riga = elabora(
                v, grezzo, run=run, split=split, visti=visti, prompt=prompt, fetta=fetta
            )
            r = reg.get(v.tid)
            riga.update(
                {
                    "token": r.get("token") if r else None,
                    "token_in": r.get("in") if r else None,
                    "token_out": r.get("out") if r else None,
                    "token_ragionamento": r.get("ragionamento") if r else None,
                    "secondi": r.get("dur") if r else None,
                    "prompt_car": len(v.prompt),
                }
            )
            for q in (
                acc
            ):  # disgiunzione su ogni record: il documento deve stare nello split, mai negli altri
                if q["doc_id"] in ids_altri or q["doc_id"] not in ammessi:
                    raise AssertionError(
                        f"record fuori dal split {split}: {q['qid']} {q['doc_id']}"
                    )
            domande += acc
            log.append(riga)
        G.libera(d)
    return domande, log, mancanti


# ------------------------------------------------------------------------------- fetta interna (p5s)
#
# Documenti: solo quelli di ``SLICE_SPLIT`` con l'etichetta della fetta, intersecati con i principali del dev (mai
# train, test o controllo_facile: ``carica_documenti("dev")`` li esclude per costruzione). Finestre: quelle del
# ``puntuale`` di p4 (``--token-finestra``), meno le d'indice e meno quelle che toccano, anche di un carattere, uno
# span oro noto. Ogni finestra va a UNA sola forma (niente quasi-doppioni fra forme); le forme piu' vincolate scelgono
# per prime e i documenti si alternano (round robin) con un ordine casuale fisso dal seme.


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def totale_finestre_p5s(a: argparse.Namespace) -> int:
    """Finestre (= chiamate) totali del giro p5s: ``--max-finestre`` o il pilota (150)."""
    return a.max_finestre if a.max_finestre is not None else PILOTA_P5S


def percorsi_oro(a: argparse.Namespace) -> list[Path]:
    """I jsonl con gli span oro da non rigenerare: ``--escludi-oro`` o, per la fetta, dev1, p2r1-dev e Luna-dev."""
    return [Path(x) for x in (getattr(a, "escludi_oro", None) or ORO_DEFAULT_FETTA)]


def carica_oro(percorsi: list[Path]) -> dict[str, list[tuple[int, int]]]:
    """``doc_id -> [(inizio, fine)]`` da tutti gli ``answer_char_spans`` dei jsonl (intestazioni di tabella comprese)."""
    out: dict[str, list[tuple[int, int]]] = {}
    for p in percorsi:
        if not Path(p).is_file():
            raise FileNotFoundError(f"jsonl degli span oro non trovato: {p}")
        for r in leggi_jsonl(Path(p)):
            for sp in r.get("answer_char_spans") or []:
                out.setdefault(r["doc_id"], []).append((int(sp[0]), int(sp[1])))
    return out


def finestra_su_oro(fin: synth.Finestra, spans: list[tuple[int, int]]) -> bool:
    """La finestra e uno span oro condividono almeno un carattere."""
    return any(a < fin.end and fin.start < b for a, b in spans)


def forme_scelte(a: argparse.Namespace) -> list[str]:
    """Le forme di ``--forme`` (default tutte), nell'ordine canonico, senza doppioni."""
    testo = getattr(a, "forme", None)
    if not testo:
        return list(P5.FORME)
    voci = [x.strip() for x in testo.split(",") if x.strip()]
    ignote = [x for x in voci if x not in P5.FORME]
    if ignote or not voci:
        raise ValueError(f"--forme: forme sconosciute {ignote} (ammesse {', '.join(P5.FORME)})")
    if len(set(voci)) != len(voci):
        raise ValueError("--forme: una forma e' ripetuta")
    return [f for f in P5.FORME if f in voci]


def quote_forme(a: argparse.Namespace, forme: list[str]) -> dict[str, float]:
    """Pesi relativi delle forme scelte: ``QUOTE_DEFAULT`` (docs/13 §3) con le modifiche di ``--quote forma=peso,...``."""
    pesi: dict[str, float] = {f: float(P5.QUOTE_DEFAULT[f]) for f in forme}
    testo = getattr(a, "quote", None)
    for voce in [x.strip() for x in (testo or "").split(",") if x.strip()]:
        forma, sep, valore = voce.partition("=")
        forma = forma.strip()
        if not sep or forma not in P5.FORME:
            raise ValueError(f"--quote: {voce!r} non e' forma=peso con una forma di {', '.join(P5.FORME)}")
        if forma not in pesi:
            raise ValueError(f"--quote: la forma {forma!r} non e' in --forme")
        try:
            peso = float(valore)
        except ValueError:
            raise ValueError(f"--quote: peso non numerico in {voce!r}") from None
        if not peso > 0:
            raise ValueError(f"--quote: il peso di {forma!r} deve essere positivo")
        pesi[forma] = peso
    return {f: (int(v) if v == int(v) else v) for f, v in pesi.items()}


def ripartisci(totale: int, pesi: dict[str, float]) -> dict[str, int]:
    """``totale`` ripartito per pesi, col metodo dei resti piu' grandi (a parita' vale l'ordine canonico delle forme)."""
    somma = sum(pesi.values())
    esatto = {f: totale * p / somma for f, p in pesi.items()}
    base = {f: int(v) for f, v in esatto.items()}
    mancano = totale - sum(base.values())
    for f in sorted(pesi, key=lambda f: (-(esatto[f] - base[f]), P5.FORME.index(f)))[:mancano]:
        base[f] += 1
    return base


def filtra_fetta(docs: list[synth.DocumentoSintesi], fetta: str) -> tuple[list[synth.DocumentoSintesi], dict]:
    """I documenti della fetta fra i principali del dev: ``SLICE_SPLIT`` dice quali, il dev dice quali esistono."""
    if fetta not in FETTE:
        raise ValueError(f"fetta {fetta!r} sconosciuta: {FETTE}")
    if not SLICE_SPLIT.is_file():
        raise FileNotFoundError(f"assegnazione dei documenti alla fetta non trovata: {SLICE_SPLIT}")
    etichette = json.loads(SLICE_SPLIT.read_text("utf-8"))["documenti"]
    voluti = {doc for doc, lab in etichette.items() if lab == fetta}
    scelti = [d for d in docs if d.doc_id in voluti]
    if any(d.split != "dev" for d in scelti):
        raise AssertionError("documento della fetta fuori dal dev")
    assenti = sorted(voluti - {d.doc_id for d in scelti})
    info = {
        "fetta": fetta,
        "documenti_in_split_json": len(voluti),
        "documenti_principali_dev": len(docs),
        "documenti_usati": len(scelti),
        "documenti_non_nei_principali_dev": assenti,
        "lingue": dict(Counter(d.lingua for d in scelti)),
    }
    return scelti, info


def tabella_principale(
    d: synth.DocumentoSintesi, f: synth.Finestra
) -> tuple[tuple[int, int], str, int, float] | None:
    """(span dell'intestazione, testo, righe, frazione) della tabella con piu' righe VALIDE nella finestra, o ``None``.

    Una riga e' valida se sta tutta nella finestra, ``_intestazione`` ne riconosce l'intestazione, questa e' lunga al
    piu' ``INTESTAZIONE_MAX_CARATTERI`` e basta a leggerla (``synth.valuta_intestazione`` senza motivi; lo stesso
    controllo del filtro ``_motivi_p5s``). Una tabella vale solo se almeno ``TABELLA_CIFRE_MIN`` delle sue righe valide
    ha una cifra (il pilota 1 aveva «tabelle» di prosa con la prima riga come intestazione). La tabella e' quella con
    piu' righe valide (a parita', piu' caratteri); ``frazione`` = caratteri di quelle righe / finestra.
    Serve ``G.completa_tabelle(d)`` gia' fatto. Solo ``p5s2``."""
    per_h: dict[tuple[int, int], list[int]] = {}
    for a, b in d.righe_tabella[bisect.bisect_left(d.righe_tabella, (f.start, -1)) :]:
        if a >= f.end:
            break
        if b > f.end:
            continue
        h = _intestazione(d, (a, b))
        if h is None or h[1] > a:
            continue
        ht = d.testo[h[0] : h[1]]
        if len(ht) > INTESTAZIONE_MAX_CARATTERI or synth.valuta_intestazione(ht, d.testo[a:b]):
            continue
        acc = per_h.setdefault(tuple(h), [0, 0, 0])
        acc[0] += 1
        acc[1] += b - a
        acc[2] += bool(re.search(r"\d", d.testo[a:b]))
    per_h = {h: v for h, v in per_h.items() if v[2] >= TABELLA_CIFRE_MIN * v[0]}  # tabelle di valori, non di prosa
    if not per_h:
        return None
    h, (n, car, _cifre) = max(per_h.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    return h, d.testo[h[0] : h[1]], n, car / max(f.end - f.start, 1)


def frazione_righe_tabella(d: synth.DocumentoSintesi, f: synth.Finestra) -> float:
    """Frazione della finestra occupata da righe di tabella (di qualunque tabella, con o senza intestazione nota)."""
    car = 0
    for a, b in d.righe_tabella[bisect.bisect_left(d.righe_tabella, (f.start, -1)) :]:
        if a >= f.end:
            break
        car += min(b, f.end) - max(a, f.start)
    return car / max(f.end - f.start, 1)


def pool_documento(
    d: synth.DocumentoSintesi,
    token: int,
    spans_oro: list[tuple[int, int]],
    *,
    p5s2: bool = False,
    finestre_run: list[tuple[int, int]] = (),
) -> tuple[dict, dict[str, list[synth.Finestra]], dict[str, list[synth.Finestra]]]:
    """(conteggi, candidate per forma, libere per forma) di un documento. Le candidate sono le finestre adatte alla
    forma PRIMA dell'esclusione dell'oro; le libere sono quelle che non toccano nessuno span oro. ``breve``,
    ``richiesta``, ``preambolo`` e ``coppia`` come le puntuali (``coppia`` solo con emittente o titolo: la variante
    ``con_nome`` li deve nominare); ``tabella`` come le tabelle; ``lunga`` solo con >= ``LUNGA_TRATTO_MIN`` caratteri
    di prosa continua.

    ``p5s2``: la ``tabella`` vale solo per le finestre con ``tabella_principale`` (>= ``TABELLA_RIGHE_MIN`` righe
    valide della stessa tabella e >= ``TABELLA_FRAZIONE_MIN`` della finestra); in ``conteggi["dettagli"]``
    ``{inizio finestra: {"frazione": ..., "tabella": (span, testo, righe) | None}}``. ``finestre_run``: intervalli di
    finestre di un altro run (pilota 1): le finestre che li toccano si escludono, oltre a quelle dell'oro (contate a
    parte in ``escluse_run``)."""
    G.completa_tabelle(d)
    tutte = synth.finestre_documento(d.doc_id, d.testo, token_finestra=token)
    utili = [f for f in tutte if not synth.finestra_di_indice(d.testo[f.start : f.end])]
    nome_ok = bool(str(d.meta.get("emittente") or "").strip() or str(d.meta.get("titolo") or "").strip())
    dettagli: dict[int, dict] = {}
    if p5s2:
        for f in utili:
            tp = tabella_principale(d, f) if _ha_righe(f, d.righe_tabella) else None
            if tp is not None and not (tp[2] >= TABELLA_RIGHE_MIN and tp[3] >= TABELLA_FRAZIONE_MIN):
                tp = None
            dettagli[f.start] = {"frazione": frazione_righe_tabella(d, f), "tabella": tp and tp[:3]}
        tabelle = [f for f in utili if dettagli[f.start]["tabella"] is not None]
    else:
        tabelle = [f for f in utili if _ha_righe(f, d.righe_tabella)]
    cand = {
        "breve": utili,
        "richiesta": utili,
        "preambolo": utili,
        "coppia": utili if nome_ok else [],
        "tabella": tabelle,
        "lunga": [
            f
            for f in utili
            if V2.tratto_continuo_massimo(d.testo, f.start, f.end, d.righe_tabella) >= LUNGA_TRATTO_MIN
        ],
    }
    toccata = {f.start: finestra_su_oro(f, spans_oro) for f in utili}
    del_run = {f.start: finestra_su_oro(f, list(finestre_run)) and not toccata[f.start] for f in utili}
    libere = {forma: [f for f in fs if not toccata[f.start] and not del_run[f.start]] for forma, fs in cand.items()}
    conteggi = {
        "finestre": len(tutte),
        "d_indice": len(tutte) - len(utili),
        "utili": len(utili),
        "escluse_oro": sum(toccata.values()),
    }
    if p5s2:
        conteggi["escluse_run"] = sum(del_run.values())
        conteggi["dettagli"] = dettagli
    G.libera(d)
    return conteggi, cand, libere


def ripartisci_con_minimo(
    totale: int, pesi: dict[str, float], minimo: int, disponibili: dict[str, int]
) -> dict[str, int]:
    """``ripartisci`` ma con almeno ``min(minimo, disponibili[forma])`` finestre per forma. Il surplus delle altre
    forme (il piu' grande per primo) paga il deficit; il totale resta ``totale``. ``ValueError`` se i minimi non
    stanno nel totale."""
    base = ripartisci(totale, pesi)
    if not minimo:
        return base
    pavimento = {f: min(minimo, disponibili.get(f, 0)) for f in pesi}
    if sum(pavimento.values()) > totale:
        raise ValueError(f"--min-per-forma {minimo}: i minimi ({sum(pavimento.values())}) superano le finestre ({totale})")
    for f in sorted(pesi, key=P5.FORME.index):
        while base[f] < pavimento[f]:
            donatrici = [g for g in pesi if g != f and base[g] > pavimento[g]]
            g = max(donatrici, key=lambda g: (base[g] - pavimento[g], -P5.FORME.index(g)))
            base[g] -= 1
            base[f] += 1
    return base


def assegna_a_copertura(
    forme: list[str],
    richieste: dict[str, int],
    liberi: dict[str, dict[str, list[synth.Finestra]]],
    seme: int,
    frazioni: dict[tuple[str, int], float],
) -> dict[str, list[tuple[str, synth.Finestra]]]:
    """``p5s2``: sceglie le finestre di ogni forma (le forme piu' vincolate per prime) a COPERTURA dei documenti.

    Ogni scelta va al documento che ha GIA' meno finestre assegnate (somma di tutte le forme; a parita' meno della
    forma stessa, poi un ordine casuale fisso dal seme) fra quelli con una finestra libera per la forma: nessun
    documento resta senza finestre se ne ha di libere per una forma ancora da riempire (il pilota 1 prendeva le
    prime N di un giro in ordine alfabetico). Dentro il documento le finestre vanno alla rinfusa (seme), salvo
    per ``FORME_CON_PROSA_PRIMA`` dove si ordinano per frazione di tabella crescente (a gradini di 0,1): preferenza,
    non esclusione. Una finestra serve UNA sola forma. Funzione pura e deterministica."""
    docs = sorted(liberi)
    ordine = sorted(docs, key=lambda x: hashlib.sha256(f"{seme}:{x}".encode()).hexdigest())
    rango = {x: i for i, x in enumerate(ordine)}
    totale_doc: Counter = Counter()
    usate: set[tuple[str, int]] = set()
    out: dict[str, list[tuple[str, synth.Finestra]]] = {}
    for forma in [f for f in ORDINE_ASSEGNAZIONE if f in forme]:
        code: dict[str, list[synth.Finestra]] = {}
        for doc in docs:
            fs = list(liberi[doc][forma])
            random.Random(f"{seme}:{forma}:{doc}").shuffle(fs)
            if forma in FORME_CON_PROSA_PRIMA:
                fs.sort(key=lambda f, doc=doc: round(frazioni.get((doc, f.start), 0.0), 1))
            code[doc] = fs[::-1]  # pop() dal fondo = il primo dell'ordine
        per_forma_doc: Counter = Counter()
        scelte: list[tuple[str, synth.Finestra]] = []
        while len(scelte) < richieste[forma]:
            for doc in docs:  # scarta le finestre gia' usate da un'altra forma
                while code[doc] and (doc, code[doc][-1].start) in usate:
                    code[doc].pop()
            disponibili = [doc for doc in docs if code[doc]]
            if not disponibili:
                break
            doc = min(disponibili, key=lambda x: (totale_doc[x], per_forma_doc[x], rango[x]))
            f = code[doc].pop()
            usate.add((doc, f.start))
            totale_doc[doc] += 1
            per_forma_doc[doc] += 1
            scelte.append((doc, f))
        out[forma] = scelte
    return out


def finestre_di_run(argomenti: list[str], fetta: str, out_root: Path) -> tuple[dict[str, list[tuple[int, int]]], list[dict]]:
    """``doc_id -> [(inizio, fine)]`` delle finestre di altri run (``--escludi-finestre-run``). Ogni argomento e' il nome
    di un run della fetta (si cerca ``<out-root>/fetta-<fetta>-*-luna-<nome>/*.tentativi.jsonl``, deve esserne UNO),
    o un percorso di cartella o di file ``.tentativi.jsonl``. Gli id sono i ``wid`` (``<doc>-<inizio>-<fine>-<forma>_G``)."""
    out: dict[str, list[tuple[int, int]]] = {}
    fonti: list[dict] = []
    for arg in argomenti:
        p = Path(arg)
        if p.is_dir():
            files = sorted(p.glob("*.tentativi.jsonl"))
        elif p.is_file():
            files = [p]
        else:
            files = sorted(Path(out_root).glob(f"fetta-{fetta}-*-luna-{arg}/*.tentativi.jsonl"))
        if len(files) != 1:
            raise FileNotFoundError(f"--escludi-finestre-run {arg!r}: attesi un solo .tentativi.jsonl, trovati {len(files)}")
        n = 0
        for r in leggi_jsonl(files[0]):
            m = re.match(r"^(?P<doc>.+)-(?P<s>\d+)-(?P<e>\d+)-[a-z]+_G$", r["wid"])
            if not m:
                raise ValueError(f"id di finestra non riconosciuto in {files[0]}: {r['wid']!r}")
            out.setdefault(m["doc"], []).append((int(m["s"]), int(m["e"])))
            n += 1
        fonti.append({"argomento": arg, "file": str(files[0]), "finestre": n})
    return out, fonti


def impronta_finestre_escluse(escluse: dict[str, list[tuple[int, int]]]) -> str:
    """SHA-256 dell'insieme di finestre escluse (per bloccarlo nel ``run.json``)."""
    voci = sorted(f"{doc}:{s}:{e}" for doc, spans in escluse.items() for s, e in spans)
    return hashlib.sha256("\n".join(voci).encode()).hexdigest()


def motivo_senza_finestre(c: dict) -> str:
    """Perche' un documento non ha nessuna finestra assegnata (da ``conteggi`` e ``libere`` di ``pool_documento``)."""
    if c["finestre"] == 0:
        return "nessuna finestra (documento troppo corto o senza testo)"
    if c["utili"] == 0:
        return "nessuna finestra utile (tutte d'indice)"
    if c["libere_prima_del_run"] == 0:
        return f"tutte le {c['utili']} finestre utili toccano span oro noti (dev1, p2r1-dev, Luna-dev)"
    if c["libere"] == 0:
        return (
            f"delle {c['utili']} finestre utili solo {c['libere_prima_del_run']} non toccano l'oro e sono tutte del run "
            "da evitare"
        )
    return "le sue finestre libere servono solo a forme gia' piene (o non adatte alle forme scelte)"


def costruisci_voci_p5s(docs: list[synth.DocumentoSintesi], a: argparse.Namespace) -> tuple[list[Voce], dict]:
    """Le voci del giro p5s o p5s2 e il conteggio della selezione (finestre escluse, pool e assegnazione per forma).

    ``p5s``: round robin per forma sui documenti in ordine alfabetico (com'era nel pilota 1, invariato). ``p5s2``:
    finestre di altri run escluse (``--escludi-finestre-run``), minimo per forma (``--min-per-forma``), assegnazione a
    copertura dei documenti (``assegna_a_copertura``), tabella con intestazione nota data al modello."""
    p5s2 = _prompt_di(a) == V2.PROMPT_SLICE2
    forme = forme_scelte(a)
    pesi = quote_forme(a, forme)
    totale = totale_finestre_p5s(a)
    percorsi = percorsi_oro(a)
    oro = carica_oro(percorsi)
    escluse, fonti_run = finestre_di_run(getattr(a, "escludi_finestre_run", None) or [], a.fetta, a.out_root) if p5s2 else ({}, [])
    liberi: dict[str, dict[str, list[synth.Finestra]]] = {}
    fin = Counter()
    cand_n: Counter = Counter()
    lib_n: Counter = Counter()
    dettagli: dict[tuple[str, int], dict] = {}
    per_doc: dict[str, dict] = {}
    for d in sorted(docs, key=lambda x: x.doc_id):
        conteggi, cand, libere = pool_documento(
            d, a.token_finestra, oro.get(d.doc_id, []), p5s2=p5s2, finestre_run=escluse.get(d.doc_id, [])
        )
        for k, v in conteggi.pop("dettagli", {}).items():
            dettagli[(d.doc_id, k)] = v
        fin.update(conteggi)
        liberi[d.doc_id] = libere
        for forma in forme:
            cand_n[forma] += len(cand[forma])
            lib_n[forma] += len(libere[forma])
        per_doc[d.doc_id] = {
            "lingua": d.lingua,
            **conteggi,
            "libere_prima_del_run": conteggi["utili"] - conteggi["escluse_oro"],
            "libere": conteggi["utili"] - conteggi["escluse_oro"] - conteggi.get("escluse_run", 0),
            "libere_per_forma": {forma: len(libere[forma]) for forma in forme},
        }
    if p5s2:
        richieste = ripartisci_con_minimo(totale, pesi, a.min_per_forma, {f: lib_n[f] for f in forme})
        frazioni = {k: v["frazione"] for k, v in dettagli.items()}
        scelte = assegna_a_copertura(forme, richieste, liberi, a.seme, frazioni)
    else:
        richieste = ripartisci(totale, pesi)
        scelte = {}
        usate: set[tuple[str, int]] = set()
        for forma in [f for f in ORDINE_ASSEGNAZIONE if f in forme]:
            liste = []
            for d in sorted(docs, key=lambda x: x.doc_id):
                fs = [f for f in liberi[d.doc_id][forma] if (d.doc_id, f.start) not in usate]
                random.Random(f"{a.seme}:{forma}:{d.doc_id}").shuffle(fs)
                liste.append([(d, f) for f in fs])
            scelte[forma] = []
            for d, f in _a_turni(liste)[: richieste[forma]]:
                usate.add((d.doc_id, f.start))
                scelte[forma].append((d.doc_id, f))
    per_id = {d.doc_id: d for d in docs}
    voci: list[Voce] = []
    for forma in [f for f in ORDINE_ASSEGNAZIONE if f in forme]:
        for doc, f in scelte[forma]:
            v = Voce(P5.TIPO_DI_FORMA[forma], per_id[doc], [f], False, forma)
            if p5s2 and forma == "tabella":
                span, testo, _n = dettagli[(doc, f.start)]["tabella"]
                v.header_span, v.header_testo = tuple(span), testo
            voci.append(v)
    for gruppo in _per_documento(voci):
        for v in gruppo:
            prepara_prompt(v, a.domande_per_finestra, _prompt_di(a))
        G.libera(gruppo[0].d)
    assegnate = Counter(v.forma for v in voci)
    info = {
        "token_finestra": a.token_finestra,
        "oro_escluso": {
            "file": [str(p) for p in percorsi],
            "documenti_con_oro": len(oro),
            "span": sum(len(x) for x in oro.values()),
        },
        "finestre": {
            "totali": fin["finestre"],
            "d_indice": fin["d_indice"],
            "utili": fin["utili"],
            "escluse_oro": fin["escluse_oro"],
            "libere": fin["utili"] - fin["escluse_oro"],
        },
        "totale_chiamate_chieste": totale,
        "per_forma": {
            forma: {
                "peso": pesi[forma],
                "richieste": richieste[forma],
                "candidate": cand_n[forma],
                "escluse_oro": cand_n[forma] - lib_n[forma],
                "libere": lib_n[forma],
                "assegnate": assegnate[forma],
                "mancanti": richieste[forma] - assegnate[forma],
            }
            for forma in forme
        },
    }
    if p5s2:
        info["finestre"]["escluse_run"] = fin["escluse_run"]
        info["finestre"]["libere"] = fin["utili"] - fin["escluse_oro"] - fin["escluse_run"]
        for forma in forme:  # in p5s2 il conteggio delle escluse per forma include le finestre del run da evitare
            info["per_forma"][forma]["escluse_oro_o_run"] = info["per_forma"][forma].pop("escluse_oro")
        info["min_per_forma"] = a.min_per_forma
        info["finestre_run_escluse"] = {
            "fonti": fonti_run,
            "finestre": sum(len(x) for x in escluse.values()),
            "impronta": impronta_finestre_escluse(escluse),
        }
        for doc, x in per_doc.items():
            x["assegnate_per_forma"] = {
                forma: sum(1 for dd, _ in scelte[forma] if dd == doc) for forma in forme
            }
            x["assegnate"] = sum(x["assegnate_per_forma"].values())
            x["motivo_senza_finestre"] = None if x["assegnate"] else motivo_senza_finestre(x)
        info["per_documento"] = per_doc
        tab = [dettagli[(v.d.doc_id, v.fins[0].start)]["tabella"] for v in voci if v.forma == "tabella"]
        info["tabella_intestazioni"] = {
            "finestre_tabella_assegnate": len(tab),
            "righe_valide_min_max": [min((t[2] for t in tab), default=0), max((t[2] for t in tab), default=0)],
            "caratteri_intestazione_max": max((len(t[1]) for t in tab), default=0),
        }
    return voci, info


def stampa_a_secco_p5s(
    a: argparse.Namespace, scelti: list[synth.DocumentoSintesi], voci: list[Voce], info: dict, doc_info: dict, ids_altri: set[str]
) -> None:
    f = info["finestre"]
    print(
        f"fetta {a.fetta} (prompt {_prompt_di(a)}): {doc_info['documenti_usati']} documenti usati "
        f"({doc_info['documenti_in_split_json']} in split.json, {doc_info['documenti_principali_dev']} principali dev; "
        f"non nei principali dev: {len(doc_info['documenti_non_nei_principali_dev'])}); lingue {doc_info['lingue']}; "
        f"disgiunti da {len(ids_altri)} id di altri split: verificato"
    )
    o = info["oro_escluso"]
    print(
        f"span oro noti: {o['span']} in {o['documenti_con_oro']} documenti ({len(o['file'])} file); "
        f"finestre di {info['token_finestra']} token: {f['totali']} totali, {f['d_indice']} d'indice, "
        f"{f['utili']} utili, FINESTRE ESCLUSE per sovrapposizione con l'oro: {f['escluse_oro']}"
        + (f", ESCLUSE perche' del run da evitare (e non gia' dell'oro): {f['escluse_run']}" if "escluse_run" in f else "")
        + f", libere {f['libere']}"
    )
    if "finestre_run_escluse" in info:
        r = info["finestre_run_escluse"]
        print(f"finestre del run da evitare: {r['finestre']} da {[x['file'] for x in r['fonti']]}; impronta {r['impronta'][:16]}")
    print(f"giro: {info['totale_chiamate_chieste']} finestre richieste (tetto del pilota {PILOTA_P5S} se manca --max-finestre); prompt {_prompt_di(a)}")
    tot_chiamate = tot_in = tot_out = 0
    for forma, x in info["per_forma"].items():
        vv = [v for v in voci if v.forma == forma]
        tin = sum(int(len(v.prompt) / 3.5) for v in vv)
        tout = len(vv) * a.domande_per_finestra * TOKEN_USCITA_FORMA[forma]
        media = round(sum(len(v.prompt) for v in vv) / len(vv)) if vv else 0
        lingue = dict(Counter(v.d.lingua for v in vv))
        print(
            f"  {forma}: peso {x['peso']}, richieste {x['richieste']}, candidate {x['candidate']} "
            f"(escluse per oro{' o run' if 'escluse_oro_o_run' in x else ''} {x.get('escluse_oro', x.get('escluse_oro_o_run'))}, "
            f"libere {x['libere']}), assegnate {x['assegnate']}"
            + (f" (MANCANO {x['mancanti']})" if x["mancanti"] else "")
            + f", chiamate {len(vv)}, lingue {lingue}, prompt medio {media} caratteri, "
            f"token in ingresso ~{tin}, in uscita ~{tout}"
        )
        tot_chiamate += len(vv)
        tot_in += tin
        tot_out += tout
    tetti = tetti_a_secco(cartella_run(a) / "lavoro", a)
    entro = tot_chiamate <= tetti.chiamate and tot_in + tot_out <= tetti.token
    print(
        f"totale: STIMA CHIAMATE {tot_chiamate} (una per finestra), token in ingresso ~{tot_in}, in uscita ~{tot_out}; "
        f"tetti {vars(tetti)}; rientra_nei_tetti: {entro}"
    )
    if a.max_parallel > SOGLIA_RATE_LIMIT:
        print(f"ATTENZIONE: --max-parallel {a.max_parallel} sopra {SOGLIA_RATE_LIMIT} (rate limit osservati)")
    if "per_documento" in info:
        stampa_copertura(info, [f for f in P5.FORME if f in info["per_forma"]])
    primo = next((v for v in voci if not v.indice), None)
    if primo:
        print(f"esempio di id compito: {primo.tid}; prompt di {len(primo.prompt)} caratteri")
    print("dry-run: nessuna chiamata, nessun file scritto")


def stampa_copertura(info: dict, forme: list[str]) -> None:
    """Matrice documento x forma delle finestre assegnate (p5s2), con le libere e i documenti senza finestre."""
    per_forma = ", ".join(f"{f}: {info['per_forma'][f]['assegnate']}" for f in forme)
    print(f"min per forma: {info['min_per_forma']}; assegnate per forma {{{per_forma}}}")
    t = info.get("tabella_intestazioni")
    if t:
        print(
            f"tabella: {t['finestre_tabella_assegnate']} finestre con intestazione nota, righe valide della tabella "
            f"min-max {t['righe_valide_min_max']}, intestazione piu' lunga {t['caratteri_intestazione_max']} caratteri"
        )
    sigle = {f: P5.SUFFISSO_FORMA[f] for f in forme}
    print("copertura per documento (assegnate per forma; libere = finestre utili non escluse; lg):")
    print("  " + "doc".ljust(10) + " lg " + " ".join(sigle[f].rjust(3) for f in forme) + "  TOT libere/utili")
    mancanti = []
    for doc, x in info["per_documento"].items():
        riga = " ".join(str(x["assegnate_per_forma"][f]).rjust(3) for f in forme)
        print(f"  {doc[:10].ljust(10)} {x['lingua']}  {riga}  {str(x['assegnate']).rjust(3)} {x['libere']}/{x['utili']}")
        if not x["assegnate"]:
            mancanti.append((doc, x["motivo_senza_finestre"]))
    n = len(info["per_documento"])
    print(f"documenti con almeno una finestra: {n - len(mancanti)} su {n}")
    for doc, motivo in mancanti:
        print(f"  SENZA finestre: {doc}: {motivo}")


def stampa_prompt(voci: list[Voce], n: int, forme: list[str]) -> None:
    """Stampa fino a ``n`` prompt completi, uno per forma e lingua (il primo della forma in quella lingua). Nessuna
    chiamata a nessun servizio."""
    stampati = 0
    for forma in forme:
        for lingua in V2.LINGUE:
            if stampati >= n:
                return
            v = next((x for x in voci if x.forma == forma and x.d.lingua == lingua and not x.indice), None)
            if v is None:
                print(f"===== {forma} / {lingua}: nessuna finestra assegnata in questa lingua =====")
                continue
            print(f"===== PROMPT {forma} / {lingua} (id {v.tid}, {len(v.prompt)} caratteri) =====")
            print(v.prompt)
            print(f"===== FINE {forma} / {lingua} =====")
            stampati += 1


# ------------------------------------------------------------------------------------ cartella e run


def cartella_run(a: argparse.Namespace) -> Path:
    return Path(a.out_root) / f"{nome_run(a)}"


def nome_run(a: argparse.Namespace) -> str:
    if _prompt_di(a) in V2.PROMPT_FETTA:  # fetta interna: data/synth-v2/fetta-<fetta>-p5s-luna-<run>
        return f"fetta-{a.fetta}-{_prompt_di(a)}-luna-{a.run}"
    return f"{a.split}-{_prompt_di(a)}-luna-{a.run}"


def _prompt_di(a: argparse.Namespace) -> str:
    """Il prompt del giro (``p4`` o ``p4t``); ``a.prompt`` lo fissa ``risolvi_prompt`` prima di ogni percorso."""
    return getattr(a, "prompt", None) or V2.PROMPT


def risolvi_prompt(a: argparse.Namespace) -> None:
    """Fissa ``a.prompt`` prima di ogni percorso di cartella.

    ``esegui``: ``--prompt``, o p4. ``ricostruisci``/``stima`` senza ``--prompt``: il prompt del run esistente, cioe'
    il ``prompt`` di ``run.json`` (se manca, p4); se il run esiste sia in p4 sia in p4t serve ``--prompt``; se non esiste
    nessuna delle due cartelle, p4. Il run.json deve dire lo stesso della cartella. Non crea nulla.

    ``p5s`` (fetta) non si deduce mai: ``--prompt p5s --fetta`` vanno dati insieme anche per ricostruisci e stima
    (``validazione_fetta`` lo controlla prima di leggere qualunque documento).
    """
    if a.prompt in V2.PROMPT_FETTA or getattr(a, "fetta", None) is not None:
        a.prompt = a.prompt or V2.PROMPT_SLICE
        return
    if a.prompt is not None or a.cmd == "esegui":
        a.prompt = a.prompt or V2.PROMPT
        return
    esistenti = [
        p
        for p in V2.PROMPT_SENZA_FORME
        if (Path(a.out_root) / f"{a.split}-{p}-luna-{a.run}").is_dir()
    ]
    if len(esistenti) > 1:
        raise ValueError(f"il run {a.run!r} esiste sia in p4 sia in p4t: indica --prompt")
    if not esistenti:
        a.prompt = V2.PROMPT
        return
    cartella_prompt = esistenti[0]
    p = cartella_prompt
    info = Path(a.out_root) / f"{a.split}-{cartella_prompt}-luna-{a.run}" / "run.json"
    if info.is_file():
        p = json.loads(info.read_text("utf-8")).get("prompt", V2.PROMPT)
    if p != cartella_prompt:
        raise ValueError(
            f"il run {a.run!r} sta in {cartella_prompt} ma run.json dice prompt {p!r}: indica --prompt"
        )
    a.prompt = p


def parametri_bloccati(a: argparse.Namespace, tipi: list[str]) -> dict:
    out = {
        "prompt": _prompt_di(a),
        "domande_per_finestra": a.domande_per_finestra,
        "token_finestra": a.token_finestra,
        "token_passaggio": a.token_passaggio,
        "modello": MODELLO,
        "thinking": THINKING,
        "split": a.split,
        "tipi": sorted(tipi),
    }
    if _prompt_di(a) in V2.PROMPT_FETTA:  # solo p5s: i run.json di p4 e p4t non hanno queste chiavi
        forme = forme_scelte(a)
        out.update(
            {
                "fetta": a.fetta,
                "forme": sorted(forme),
                "quote": quote_forme(a, forme),
                "escludi_oro": sorted(_sha256(p) for p in percorsi_oro(a)),
            }
        )
    if _prompt_di(a) == V2.PROMPT_SLICE2:  # solo p5s2: il lock di p5s (pilota 1) non ha queste chiavi
        escluse, _fonti = finestre_di_run(getattr(a, "escludi_finestre_run", None) or [], a.fetta, a.out_root)
        out.update({"min_per_forma": a.min_per_forma, "escludi_finestre": impronta_finestre_escluse(escluse)})
    return out


def _valore_bloccato(vecchi: dict, chiave: str):
    """Il valore bloccato di un run; un run.json senza ``prompt`` e' di p4 (i run p4 precedenti non lo avevano)."""
    return vecchi.get(chiave, V2.PROMPT) if chiave == "prompt" else vecchi.get(chiave)


def verifica_lock(cart: Path, a: argparse.Namespace, tipi: list[str]) -> dict | None:
    """``run.json``: un run si riprende solo con gli stessi parametri che cambiano prompt, finestre o split."""
    p = cart / "run.json"
    if not p.is_file():
        return None
    vecchi = json.loads(p.read_text("utf-8"))
    nuovi = parametri_bloccati(a, tipi)
    chiavi = (
        CHIAVI_BLOCCATE
        + (CHIAVI_P5S if _prompt_di(a) in V2.PROMPT_FETTA else ())
        + (CHIAVI_P5S2 if _prompt_di(a) == V2.PROMPT_SLICE2 else ())
    )
    diversi = {
        k: (_valore_bloccato(vecchi, k), nuovi[k])
        for k in chiavi
        if _valore_bloccato(vecchi, k) != nuovi[k]
    }
    if diversi:
        raise ValueError(
            f"il run {a.run!r} e' bloccato su altri parametri {diversi}: usa un --run nuovo"
        )
    selezione = {
        k: vecchi.get(k) for k in ("seme", "piloto", "max_finestre", "finestre_per_documento")
    }
    nuova = {k: getattr(a, k) for k in selezione}
    if selezione != nuova:
        print(f"ATTENZIONE: selezione diversa dall'ultimo avvio {selezione} -> {nuova}", flush=True)
    return vecchi


def scrivi_lock(cart: Path, a: argparse.Namespace, tipi: list[str], vecchi: dict | None) -> None:
    info = {
        **(vecchi or {"creato": _ora()}),
        **parametri_bloccati(a, tipi),
        "seme": a.seme,
        "piloto": a.piloto,
        "max_finestre": a.max_finestre,
        "finestre_per_documento": a.finestre_per_documento,
        "coppie_per_documento": a.coppie_per_documento,
        "ultimo_avvio": _ora(),
    }
    G.scrivi_json_atomico(cart / "run.json", info)


def _tetti_nuovi(a: argparse.Namespace) -> RR.Tetti:
    """Tetti di un run senza ``budget.json``: i default del runner p3; per p5s le chiamate sono al piu' le finestre del
    giro (pilota 150). Una volta scritto ``budget.json`` non si rialza con ``--max-finestre``: serve ``--max-chiamate``
    o un ``--run`` nuovo."""
    t = RR.Tetti(chiamate_sol=0, **G.TETTI_DEFAULT)
    if _prompt_di(a) in V2.PROMPT_FETTA:
        t.chiamate = totale_finestre_p5s(a)
    return t


def tetti_del_run(lavoro: Path, a: argparse.Namespace) -> RR.Tetti:
    """Tetti del run: quelli scritti in ``budget.json``, poi i valori espliciti; default come il runner p3."""
    p = lavoro / "budget.json"
    t = RR.Tetti.da_file(p) if p.is_file() else _tetti_nuovi(a)
    if a.max_chiamate is not None:
        t.chiamate = a.max_chiamate
    if a.max_token is not None:
        t.token = a.max_token
    if a.max_chiamate_ora is not None:
        t.chiamate_ora = a.max_chiamate_ora
    t.chiamate_sol = 0  # nessuna chiamata Sol in questo runner
    lavoro.mkdir(parents=True, exist_ok=True)
    t.salva(p)
    return t


def tetti_a_secco(lavoro: Path, a: argparse.Namespace) -> RR.Tetti:
    """I tetti che userebbe il run, senza scrivere nulla."""
    if (lavoro / "budget.json").is_file():
        return RR.Tetti.da_file(lavoro / "budget.json")
    t = _tetti_nuovi(a)
    for k, v in (
        ("chiamate", a.max_chiamate),
        ("token", a.max_token),
        ("chiamate_ora", a.max_chiamate_ora),
    ):
        if v is not None:
            setattr(t, k, v)
    return t


# ------------------------------------------------------------------------------- uscite e riepilogo


def statistiche(
    voci: list[Voce], domande: list[dict], log: list[dict], mancanti: int, prompt: str = V2.PROMPT
) -> dict:
    motivi: Counter = Counter()
    for r in log:
        motivi.update(r["motivi"])
    per_tipo: dict[str, dict] = {}
    for tipo in V2.TIPI:
        vv = [v for v in voci if v.tipo == tipo]
        if not vv:
            continue
        righe = [r for r in log if r["tipo"] == tipo and r["scarti"] != ["finestra_di_indice"]]
        proposte = sum(r["proposte"] for r in righe)
        tenute = [q for q in domande if q["type"] == tipo]
        tok = sum(r.get("token") or 0 for r in righe)
        sov = [q["sovrapposizione_lessicale"] for q in tenute]
        per_tipo[tipo] = {
            "finestre_pianificate": len(vv),
            "chiamate_pianificate": sum(1 for v in vv if not v.indice),
            "finestre_indice": sum(1 for v in vv if v.indice),
            "proposte": proposte,
            "tenute": len(tenute),
            "tasso_di_tenuta": round(len(tenute) / proposte, 4) if proposte else None,
            "sovrapposizione_lessicale_media": round(sum(sov) / len(sov), 4) if sov else None,
            "token_per_domanda_tenuta": round(tok / len(tenute)) if tenute and tok else None,
        }
    sov_tutte = [q["sovrapposizione_lessicale"] for q in domande]
    tok_tutti = sum(r.get("token") or 0 for r in log)
    out = {
        "prompt": prompt,
        "finestre_pianificate": len(voci),
        "chiamate_pianificate": sum(1 for v in voci if not v.indice),
        "finestre_indice": sum(1 for v in voci if v.indice),
        "finestre_mancanti": mancanti,
        "json_non_valido": sum(1 for r in log if "json_non_valido" in r["motivi"]),
        "proposte": sum(r["proposte"] for r in log),
        "accettate": len(domande),
        "tasso_di_tenuta": round(len(domande) / max(sum(r["proposte"] for r in log), 1), 4),
        "per_tipo": per_tipo,
        "motivi_di_scarto": dict(motivi.most_common()),
        "sovrapposizione_lessicale_media": round(sum(sov_tutte) / len(sov_tutte), 4)
        if sov_tutte
        else None,
        "token_per_domanda_tenuta": round(tok_tutti / len(domande))
        if domande and tok_tutti
        else None,
        "tipi": dict(Counter(q["type"] for q in domande)),
        "lingue": dict(Counter(q["lingua"] for q in domande)),
        "documenti_con_domande": len({q["doc_id"] for q in domande}),
    }
    if prompt in V2.PROMPT_FETTA:
        out["per_forma"] = statistiche_per_forma(voci, domande, log)
    return out


def statistiche_per_forma(voci: list[Voce], domande: list[dict], log: list[dict]) -> dict:
    """Per forma (p5s): chiamate, proposte, tenute, tasso, parole medie, sovrapposizione, lingue, motivi di scarto."""
    per_forma: dict[str, dict] = {}
    for forma in P5.FORME:
        vv = [v for v in voci if v.forma == forma]
        if not vv:
            continue
        righe = [r for r in log if r.get("forma") == forma]
        proposte = sum(r["proposte"] for r in righe)
        tenute = [q for q in domande if q.get("forma") == forma]
        motivi: Counter = Counter()
        for r in righe:
            motivi.update(r["motivi"])
        sov = [q["sovrapposizione_lessicale"] for q in tenute]
        parole = [len(q["question"].split()) for q in tenute]
        tok = sum(r.get("token") or 0 for r in righe)
        cella = {
            "chiamate_pianificate": len(vv),
            "proposte": proposte,
            "tenute": len(tenute),
            "tasso_di_tenuta": round(len(tenute) / proposte, 4) if proposte else None,
            "parole_domanda_medie": round(sum(parole) / len(parole), 1) if parole else None,
            "sovrapposizione_lessicale_media": round(sum(sov) / len(sov), 4) if sov else None,
            "token_per_domanda_tenuta": round(tok / len(tenute)) if tenute and tok else None,
            "lingue": dict(Counter(q["lingua"] for q in tenute)),
            "motivi_di_scarto": dict(motivi.most_common()),
        }
        if forma == "coppia":
            cella["coppie_complete"] = len({q["pair_id"] for q in tenute})
        per_forma[forma] = cella
    return per_forma


def scrivi_uscite(
    a: argparse.Namespace, voci: list[Voce], ids_altri: set[str], extra: dict | None = None
) -> dict:
    cart = cartella_run(a)
    prompt = _prompt_di(a)
    domande, log, mancanti = ricostruisci(
        voci, cart / "lavoro", nome_run(a), a.split, ids_altri, prompt, getattr(a, "fetta", None)
    )
    G.scrivi_jsonl_atomico(cart / f"{nome_run(a)}.jsonl", domande)
    G.scrivi_jsonl_atomico(cart / f"{nome_run(a)}.tentativi.jsonl", log)
    stat = statistiche(voci, domande, log, mancanti, prompt)
    stat.update(extra or {})
    return stat


def stampa_a_secco(
    a: argparse.Namespace,
    docs: list[synth.DocumentoSintesi],
    scelti: list[synth.DocumentoSintesi],
    voci: list[Voce],
    tipi: list[str],
    ids_altri: set[str],
) -> None:
    etichetta = {"train": "training", "dev": "dev", "test": "test (sigillato)"}[a.split]
    print(
        f"documenti di {etichetta}: {len(docs)} (disgiunti da {len(ids_altri)} id di altri split: verificato)"
    )
    if a.piloto:
        print(f"pilota: {len(scelti)} documenti stratificati per lingua e tipo (seme {a.seme})")
    tetto = tetto_per_tipo(a, len(tipi))
    print(
        f"tipi: {', '.join(tipi)}; prompt: {_prompt_di(a)}; tetto di chiamate per tipo: {tetto if tetto is not None else 'nessuno'}"
    )
    tot_chiamate = tot_in = tot_out = 0
    for tipo in tipi:
        vv = [v for v in voci if v.tipo == tipo]
        chiamate = [v for v in vv if not v.indice]
        tin = sum(int(len(v.prompt) / 3.5) for v in chiamate)
        tout = len(chiamate) * a.domande_per_finestra * TOKEN_USCITA[tipo]
        media = round(sum(len(v.prompt) for v in chiamate) / len(chiamate)) if chiamate else 0
        print(
            f"  {tipo}: {'coppie' if tipo == 'multihop2' else 'finestre'} {len(vv)}, chiamate {len(chiamate)}, "
            f"d'indice saltate {len(vv) - len(chiamate)}, prompt medio {media} caratteri, "
            f"token in ingresso ~{tin}, token in uscita ~{tout}"
        )
        tot_chiamate += len(chiamate)
        tot_in += tin
        tot_out += tout
    tetti = tetti_a_secco(cartella_run(a) / "lavoro", a)
    entro = tot_chiamate <= tetti.chiamate and tot_in + tot_out <= tetti.token
    print(
        f"totale: chiamate {tot_chiamate}, token in ingresso ~{tot_in}, in uscita ~{tot_out}; "
        f"tetti {vars(tetti)}; rientra_nei_tetti: {entro}"
    )
    if a.max_parallel > SOGLIA_RATE_LIMIT:
        print(
            f"ATTENZIONE: --max-parallel {a.max_parallel} sopra {SOGLIA_RATE_LIMIT} (rate limit osservati)"
        )
    primo = next((v for v in voci if not v.indice), None)
    if primo:
        print(f"esempio di id compito: {primo.tid}; prompt di {len(primo.prompt)} caratteri")
    print("dry-run: nessuna chiamata, nessun file scritto")


def prepara_giro(a: argparse.Namespace):
    """(documenti, id di altri split, documenti scelti, tipi, voci, selezione). ``selezione`` e' ``{}`` per p4 e p4t;
    per p5s ha i conteggi della fetta (documenti, finestre escluse per l'oro, pool e assegnazione per forma)."""
    docs, ids_altri = carica_documenti(a.split)
    tipi = tipi_scelti(a)
    if _prompt_di(a) in V2.PROMPT_FETTA:
        scelti, doc_info = filtra_fetta(docs, a.fetta)
        voci, info = costruisci_voci_p5s(scelti, a)
        return docs, ids_altri, scelti, tipi, voci, {**info, "documenti": doc_info}
    scelti = G.stratifica(docs, a.piloto, a.seme) if a.piloto else docs
    return docs, ids_altri, scelti, tipi, costruisci_voci(scelti, tipi, a), {}


def cmd_esegui(a: argparse.Namespace, esecutore: Callable | None = None) -> int:
    docs, ids_altri, scelti, tipi, voci, selezione = prepara_giro(a)
    cart = cartella_run(a)
    lavoro = cart / "lavoro"
    if getattr(a, "stampa_prompt", 0):  # solo prompt a video: nessuna chiamata, nessun file
        stampa_prompt(voci, a.stampa_prompt, forme_scelte(a))
        return 0
    if a.dry_run:
        if selezione:
            stampa_a_secco_p5s(a, scelti, voci, selezione, selezione["documenti"], ids_altri)
        else:
            stampa_a_secco(a, docs, scelti, voci, tipi, ids_altri)
        return 0
    vecchi = verifica_lock(cart, a, tipi)
    scrivi_lock(cart, a, tipi, vecchi)
    tetti = tetti_del_run(lavoro, a)
    compiti = compiti_di(voci)
    print(
        f"run {nome_run(a)}: {len(scelti)} documenti, {len(voci)} voci ({len(compiti)} chiamate, "
        f"{len(voci) - len(compiti)} d'indice saltate); tipi {tipi}; tetti {vars(tetti)}",
        flush=True,
    )
    if selezione:
        print(
            f"finestre escluse per sovrapposizione con l'oro: {selezione['finestre']['escluse_oro']} "
            f"(libere {selezione['finestre']['libere']})",
            flush=True,
        )
    ris = {"fermato": None, "eseguiti": 0, "da_cache": 0}
    stat: dict = {}
    try:
        with G.quota_con_json(V2.valida_uscita_p5s if selezione else V2.valida_uscita):
            ris = RR.esegui_compiti(
                compiti,
                lavoro,
                tetti,
                max_parallel=a.max_parallel,
                dimensione_pezzo=a.pezzo,
                esecutore=esecutore,
                valida=valida_compito,
                controlla_strata=False,
                livelli="genera",
            )
    finally:
        stat = scrivi_uscite(
            a,
            voci,
            ids_altri,
            extra={
                "fermato": ris["fermato"],
                "eseguiti_ora": ris["eseguiti"],
                "da_cache_ora": ris["da_cache"],
                **({"selezione": selezione} if selezione else {}),
            },
        )
    stat["registro"] = RR.Registro(lavoro / "registro.jsonl").totali()
    G.scrivi_json_atomico(cart / "riepilogo.json", {"aggiornato": _ora(), **stat})
    print(json.dumps(stat, ensure_ascii=False, indent=2), flush=True)
    if ris["fermato"]:
        return 3
    return 4 if stat["finestre_mancanti"] else 0


def cmd_ricostruisci(a: argparse.Namespace) -> int:
    cart = cartella_run(a)
    tipi = tipi_scelti(a)
    verifica_lock(cart, a, tipi)
    docs, ids_altri, scelti, tipi, voci, selezione = prepara_giro(a)
    stat = scrivi_uscite(a, voci, ids_altri, extra={"selezione": selezione} if selezione else None)
    G.scrivi_json_atomico(cart / "riepilogo.json", {"aggiornato": _ora(), **stat})
    print(json.dumps(stat, ensure_ascii=False, indent=2))
    return 0


def tipi_per_stima(
    log: list[dict], registro: list[dict], tipo: str
) -> tuple[list[dict], list[dict]]:
    return [r for r in log if r.get("tipo") == tipo], [
        r for r in registro if r.get("id") and V2.tipo_da_id(r["id"]) == tipo
    ]


def cmd_stima(a: argparse.Namespace) -> int:
    cart = cartella_run(a)
    log = leggi_jsonl(cart / f"{nome_run(a)}.tentativi.jsonl")
    if not log:
        print(
            "nessun log delle finestre: lancia prima 'esegui' (o 'ricostruisci')", file=sys.stderr
        )
        return 1
    reg = RR.Registro(cart / "lavoro" / "registro.jsonl").righe()
    ris: dict = {"globale": G.calcola_stima(log, reg, a.target, None), "per_tipo": {}}
    for tipo in V2.TIPI:
        lt, rt = tipi_per_stima(log, reg, tipo)
        if lt:
            ris["per_tipo"][tipo] = G.calcola_stima(lt, rt, a.target, None)
    if _prompt_di(a) in V2.PROMPT_FETTA:
        ris["per_forma"] = {}
        for forma in P5.FORME:
            lt = [r for r in log if r.get("forma") == forma]
            rt = [r for r in reg if r.get("id") and V2.forma_da_id(r["id"]) == forma]
            if lt:
                ris["per_forma"][forma] = G.calcola_stima(lt, rt, a.target, None)
    domande = leggi_jsonl(cart / f"{nome_run(a)}.jsonl")
    ris["domande_per_tipo"] = dict(Counter(q["type"] for q in domande))
    if _prompt_di(a) in V2.PROMPT_FETTA:
        ris["domande_per_forma"] = dict(Counter(q.get("forma") for q in domande))
    ris["domande_per_lingua"] = dict(Counter(q["lingua"] for q in domande))
    G.scrivi_json_atomico(cart / "stima.json", ris)
    print(json.dumps(ris, ensure_ascii=False, indent=2))
    return 0 if "errore" not in ris["globale"] else 1


# ------------------------------------------------------------------------------------------- CLI


def aggiungi_comuni(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--run",
        required=True,
        help="nome del run: cartella data/synth-v2/<split>-<prompt>-luna-<run>",
    )
    p.add_argument(
        "--split",
        choices=SPLIT_AMMESSI,
        default=None,
        help="train (default), dev, test (sigillato: vuole --confermo-test-sigillato). Con --fetta: solo dev (o omesso)",
    )
    p.add_argument("--tipo", choices=("tutti", *V2.TIPI), default="tutti")
    p.add_argument(
        "--prompt",
        choices=V2.PROMPT_AMMESSI,
        default=None,
        help="p4 (dev e test; default di esegui), p4t (training), p5s o p5s2 (fetta interna: vogliono --fetta, e "
        "viceversa; p5s2 = p5s corretto dopo il pilota 1). Con ricostruisci/stima senza --prompt: quello del run "
        "(p5s e p5s2 non si deducono)",
    )
    p.add_argument(
        "--fetta",
        choices=FETTE,
        default=None,
        help="fetta interna (docs/13): documenti di data/slice-interna/split.json con questa etichetta, "
        "intersecati con i principali del dev; vuole --prompt p5s o p5s2; incompatibile con --split train e test",
    )
    p.add_argument(
        "--forme",
        default=None,
        help=f"(p5s) forme separate da virgola (default tutte): {','.join(P5.FORME)}",
    )
    p.add_argument(
        "--quote",
        default=None,
        help="(p5s) pesi relativi 'forma=peso,...' (default docs/13 §3: "
        + ",".join(f"{k}={v}" for k, v in P5.QUOTE_DEFAULT.items())
        + ")",
    )
    p.add_argument(
        "--escludi-oro",
        type=Path,
        nargs="+",
        default=None,
        help="(p5s) jsonl con answer_char_spans e doc_id: si scarta ogni finestra che tocca uno span, anche di 1 "
        "carattere (default per la fetta: dev1, p2r1-dev e Luna-dev)",
    )
    p.add_argument(
        "--escludi-finestre-run",
        nargs="+",
        default=None,
        metavar="RUN",
        help="(p5s2) run della fetta (nome, es. pilota1; o cartella o .tentativi.jsonl) le cui finestre NON si "
        "riusano: si scarta ogni finestra che ne tocca una",
    )
    p.add_argument(
        "--min-per-forma",
        type=int,
        default=0,
        help="(p5s2) almeno N finestre per forma (o tutte quelle libere se meno): le forme sopra il minimo cedono "
        f"il surplus; il pilota 2 usa {MINIMO_PER_FORMA_PILOTA}",
    )
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--domande-per-finestra", type=int, default=3)
    p.add_argument("--token-finestra", type=int, default=TOKEN_FINESTRA)
    p.add_argument("--token-passaggio", type=int, default=TOKEN_PASSAGGIO)
    p.add_argument(
        "--seed",
        dest="seme",
        type=int,
        default=0,
        help="seme della selezione (finestre, coppie, pilota)",
    )
    p.add_argument(
        "--piloto", type=int, default=0, help="N documenti stratificati per lingua e tipo"
    )
    p.add_argument(
        "--max-finestre",
        type=int,
        default=None,
        help=f"chiamate totali del giro, divise fra i tipi (con --piloto: {PILOTA_FINESTRE})",
    )
    p.add_argument(
        "--finestre-per-documento", type=int, default=0, help="0 = tutte (pilota: ripartite)"
    )
    p.add_argument(
        "--coppie-per-documento",
        type=int,
        default=COPPIE_PER_DOCUMENTO,
        help="coppie multihop per documento",
    )
    p.add_argument(
        "--confermo-test-sigillato",
        action="store_true",
        help="obbligatorio con --split test: il test non si apre prima del gate G3",
    )


def aggiungi_esecuzione(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--max-parallel",
        type=int,
        default=MAX_PARALLEL_DEFAULT,
        help=f"compiti in parallelo, da 1 a {MAX_PARALLEL_LIMITE} (sopra {SOGLIA_RATE_LIMIT} avvisa)",
    )
    p.add_argument(
        "--pezzo",
        type=int,
        default=64,
        help="compiti per pezzo (l'interruttore guarda a fine pezzo)",
    )
    p.add_argument(
        "--max-chiamate",
        type=int,
        default=None,
        help=f"tetto cumulativo (default {G.TETTI_DEFAULT['chiamate']})",
    )
    p.add_argument(
        "--max-token",
        type=int,
        default=None,
        help=f"tetto cumulativo (default {G.TETTI_DEFAULT['token']})",
    )
    p.add_argument("--max-chiamate-ora", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--stampa-prompt",
        type=int,
        default=0,
        metavar="N",
        help="stampa N prompt completi (uno per forma e lingua) e termina: nessuna chiamata, nessun file",
    )


def costruisci_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("esegui", help="finestre e coppie -> Luna -> domande (o --dry-run)")
    aggiungi_comuni(e)
    aggiungi_esecuzione(e)
    e.set_defaults(f=cmd_esegui)
    r = sub.add_parser("ricostruisci", help="riscrive le uscite dalla cache, senza chiamate")
    aggiungi_comuni(r)
    r.set_defaults(f=cmd_ricostruisci)
    s = sub.add_parser("stima", help="domande tenute per tipo ed estrapolazione a --target")
    aggiungi_comuni(s)
    s.add_argument("--target", type=int, default=50_000)
    s.set_defaults(f=cmd_stima)
    return ap


def validazione_fetta(a: argparse.Namespace) -> str | None:
    """Coerenza delle opzioni della fetta interna, PRIMA di leggere qualunque documento."""
    fetta, p5s = a.fetta is not None, a.prompt in V2.PROMPT_FETTA
    if fetta != p5s:
        return "--prompt p5s o p5s2 e --fetta vanno dati insieme (la fetta interna usa solo i prompt p5s e p5s2)"
    if not fetta:
        if a.forme or a.quote or a.escludi_oro:
            return "--forme, --quote e --escludi-oro valgono solo con --prompt p5s o p5s2 e --fetta"
        if a.min_per_forma or a.escludi_finestre_run:
            return "--min-per-forma e --escludi-finestre-run valgono solo con --prompt p5s2 --fetta"
        return None
    if a.prompt != V2.PROMPT_SLICE2 and (a.min_per_forma or a.escludi_finestre_run):
        return "--min-per-forma e --escludi-finestre-run valgono solo con --prompt p5s2 (p5s resta com'era nel pilota 1)"
    if a.min_per_forma < 0:
        return "--min-per-forma non puo' essere negativo"
    if a.split_esplicito not in (None, "dev"):
        return (
            f"--fetta e' incompatibile con --split {a.split_esplicito}: la fetta e' fatta solo di documenti del dev "
            "(il test resta sigillato)"
        )
    if a.confermo_test_sigillato:
        return "--confermo-test-sigillato non vale con --fetta: la fetta non apre il test"
    if a.tipo != "tutti":
        return "--tipo non vale con p5s: scegli le forme con --forme"
    if a.piloto:
        return "--piloto non vale con --fetta: si usano tutti i documenti della fetta (il tetto e' --max-finestre)"
    return None


def main(argv: list[str] | None = None, esecutore: Callable | None = None) -> int:
    ap = costruisci_parser()
    a = ap.parse_args(argv)
    a.split_esplicito = a.split
    if a.split is None:
        a.split = "dev" if a.fetta is not None else "train"
    if a.cmd == "esegui" and not 1 <= a.max_parallel <= MAX_PARALLEL_LIMITE:
        print(f"--max-parallel deve stare fra 1 e {MAX_PARALLEL_LIMITE}", file=sys.stderr)
        return 2
    if a.domande_per_finestra < 1:
        print("--domande-per-finestra deve essere >= 1", file=sys.stderr)
        return 2
    msg = validazione_fetta(a) or gate_test(a)
    if msg:  # prima di leggere qualsiasi documento, anche con --dry-run
        print(f"ERRORE: {msg}", file=sys.stderr)
        return 2
    try:
        risolvi_prompt(a)
        if a.cmd == "esegui":
            return a.f(a, esecutore)
        return a.f(a)
    except (ValueError, AssertionError, FileNotFoundError) as e:
        print(f"ERRORE: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    t0 = time.time()
    codice = main()
    print(f"({time.time() - t0:.0f} s)", file=sys.stderr)
    sys.exit(codice)
