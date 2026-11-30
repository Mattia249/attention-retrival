"""Assemblaggio e valutazione della Fase 1 della riparazione (piano: ``data/jobs/piano-workflow-gpt.md`` §4, §6).

Sottocomandi (nessuna chiamata a modelli, solo lettura dei file di ``OUT`` e scrittura delle uscite):
  assembla  legge azioni/riscritture/verifica/giudice e scrive ``<prefisso>.jsonl``, ``.scartate.jsonl`` e
            ``.modifiche.jsonl`` (i controlli negativi restano fuori); stampa i conteggi.
  valuta    scrive ``<insieme>_report.json`` e ``<insieme>_report.md`` (difetti noti, puliti, controlli, resa, costi,
            segnali del triage), calcolando gli stati in memoria: non serve aver eseguito ``assembla``.

Con file mancanti entrambi funzionano: le fasi non ancora eseguite risultano "in attesa" e gli item ``in_attesa``.
Per provare su una cartella diversa dalla vera: ``--out``, ``--dev``, ``--estratti``.

``--livelli NOME`` (default ``r1``): variante di modelli. Con ``r1`` si legge e si scrive in OUT come sempre; con un
altro nome i risultati si leggono da ``OUT/<NOME>/`` e le uscite (assemblaggio, report) si scrivono li'. Gli input
condivisi e il registro delle chiamate restano in OUT; i costi sono quelli del livello scelto (il report mette a
confronto anche gli altri livelli). Se esiste ``controllo_l1.jsonl`` il report ha la sezione "Advisor del livello banale".
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ar.data import riparazione as R  # noqa: E402
from ar.data import riparazione_assembla as A  # noqa: E402

DEV = ROOT / "data" / "synth" / "dev-p2-2026-11-24.jsonl"
ESTRATTI = ROOT / "data" / "extracted"
OUT = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24"
PREFISSO = "dev-p2r1-2026-11-24"


def _comuni(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--insieme", choices=A.INSIEMI, default="fase1")
    sp.add_argument(
        "--livelli",
        choices=list(R.LIVELLI),
        default="r1",
        help="variante di modelli: i risultati stanno in OUT/<NOME>/ (r1: direttamente in OUT)",
    )
    sp.add_argument("--out", type=Path, default=OUT, help="cartella dei file della riparazione")
    sp.add_argument("--dev", type=Path, default=DEV, help="jsonl dei record originali di dev")
    sp.add_argument(
        "--estratti", type=Path, default=ESTRATTI, help="cartella con <doc_id>/text.txt"
    )


def _carica(a: argparse.Namespace):
    """(esiti, gid dell'insieme in ordine di dev, originali per qid) oppure None se mancano i file di base."""
    try:
        esiti = A.carica_esiti(a.out, a.livelli)
    except FileNotFoundError as e:
        print(f"ERRORE: {e}", file=sys.stderr)
        return None
    if not a.dev.exists():
        print(f"ERRORE: file di dev non trovato: {a.dev}", file=sys.stderr)
        return None
    originali = {r["qid"]: r for r in A.leggi_jsonl(a.dev)}
    posizione = {q: i for i, q in enumerate(originali)}
    gids = sorted(
        A.gid_insieme(a.insieme, esiti),
        key=lambda g: (posizione.get(esiti.chiave[g]["qid"], len(posizione)), g),
    )
    return esiti, gids, originali


def _fasi_in_attesa(esiti: A.Esiti) -> None:
    for nome, f in A.FILE_FASI.items():
        n = esiti.righe_fase(nome)
        print(f"  {nome} ({f}): " + ("in attesa (file mancante)" if n is None else f"{n} righe"))
    for av in esiti.avvisi:
        print(f"  avviso: {av}")


def cmd_assembla(a: argparse.Namespace) -> int:
    caricati = _carica(a)
    if caricati is None:
        return 2
    esiti, gids, originali = caricati
    prefisso = a.prefisso or (PREFISSO if a.insieme == "tutti" else f"{PREFISSO}.{a.insieme}")
    fin, scart, modif, attesa = A.assembla(
        gids,
        originali,
        esiti.items,
        esiti.chiave,
        esiti.azioni,
        esiti.riscritture,
        esiti.verifiche,
        esiti.giudizi,
        A.testo_documento(a.estratti),
    )
    cartella = A.cartella_livelli(a.out, a.livelli)
    cartella.mkdir(parents=True, exist_ok=True)
    A.scrivi_jsonl(cartella / f"{prefisso}.jsonl", fin)
    A.scrivi_jsonl(cartella / f"{prefisso}.scartate.jsonl", scart)
    A.scrivi_jsonl(cartella / f"{prefisso}.modifiche.jsonl", modif)
    n_inv = len(fin) - len(modif)
    n_controlli = sum(1 for g in gids if A.e_controllo(esiti.chiave, g))
    print(f"assemblaggio '{a.insieme}' (livelli {a.livelli}) -> {cartella / prefisso}.*")
    print(
        f"invariate {n_inv}, modificate {len(modif)}, scartate {len(scart)}, in attesa {len(attesa)} "
        f"(controlli negativi esclusi: {n_controlli})"
    )
    _fasi_in_attesa(esiti)
    if attesa:
        print(f"ATTENZIONE: {len(attesa)} item in attesa: le uscite sono parziali")
    return 0


def cmd_valuta(a: argparse.Namespace) -> int:
    caricati = _carica(a)
    if caricati is None:
        return 2
    esiti, gids, originali = caricati
    if not esiti.etichette:
        print(f"ERRORE: {a.out / 'etichette.json'} manca o e' vuoto", file=sys.stderr)
        return 2
    quando = datetime.now(UTC).isoformat(timespec="seconds")
    rep = A.valuta(esiti, gids, originali, A.testo_documento(a.estratti), a.insieme, quando)
    cartella = A.cartella_livelli(a.out, a.livelli)
    cartella.mkdir(parents=True, exist_ok=True)
    (cartella / f"{a.insieme}_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    (cartella / f"{a.insieme}_report.md").write_text(
        A.report_md(rep), encoding="utf-8", newline="\n"
    )
    print(A.riepilogo_terminale(rep))
    print(f"scritto {cartella / (a.insieme + '_report.json')} e .md")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sa = sub.add_parser("assembla", help="scrive dev-p2r1.*.jsonl, scartate e modifiche")
    _comuni(sa)
    sa.add_argument("--prefisso", default=None, help=f"default: {PREFISSO}.<insieme>")
    sa.set_defaults(f=cmd_assembla)
    sv = sub.add_parser("valuta", help="scrive <insieme>_report.json e .md")
    _comuni(sv)
    sv.set_defaults(f=cmd_valuta)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
