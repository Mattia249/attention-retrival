"""Orchestratore della Fase 2 della riparazione delle domande: set intero, a tranche riprendibili.

Piano: ``data/jobs/piano-workflow-gpt.md`` (§4 Fase 2, §5 salvaguardia della quota, §5bis livelli). Ogni tranche e' una fetta
di ``--tranche-dim`` item (ordine dei gid) con i suoi file in ``OUT/fase2/tNNN/``; ``lavoro/`` (budget, cache, registro)
e' condiviso con la Fase 1, quindi i tetti di ``budget.json`` valgono per tutto.

Sottocomandi
  run       per ogni tranche non ancora completata: triage -> decidi (``--campione-puliti 1.0``: il giudice vede OGNI
            item) -> ripara -> verifica -> giudica, chiamando i sottocomandi di ``revisione_gpt.py`` (in-process). Lo stato
            sta in ``OUT/fase2/stato.json`` (scritto a ogni passo): una tranche interrotta riprende dal primo passo non
            fatto e una completata non si rifa'. Ci si ferma PRIMA di una nuova tranche se: c'e' ``lavoro/STOP`` o
            ``lavoro/PAUSA.json``; un tetto di ``budget.json`` e' raggiunto o la tranche (stima) non ci sta; il consumo del
            run (+ la previsione della tranche) supera ``--max-token-run``; il guardiano Strata rifiuta. Un sottocomando che
            fallisce ferma tutto (mai un nuovo tentativo in ciclo). Codici: 0 tutto fatto, 3 fermo per scelta (tetti,
            STOP, PAUSA, Strata, interruttore), 1 errore di un sottocomando, 2 uso sbagliato. ``--dry-run``: solo il piano
            per tranche (compiti e token stimati per modello), nessun modello e nessuna scrittura.
  stato     avanzamento, consumo, stima del residuo (token e chiamate Sol) estrapolando dalle tranche fatte.
  unisci    concatena le tranche completate in ``OUT/fase2/dev-p2r1-fase2.jsonl`` (+ ``.scartate.jsonl`` e
            ``.modifiche.jsonl``) con le regole di ``assembla`` e scrive ``report.json`` / ``report.md``. Non tocca mai i
            file della Fase 1.
  campione  campione riproducibile per l'audit cieco (``audit_in.json``; la chiave per valutarlo sta a parte in
            ``audit_chiave.json``).

Nessuna funzione qui chiama un modello se non attraverso ``revisione_gpt.py`` / ``riparazione_run.esegui_compiti``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import random
import re
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ar.data import riparazione as R  # noqa: E402
from ar.data import riparazione_assembla as A  # noqa: E402
from ar.data import riparazione_fasi as RF  # noqa: E402
from ar.data import riparazione_run as RR  # noqa: E402


def _carica_rg():
    path = Path(__file__).resolve().parent / "revisione_gpt.py"
    spec = importlib.util.spec_from_file_location("revisione_gpt", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("revisione_gpt", mod)
    spec.loader.exec_module(mod)
    return mod


RG = sys.modules.get("revisione_gpt") or _carica_rg()

OUT = RG.OUT
DEV = RG.DEV
ESTRATTI = RG.ESTRATTI
PASSI = ("triage", "decidi", "ripara", "verifica", "giudica")
RAMPA_PRIMA_TRANCHE = 16
CAMPIONE_PULITI = 1.0
PREFISSO = "dev-p2r1-fase2"
VERSIONE_STATO = 1
STATO_COMPLETATA = "completata"
# stime di ripiego (per item) per ripara e verifica quando il registro non ha ancora righe di quei passi
RIPIEGO_REGISTRO = {"riscrittura": (0.2, 1500), "verifica": (0.27, 1800)}


def imposta_out(out: Path, dev: Path | None = None, estratti: Path | None = None) -> None:
    """Punta questo modulo e ``revisione_gpt`` a un'altra cartella ``OUT`` (prove, test)."""
    global OUT, DEV, ESTRATTI
    out = Path(out)
    OUT = out
    RG.OUT = out
    RG.CHIAVE = out / "chiave.json"
    RG.AZIONI = out / "azioni.jsonl"
    RG.RISCRITTURE = out / "riscritture.jsonl"
    RG.VERIFICA = out / "verifica.jsonl"
    RG.GIUDICE = out / "giudice.jsonl"
    if dev is not None:
        DEV = RG.DEV = Path(dev)
    if estratti is not None:
        ESTRATTI = RG.ESTRATTI = Path(estratti)


def _ora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def cartella_fase2(out: Path | None = None) -> Path:
    return (out or OUT) / "fase2"


def nome_tranche(i: int) -> str:
    return f"t{i:03d}"


def scrivi_json_atomico(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------- tranche


def gids_ordinati(items: dict[str, dict]) -> list[str]:
    return sorted(items)


def n_tranche(n_item: int, dim: int) -> int:
    return -(-n_item // dim)


def item_della_tranche(items: dict[str, dict], i: int, dim: int) -> list[dict]:
    """Gli item della tranche ``i`` (stessa fetta di ``--tranche i:dim`` di ``revisione_gpt``)."""
    return [items[g] for g in RG.fetta_tranche(gids_ordinati(items), f"{i}:{dim}")]


# ------------------------------------------------------------------------------------------- stato


def percorso_stato(out: Path | None = None) -> Path:
    return cartella_fase2(out) / "stato.json"


def leggi_stato(out: Path | None = None) -> dict | None:
    p = percorso_stato(out)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def nuovo_stato(livelli: str, dim: int, n_item: int) -> dict:
    return {
        "versione": VERSIONE_STATO,
        "livelli": livelli,
        "tranche_dim": dim,
        "n_item": n_item,
        "n_tranche": n_tranche(n_item, dim),
        "primo_avvio_t": None,
        "primo_avvio": None,
        "avvii": [],
        "tranche": {},
        "ultimo_arresto": None,
    }


def tranche_vuota(i: int, n_item: int) -> dict:
    return {
        "nome": nome_tranche(i),
        "item": n_item,
        "stato": "in_corso",
        "passi_fatti": [],
        "chiamate": 0,
        "token": 0,
        "chiamate_sol": 0,
        "token_sol": 0,
        "non_valide": 0,
        "per_famiglia": {},
        "durata_s": 0.0,
        "esiti": None,
        "motivo_arresto": None,
        "avvio": _ora(),
        "fine": None,
    }


def controlla_compatibilita(stato: dict, livelli: str, dim: int, n_item: int) -> str | None:
    """Un ``stato.json`` esistente vale solo per gli stessi parametri di partizione: altrimenti i nomi delle tranche
    indicherebbero item diversi."""
    for chiave, valore in (("livelli", livelli), ("tranche_dim", dim), ("n_item", n_item)):
        if stato.get(chiave) != valore:
            return (
                f"stato.json esistente con {chiave}={stato.get(chiave)!r}, richiesto {valore!r}: "
                "usa gli stessi parametri (o sposta la cartella fase2)"
            )
    return None


# ------------------------------------------------------------------------------------------ registro


def righe_registro(lavoro: Path) -> list[dict]:
    return RR.Registro(lavoro / "registro.jsonl").righe()


def somma_righe(righe: list[dict]) -> dict:
    """Chiamate, token, Sol, non valide e per famiglia di un gruppo di righe del registro."""
    per_famiglia: dict[str, dict] = defaultdict(lambda: {"chiamate": 0, "token": 0})
    for r in righe:
        f = A.famiglia_modello(r.get("modello"))
        per_famiglia[f]["chiamate"] += 1
        per_famiglia[f]["token"] += r.get("token") or 0
    sol = [r for r in righe if "sol" in (r.get("modello") or "")]
    return {
        "chiamate": len(righe),
        "token": sum(r.get("token") or 0 for r in righe),
        "chiamate_sol": len(sol),
        "token_sol": sum(r.get("token") or 0 for r in sol),
        "non_valide": sum(1 for r in righe if r.get("stato") != "ok" or not r.get("valida", True)),
        "per_famiglia": dict(per_famiglia),
    }


def aggiungi_costi(tr: dict, righe_nuove: list[dict]) -> None:
    """Somma al conto della tranche le righe di registro scritte dall'ultimo conteggio."""
    d = somma_righe(righe_nuove)
    for k in ("chiamate", "token", "chiamate_sol", "token_sol", "non_valide"):
        tr[k] += d[k]
    for f, v in d["per_famiglia"].items():
        t = tr["per_famiglia"].setdefault(f, {"chiamate": 0, "token": 0})
        t["chiamate"] += v["chiamate"]
        t["token"] += v["token"]


def token_del_run(righe: list[dict], avvio_t: float) -> int:
    """Token delle righe del registro scritte DOPO l'avvio del run."""
    return sum(r.get("token") or 0 for r in righe if (r.get("t") or 0) > avvio_t)


# ------------------------------------------------------------------------------------------- stime


def somma_per_famiglia(compiti: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"compiti": 0, "token": 0})
    for c in compiti:
        f = A.famiglia_modello(c["model"])
        out[f]["compiti"] += 1
        out[f]["token"] += RR.stima_token(c["prompt"], c["model"])
    return dict(out)


def medie_registro(righe: list[dict], livelli: str) -> dict:
    """Per ripara e verifica: chiamate per item e token per chiamata, misurati sul registro (Fase 1) del livello."""
    righe_l = [r for r in righe if A.livelli_riga(r) == livelli] or righe
    gids, per_fase = set(), defaultdict(list)
    for r in righe_l:
        gid, fase, _ = A.classifica_chiamata(r.get("id", ""))
        if fase == "triage" and gid:
            gids.add(gid)
        per_fase[fase].append(r.get("token") or 0)
    out = {}
    for fase in ("riscrittura", "verifica"):
        v = per_fase.get(fase)
        if gids and v:
            out[fase] = (len(v) / len(gids), sum(v) / len(v))
        else:
            out[fase] = RIPIEGO_REGISTRO[fase]
    return out


def stima_tranche(
    scelti: list[dict],
    livelli: str,
    medie: dict,
    chiave: dict[str, dict] | None = None,
    cache: RR.Cache | None = None,
) -> dict:
    """Stima per passo e per famiglia di modello dei compiti di una tranche.

    - ``triage``: ESATTA dai prompt (meno i compiti gia' in cache);
    - ``giudica``: i prompt veri SENZA la proposta, per tutti gli item tranne gli indici scartati dal codice (``d3``) ma
      con i controlli: e' un limite superiore sul numero di chiamate (il triage ne scarta altri) e un po' basso sui token;
    - ``ripara`` / ``verifica``: ESTRAPOLATE dal registro della Fase 1 (``medie``).
    """
    chiave = chiave or {}
    triage = RG.compiti_del_passo("triage", scelti, livelli)
    n_cache = 0
    if cache is not None:
        triage, dalla_cache = RR.risolvi_cache(triage, cache)
        n_cache = len(dalla_cache)
    giudizio = [
        RF.compito_giudice(it, None, None, None, **RG.kw_livelli(livelli))
        for it in scelti
        if not it.get("d3") or (chiave.get(it["gid"]) or {}).get("controllo")
    ]
    if cache is not None:
        giudizio, _ = RR.risolvi_cache(giudizio, cache)
    per_passo = {"triage": somma_per_famiglia(triage), "giudica": somma_per_famiglia(giudizio)}
    for passo, fase, tipo in (
        ("ripara", "riscrittura", "R1"),
        ("verifica", "verifica", "T1v"),
    ):
        per_item, token = medie[fase]
        n = round(per_item * len(scelti))
        modello, _ = R.modello_livello(livelli, tipo)
        per_passo[passo] = {
            A.famiglia_modello(modello): {"compiti": n, "token": int(n * token)} if n else {}
        }
        per_passo[passo] = {f: v for f, v in per_passo[passo].items() if v}
    return {"item": len(scelti), "in_cache": n_cache, "per_passo": per_passo}


def totali_stima(stima: dict, passi: tuple[str, ...] = PASSI) -> dict:
    """Compiti, token, Sol (chiamate e token) e per famiglia, sui soli ``passi``."""
    per_famiglia: dict[str, dict] = defaultdict(lambda: {"compiti": 0, "token": 0})
    for passo in passi:
        for f, v in stima["per_passo"].get(passo, {}).items():
            per_famiglia[f]["compiti"] += v["compiti"]
            per_famiglia[f]["token"] += v["token"]
    sol = per_famiglia.get("Sol", {"compiti": 0, "token": 0})
    return {
        "compiti": sum(v["compiti"] for v in per_famiglia.values()),
        "token": sum(v["token"] for v in per_famiglia.values()),
        "chiamate_sol": sol["compiti"],
        "token_sol": sol["token"],
        "per_famiglia": {k: dict(v) for k, v in sorted(per_famiglia.items())},
    }


def motivo_tetti(tot: dict, stima: dict, tetti: RR.Tetti) -> str | None:
    """Un tetto di ``budget.json`` gia' raggiunto o che la stima della tranche farebbe superare, o None."""
    for chiave, nome, previsti in (
        ("chiamate", "chiamate", stima["compiti"]),
        ("token", "token", stima["token"]),
        ("chiamate_sol", "chiamate Sol", stima["chiamate_sol"]),
    ):
        tetto = getattr(tetti, chiave)
        if tot[chiave] >= tetto:
            return f"tetto {nome} raggiunto ({tot[chiave]} >= {tetto})"
        if tot[chiave] + previsti > tetto:
            return (
                f"tetto {nome} (usati {tot[chiave]} + ~{previsti} stimati per la tranche > {tetto})"
            )
    return None


# ------------------------------------------------------------------------------------------- piano
class Contesto:
    """Tutto cio' che serve a decidere se una tranche puo' partire."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = OUT
        self.lavoro = OUT / "lavoro"
        self.livelli = a.livelli
        self.dim = a.tranche_dim
        self.items = RG.carica_items()
        self.chiave = json.loads((OUT / "chiave.json").read_text(encoding="utf-8"))
        budget = self.lavoro / "budget.json"
        self.tetti = RR.Tetti.da_file(budget) if budget.exists() else RG.TETTI_FASE1
        self.registro = RR.Registro(self.lavoro / "registro.jsonl")
        cache_p = self.lavoro / "cache.jsonl"
        self.cache = RR.Cache(cache_p) if cache_p.exists() else None
        self.medie = medie_registro(self.registro.righe(), self.livelli)
        self.n_tranche = n_tranche(len(self.items), self.dim)

    def stima(self, i: int) -> dict:
        return stima_tranche(
            item_della_tranche(self.items, i, self.dim),
            self.livelli,
            self.medie,
            self.chiave,
            self.cache,
        )


def motivo_prima_della_tranche(
    ctx: Contesto,
    i: int,
    passi_fatti: list[str],
    avvio_t: float,
    consumi_run: list[int],
    controlla_strata: bool = True,
) -> tuple[str | None, dict]:
    """Perche' NON si deve iniziare (o riprendere) la tranche ``i``; None = via libera. Ritorna anche la stima restante."""
    stima = ctx.stima(i)
    restante = totali_stima(stima, tuple(p for p in PASSI if p not in passi_fatti))
    registro = RR.Registro(ctx.lavoro / "registro.jsonl")
    # STOP, PAUSA.json, Strata, tetti strettamente superati: la guardia dei pezzi, senza compiti
    motivo = RR.motivo_stop(ctx.lavoro, ctx.tetti, registro, [], controlla_strata)
    if motivo:
        return motivo, restante
    motivo = motivo_tetti(registro.totali(), restante, ctx.tetti)
    if motivo:
        return motivo, restante
    max_token = ctx.a.max_token_run
    if max_token is not None:
        consumati = token_del_run(registro.righe(), avvio_t)
        previsione = int(statistics.mean(consumi_run)) if consumi_run else restante["token"]
        if consumati > max_token:
            return f"tetto token del run ({consumati} > {max_token})", restante
        if consumati + previsione > max_token:
            return (
                f"tetto token del run ({consumati} consumati + ~{previsione} previsti per la tranche "
                f"{i} > {max_token})",
                restante,
            )
    return None, restante


def piano_run(a: argparse.Namespace, controlla_strata: bool = True) -> int:
    """``run --dry-run``: stima per tranche e dove i tetti fermerebbero il run. Non scrive nulla."""
    ctx = Contesto(a)
    stato = leggi_stato()
    da, fino = intervallo(a, ctx.n_tranche)
    tot = ctx.registro.totali()
    print(
        f"PIANO (dry-run, nessun modello, nessuna scrittura): {len(ctx.items)} item in {ctx.n_tranche} tranche da "
        f"{ctx.dim}; livelli {ctx.livelli}; giudice su OGNI item (campione-puliti {a.campione_puliti})"
    )
    print(f"tetti di budget.json: {ctx.tetti}")
    print(
        f"registro condiviso: {tot['chiamate']} chiamate, {tot['token']} token, {tot['chiamate_sol']} Sol; "
        f"--max-token-run {a.max_token_run}; parallelismo {a.max_parallel} (giudice {a.max_parallel_sol}, prima "
        f"tranche del triage {min(RAMPA_PRIMA_TRANCHE, a.max_parallel)})"
    )
    print(
        "stime: triage esatto (prompt veri, meno la cache); giudica = limite superiore delle chiamate; "
        "ripara/verifica estrapolati dal registro"
    )
    cumulo = {"compiti": 0, "token": 0, "chiamate_sol": 0}
    per_famiglia: dict[str, dict] = defaultdict(lambda: {"compiti": 0, "token": 0})
    prima = {}
    stop_budget = stop_run = None
    for i in range(da, fino + 1):
        fatta = bool(stato and stato["tranche"].get(str(i), {}).get("stato") == STATO_COMPLETATA)
        st = ctx.stima(i)
        t = totali_stima(st)
        if not prima:
            prima = {"tranche": i, **t, "per_passo": st["per_passo"], "in_cache": st["in_cache"]}
        righe_f = " ".join(
            f"{f} {v['compiti']}/{v['token'] / 1e6:.2f}M" for f, v in t["per_famiglia"].items()
        )
        etichetta = "GIA' FATTA" if fatta else ""
        if not fatta:
            motivo = motivo_tetti(
                {
                    "chiamate": tot["chiamate"] + cumulo["compiti"],
                    "token": tot["token"] + cumulo["token"],
                    "chiamate_sol": tot["chiamate_sol"] + cumulo["chiamate_sol"],
                },
                t,
                ctx.tetti,
            )
            if motivo and stop_budget is None:
                stop_budget = (i, motivo)
            if (
                a.max_token_run is not None
                and stop_run is None
                and cumulo["token"] + t["token"] > a.max_token_run
            ):
                stop_run = (
                    i,
                    f"{cumulo['token']} + ~{t['token']} > {a.max_token_run}",
                )
            cumulo["compiti"] += t["compiti"]
            cumulo["token"] += t["token"]
            cumulo["chiamate_sol"] += t["chiamate_sol"]
            for f, v in t["per_famiglia"].items():
                per_famiglia[f]["compiti"] += v["compiti"]
                per_famiglia[f]["token"] += v["token"]
        print(
            f"  {nome_tranche(i)}: {st['item']:>3} item, {t['compiti']:>5} compiti ~{t['token'] / 1e6:.2f}M token "
            f"(Sol {t['chiamate_sol']}); {righe_f}; in cache {st['in_cache']} {etichetta}".rstrip()
        )
    print(
        f"TOTALE da fare: {cumulo['compiti']} compiti ~{cumulo['token'] / 1e6:.2f}M token, Sol "
        f"{cumulo['chiamate_sol']}; per modello: "
        + ", ".join(
            f"{f} {v['compiti']} compiti ~{v['token'] / 1e6:.2f}M"
            for f, v in sorted(per_famiglia.items())
        )
    )
    if prima:
        print(
            f"PRIMA TRANCHE ({nome_tranche(prima['tranche'])}): {prima['compiti']} compiti ~{prima['token'] / 1e6:.2f}M "
            f"token; per passo: "
            + "; ".join(
                f"{p} "
                + (
                    ", ".join(f"{f} {v['compiti']}/{v['token'] / 1e6:.2f}M" for f, v in d.items())
                    or "-"
                )
                for p, d in prima["per_passo"].items()
            )
        )
    for etichetta, stop in (("tetti di budget.json", stop_budget), ("--max-token-run", stop_run)):
        if stop:
            print(f"ARRESTO PREVISTO da {etichetta}: prima della tranche {stop[0]} ({stop[1]})")
    if not (stop_budget or stop_run):
        print("nessun tetto fermerebbe il run")
    if controlla_strata:
        try:
            RR.motivo_stop(ctx.lavoro, ctx.tetti, ctx.registro, [], True)
        except Exception as e:  # noqa: BLE001 - e' solo informativo
            print(f"guardia Strata non interrogabile: {e}")
    motivo_file = RR.motivo_stop(ctx.lavoro, ctx.tetti, ctx.registro, [], False)
    if motivo_file:
        print(f"ATTENZIONE adesso: {motivo_file}")
    return 0


# ------------------------------------------------------------------------------------------- esecuzione


class _Tee(io.TextIOBase):
    """Scrive su stdout e tiene una copia (per leggere il motivo di un arresto dall'uscita di un sottocomando)."""

    def __init__(self, dest):
        self.dest = dest
        self.buf = io.StringIO()

    def write(self, s):
        self.buf.write(s)
        return self.dest.write(s)

    def flush(self):
        self.dest.flush()


MOTIVO_RE = re.compile(r"^(STOP prima del pezzo.*|INTERRUTTORE.*)$", re.MULTILINE)


def chiama(eseguire: Callable[[list[str]], int], argv: list[str]) -> tuple[int, str, str | None]:
    """Esegue un sottocomando catturando tutto: ``(codice, uscita, errore)``. Un'eccezione o un ``SystemExit`` con un
    messaggio sono un errore (codice 1), mai un'eccezione verso il chiamante."""
    tee = _Tee(sys.stdout)
    errore = None
    try:
        with contextlib.redirect_stdout(tee):
            codice = eseguire(argv)
        codice = 0 if codice is None else int(codice)
    except SystemExit as e:
        codice = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int | type(None)):
            errore = str(e.code)
        if e.code is None:
            codice = 0
    except Exception as e:  # noqa: BLE001
        codice, errore = 1, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"
    return codice, tee.buf.getvalue(), errore


def argv_passo(passo: str, i: int, a: argparse.Namespace, prima_tranche: bool) -> list[str]:
    base = [
        "--insieme",
        "tutti",
        "--tranche",
        f"{i}:{a.tranche_dim}",
        "--cartella",
        nome_tranche(i),
        "--livelli",
        a.livelli,
    ]
    if passo == "triage":
        par = min(RAMPA_PRIMA_TRANCHE, a.max_parallel) if prima_tranche else a.max_parallel
        return ["esegui", "triage", *base, "--max-parallel", str(par)]
    if passo == "decidi":
        return ["decidi", *base, "--campione-puliti", str(a.campione_puliti)]
    if passo in ("ripara", "verifica"):
        return [passo, *base, "--max-parallel", str(a.max_parallel)]
    if passo == "giudica":
        return [
            "giudica",
            *base,
            "--campione-puliti",
            str(a.campione_puliti),
            "--max-parallel",
            str(a.max_parallel_sol),
        ]
    raise ValueError(f"passo sconosciuto: {passo}")


def controlla_giudice_vede_tutti(
    i: int, a: argparse.Namespace, items: dict[str, dict]
) -> str | None:
    """Dopo ``decidi``: con ``--campione-puliti 1.0`` al giudice devono andare TUTTI gli item non scartati dal codice
    (e i controlli). Ritorna un messaggio d'errore o None."""
    if a.campione_puliti < 1.0:
        return None
    cart = nome_tranche(i)
    azioni = RG.carica_azioni(RG.percorso("azioni", a.livelli, cart))
    chiave = json.loads((OUT / "chiave.json").read_text(encoding="utf-8"))
    gids = {it["gid"] for it in item_della_tranche(items, i, a.tranche_dim)}
    controlli = {g for g in gids if chiave.get(g, {}).get("controllo")}
    perche = RF.scegli_per_giudice(azioni, controlli, a.campione_puliti)
    attesi = {g for g, az in azioni.items() if az.get("scarta") is None} | controlli
    if set(perche) != attesi:
        mancanti = sorted(attesi - set(perche))[:5]
        return f"il giudice non vede tutti gli item della tranche {i}: mancano {mancanti} ({len(perche)}/{len(attesi)})"
    return None


def esiti_tranche(i: int, a: argparse.Namespace, items: dict[str, dict], chiave: dict) -> dict:
    """Esiti finali per stato (item reali) e dei controlli, dai file della tranche."""
    cart = RG.percorso("azioni", a.livelli, nome_tranche(i)).parent
    az, ri, ve, gi = (
        A.ultima_per_gid(RG.leggi_se_esiste(cart / f)) if (cart / f).exists() else {}
        for f in (
            RG.FILE_RISULTATI["azioni"],
            RG.FILE_RISULTATI["riscritture"],
            RG.FILE_RISULTATI["verifica"],
            RG.FILE_RISULTATI["giudice"],
        )
    )
    gids = [it["gid"] for it in item_della_tranche(items, i, a.tranche_dim)]
    stati = A.stati_per_gid(gids, az, ri, ve, gi)
    reali = [g for g in gids if not A.e_controllo(chiave, g)]
    controlli = [g for g in gids if A.e_controllo(chiave, g)]
    conta = Counter(stati[g]["stato"] for g in reali)
    modificate = [g for g in reali if stati[g]["stato"] == "modificata"]
    riserva = [g for g in modificate if con_riserva(gi.get(g))]
    return {
        "invariata": conta["invariata"],
        "modificata": conta["modificata"],
        "scartata": conta["scartata"],
        "in_attesa": conta["in_attesa"],
        "tipi_modifica": dict(Counter("+".join(stati[g]["tipi"]) for g in modificate)),
        "con_riserva": len(riserva),
        "al_giudice": len(gi),
        "giudizi_non_validi": sum(1 for g in gi.values() if g.get("errore")),
        "controlli": {
            "n": len(controlli),
            "scartati": sum(1 for g in controlli if stati[g]["stato"] == "scartata"),
            "modificati": sum(1 for g in controlli if stati[g]["stato"] == "modificata"),
            "in_attesa": sum(1 for g in controlli if stati[g]["stato"] == "in_attesa"),
        },
    }


def con_riserva(giudice: dict | None) -> bool:
    """Una modifica accettata con giudizio ``autonoma=no`` o ``corretta`` diverso da ``si``."""
    g = giudice or {}
    return g.get("autonoma") == "no" or g.get("corretta") != "si"


def intervallo(a: argparse.Namespace, n: int) -> tuple[int, int]:
    da = a.da or 0
    fino = n - 1 if a.fino_a is None else min(a.fino_a, n - 1)
    return da, fino


def registra_arresto(stato: dict, i: int | None, motivo: str, codice: int) -> None:
    stato["ultimo_arresto"] = {"ts": _ora(), "tranche": i, "codice": codice, "motivo": motivo}


def run(
    a: argparse.Namespace,
    eseguire: Callable[[list[str]], int] | None = None,
    controlla_strata: bool = True,
) -> int:
    """Ciclo delle tranche. ``eseguire(argv)`` chiama un sottocomando di ``revisione_gpt`` (di default ``RG.main``)."""
    eseguire = eseguire or RG.main
    if a.dry_run:
        return piano_run(a, controlla_strata)
    ctx = Contesto(a)
    da, fino = intervallo(a, ctx.n_tranche)
    if da > fino or da < 0:
        print(
            f"intervallo di tranche vuoto: da {da} a {fino} (tranche 0-{ctx.n_tranche - 1})",
            file=sys.stderr,
        )
        return 2
    stato = leggi_stato() or nuovo_stato(a.livelli, a.tranche_dim, len(ctx.items))
    problema = controlla_compatibilita(stato, a.livelli, a.tranche_dim, len(ctx.items))
    if problema:
        print(f"ERRORE: {problema}", file=sys.stderr)
        return 2
    avvio_t = time.time()
    if stato["primo_avvio_t"] is None:
        stato["primo_avvio_t"], stato["primo_avvio"] = avvio_t, _ora()
    stato["avvii"].append(
        {
            "t": avvio_t,
            "ts": _ora(),
            "da": da,
            "fino_a": fino,
            "max_token_run": a.max_token_run,
            "max_parallel": a.max_parallel,
            "max_parallel_sol": a.max_parallel_sol,
            "campione_puliti": a.campione_puliti,
        }
    )
    stato["ultimo_arresto"] = None
    percorso = percorso_stato()
    scrivi_json_atomico(percorso, stato)
    consumi_run: list[int] = []  # token consumati da ogni tranche chiusa in QUESTO run
    for i in range(da, fino + 1):
        tr = stato["tranche"].get(str(i))
        if tr and tr["stato"] == STATO_COMPLETATA:
            print(f"tranche {i}: gia' completata, salto")
            continue
        passi_fatti = tr["passi_fatti"] if tr else []
        motivo, restante = motivo_prima_della_tranche(
            ctx, i, passi_fatti, avvio_t, consumi_run, controlla_strata
        )
        if motivo:
            registra_arresto(stato, i, motivo, 3)
            scrivi_json_atomico(percorso, stato)
            print(
                f"ARRESTO prima della tranche {i}: {motivo} (stima restante: {restante['compiti']} compiti, "
                f"~{restante['token']} token)"
            )
            return 3
        n_item = len(item_della_tranche(ctx.items, i, a.tranche_dim))
        if tr is None:
            tr = stato["tranche"][str(i)] = tranche_vuota(i, n_item)
        tr["stato"] = "in_corso"
        tr["motivo_arresto"] = None
        prima_tranche = not any(t["stato"] == STATO_COMPLETATA for t in stato["tranche"].values())
        rc = esegui_tranche(i, tr, stato, a, ctx, eseguire, prima_tranche)
        scrivi_json_atomico(percorso, stato)
        if rc != 0:
            return rc
        consumi_run.append(tr["token"])
        print(
            f"tranche {i} completata: {tr['esiti']['invariata']} invariate, {tr['esiti']['modificata']} modificate, "
            f"{tr['esiti']['scartata']} scartate, {tr['esiti']['in_attesa']} in attesa; {tr['chiamate']} chiamate, "
            f"{tr['token']} token, {tr['chiamate_sol']} Sol, {tr['durata_s']:.0f} s"
        )
    print("run finito: tutte le tranche richieste sono completate")
    return 0


def esegui_tranche(
    i: int,
    tr: dict,
    stato: dict,
    a: argparse.Namespace,
    ctx: Contesto,
    eseguire: Callable[[list[str]], int],
    prima_tranche: bool,
) -> int:
    """Esegue i passi non fatti della tranche, uno dopo l'altro; al primo che non finisce a 0 si ferma (mai un nuovo
    tentativo). Aggiorna ``tr`` e lo salva in ``stato.json`` dopo ogni passo."""
    percorso = percorso_stato()
    for passo in PASSI:
        if passo in tr["passi_fatti"]:
            continue
        n_prima = len(righe_registro(ctx.lavoro))
        t0 = time.time()
        print(f"--- tranche {i}, passo {passo}")
        codice, uscita, errore = chiama(eseguire, argv_passo(passo, i, a, prima_tranche))
        tr["durata_s"] = round(tr["durata_s"] + time.time() - t0, 2)
        aggiungi_costi(tr, righe_registro(ctx.lavoro)[n_prima:])
        if codice == 0 and passo == "decidi":
            errore = controlla_giudice_vede_tutti(i, a, ctx.items)
            codice = 1 if errore else 0
        if codice != 0:
            m = MOTIVO_RE.search(uscita)
            motivo = m.group(1) if m else (errore or f"codice di uscita {codice}")
            tr["stato"] = "fermata" if codice == 3 else "fallita"
            tr["motivo_arresto"] = f"{passo}: {motivo}"
            registra_arresto(stato, i, tr["motivo_arresto"], 3 if codice == 3 else 1)
            scrivi_json_atomico(percorso, stato)
            print(f"ARRESTO nella tranche {i}, passo {passo}: {motivo}", file=sys.stderr)
            return 3 if codice == 3 else 1
        tr["passi_fatti"].append(passo)
        scrivi_json_atomico(percorso, stato)
    tr["esiti"] = esiti_tranche(i, a, ctx.items, ctx.chiave)
    tr["stato"] = STATO_COMPLETATA
    tr["fine"] = _ora()
    return 0


# ------------------------------------------------------------------------------------------- stato


def riepilogo_stato(stato: dict | None, registro: list[dict] | None = None) -> dict:
    """Numeri dell'avanzamento e stime del residuo, estrapolando le tranche fatte (pesate sugli item)."""
    if not stato:
        return {"avviato": False}
    fatte = {k: t for k, t in stato["tranche"].items() if t["stato"] == STATO_COMPLETATA}
    item_fatti = sum(t["item"] for t in fatte.values())
    n_tot = stato["n_tranche"]
    item_residui = stato["n_item"] - item_fatti
    somma = {
        k: sum(t[k] for t in fatte.values())
        for k in ("chiamate", "token", "chiamate_sol", "token_sol", "non_valide")
    }
    durate = [t["durata_s"] for t in fatte.values()]
    out = {
        "avviato": True,
        "livelli": stato["livelli"],
        "tranche_totali": n_tot,
        "tranche_fatte": len(fatte),
        "tranche_in_corso": sorted(
            int(k) for k, t in stato["tranche"].items() if t["stato"] != STATO_COMPLETATA
        ),
        "item_fatti": item_fatti,
        "item_totali": stato["n_item"],
        **somma,
        "tempo_medio_tranche_s": round(statistics.mean(durate), 1) if durate else None,
        "ultimo_arresto": stato.get("ultimo_arresto"),
    }
    if item_fatti:
        k = item_residui / item_fatti
        out["stima_residua"] = {
            "item": item_residui,
            "chiamate": int(somma["chiamate"] * k),
            "token": int(somma["token"] * k),
            "chiamate_sol": int(somma["chiamate_sol"] * k),
            "token_sol": int(somma["token_sol"] * k),
            "tempo_s": int(sum(durate) * k),
        }
    else:
        out["stima_residua"] = None
    esiti = Counter()
    for t in fatte.values():
        for k2 in ("invariata", "modificata", "scartata", "in_attesa"):
            esiti[k2] += (t.get("esiti") or {}).get(k2, 0)
    out["esiti"] = dict(esiti)
    if registro is not None and stato.get("primo_avvio_t"):
        out["registro_dal_primo_avvio"] = somma_righe(
            [r for r in registro if (r.get("t") or 0) >= stato["primo_avvio_t"]]
        )
    return out


def cmd_stato(a: argparse.Namespace) -> int:
    stato = leggi_stato()
    lavoro = OUT / "lavoro"
    r = riepilogo_stato(stato, righe_registro(lavoro))
    if not r["avviato"]:
        print(f"Fase 2 non avviata (manca {percorso_stato()})")
        return 0
    print(
        f"Fase 2 (livelli {r['livelli']}): tranche fatte {r['tranche_fatte']}/{r['tranche_totali']}, item "
        f"{r['item_fatti']}/{r['item_totali']}"
    )
    if r["tranche_in_corso"]:
        for k in r["tranche_in_corso"]:
            t = stato["tranche"][str(k)]
            print(
                f"  tranche {k}: {t['stato']}, passi fatti {t['passi_fatti']}, motivo: {t['motivo_arresto']}"
            )
    print(
        f"consumo delle tranche fatte: {r['chiamate']} chiamate, {r['token']} token, {r['chiamate_sol']} Sol "
        f"({r['token_sol']} token Sol), uscite non valide {r['non_valide']}; esiti {r['esiti']}"
    )
    print(f"tempo medio per tranche: {r['tempo_medio_tranche_s']} s")
    s = r["stima_residua"]
    if s:
        print(
            f"stima del residuo ({s['item']} item): ~{s['token']} token, ~{s['chiamate']} chiamate, ~{s['chiamate_sol']} "
            f"Sol, ~{s['tempo_s'] / 3600:.1f} h (estrapolazione dalle tranche fatte)"
        )
    else:
        print("stima del residuo: nessuna tranche completata da cui estrapolare")
    reg = r.get("registro_dal_primo_avvio")
    if reg:
        print(
            f"registro dal primo avvio: {reg['chiamate']} chiamate, {reg['token']} token, {reg['chiamate_sol']} Sol"
        )
    for nome in ("STOP", "PAUSA.json"):
        if (lavoro / nome).exists():
            print(f"ATTENZIONE: {lavoro / nome} presente")
    if r["ultimo_arresto"]:
        print(f"ultimo arresto: {r['ultimo_arresto']}")
    return 0


# ------------------------------------------------------------------------------------------- unisci

LIMITI_FASE2 = (
    "Giudizi, triage e riscritture sono della stessa famiglia (Luna/Terra/Sol): gli errori sono correlati; la verifica "
    "indipendente e' l'audit cieco (`campione`).",
    "Gli item 'con riserva' sono modifiche accettate dal codice ma con giudizio Sol `autonoma=no` o `corretta` diversa da `si`.",
    "I 10 controlli negativi sono la taratura del pipeline intero: attesi >= 9/10 scartati e 0 modificati.",
    "Le tranche non completate (o gli item `in_attesa`) NON sono nei file finali: il set e' parziale finche' `mancanti` non e' vuoto.",
)


def carica_tranche(i: int, a: argparse.Namespace) -> dict:
    cart = RG.percorso("azioni", a.livelli, nome_tranche(i)).parent

    def per_gid(nome: str) -> dict[str, dict]:
        p = cart / RG.FILE_RISULTATI[nome]
        return A.ultima_per_gid(A.leggi_jsonl(p)) if p.exists() else {}

    return {
        "azioni": per_gid("azioni"),
        "riscritture": per_gid("riscritture"),
        "verifiche": per_gid("verifica"),
        "giudizi": per_gid("giudice"),
    }


def assembla_tutto(
    a: argparse.Namespace, stato: dict, items, chiave, originali, estratti: Path
) -> dict:
    """Assembla le tranche completate: finali, scartate, modifiche, in attesa e stato per gid (anche i controlli)."""
    testo_di = A.testo_documento(estratti)
    posizione = {q: n for n, q in enumerate(originali)}
    fin, scart, modif, attesa, stati_gid, giudizi = [], [], [], {}, {}, {}
    completate = sorted(
        int(k) for k, t in stato["tranche"].items() if t["stato"] == STATO_COMPLETATA
    )
    for i in completate:
        d = carica_tranche(i, a)
        gids = sorted(
            (it["gid"] for it in item_della_tranche(items, i, a.tranche_dim)),
            key=lambda g: (posizione.get(chiave[g]["qid"], len(posizione)), g),
        )
        f, s, m, att = A.assembla(
            gids,
            originali,
            items,
            chiave,
            d["azioni"],
            d["riscritture"],
            d["verifiche"],
            d["giudizi"],
            testo_di,
        )
        fin += f
        scart += s
        modif += m
        if att:
            attesa[i] = att
        stati_gid.update(
            A.stati_per_gid(gids, d["azioni"], d["riscritture"], d["verifiche"], d["giudizi"])
        )
        giudizi.update(d["giudizi"])
    chiave_pos = lambda r: posizione.get(r["qid"], len(posizione))  # noqa: E731
    return {
        "completate": completate,
        "finali": sorted(fin, key=chiave_pos),
        "scartate": sorted(scart, key=chiave_pos),
        "modifiche": sorted(modif, key=chiave_pos),
        "in_attesa": attesa,
        "stati": stati_gid,
        "giudizi": giudizi,
    }


def costi_fase2(stato: dict, righe: list[dict]) -> dict | None:
    """Costi dalle righe del registro scritte dal primo avvio della Fase 2 (non per gid: i gid della Fase 1 ricompaiono)."""
    t0 = stato.get("primo_avvio_t")
    if t0 is None:
        return None
    dopo = [r for r in righe if (r.get("t") or 0) >= t0]
    c = A.costi_da_registro(dopo, livelli=stato["livelli"])
    return {
        "totale": c["totale"],
        "per_famiglia": c["per_famiglia"],
        "per_modello": c["per_modello"],
        "per_fase": c["per_fase"],
    }


def report_fase2(
    a: argparse.Namespace, stato: dict, ris: dict, items, chiave, originali, righe: list[dict]
) -> dict:
    gids_reali = [g for g in sorted(items) if not A.e_controllo(chiave, g)]
    gid_tranche = {}
    for k in ris["completate"]:
        for it in item_della_tranche(items, k, a.tranche_dim):
            gid_tranche[it["gid"]] = k
    decisi_reali = [g for g in gids_reali if g in gid_tranche]
    stati = {g: ris["stati"][g] for g in decisi_reali}
    conta = Counter(s["stato"] for s in stati.values())
    modificate = [g for g in decisi_reali if stati[g]["stato"] == "modificata"]
    riserva = [g for g in modificate if con_riserva(ris["giudizi"].get(g))]
    tipo = {g: items[g]["tipo"] for g in decisi_reali}
    resa = lambda gs: (  # noqa: E731
        round(sum(1 for g in gs if stati[g]["stato"] in ("invariata", "modificata")) / len(gs), 4)
        if gs
        else None
    )
    per_doc: dict[str, list[str]] = defaultdict(list)
    for g in decisi_reali:
        per_doc[items[g]["doc_id"]].append(g)
    sotto50 = sorted(
        (
            {"doc_id": d, "n": len(gs), "resa": resa(gs)}
            for d, gs in per_doc.items()
            if gs and resa(gs) < 0.5
        ),
        key=lambda x: x["resa"],
    )
    controlli = [g for g in ris["stati"] if A.e_controllo(chiave, g)]
    c_stato = Counter(ris["stati"][g]["stato"] for g in controlli)
    mancanti = [i for i in range(stato["n_tranche"]) if i not in ris["completate"]]
    return {
        "quando": _ora(),
        "livelli": stato["livelli"],
        "tranche": {
            "totali": stato["n_tranche"],
            "completate": ris["completate"],
            "mancanti": mancanti,
            "item_in_attesa": {str(k): v for k, v in ris["in_attesa"].items()},
        },
        "item": {"reali_totali": len(gids_reali), "decisi": len(decisi_reali)},
        "conteggi": {
            "invariate": conta["invariata"],
            "modificate": conta["modificata"],
            "scartate": conta["scartata"],
            "in_attesa": conta["in_attesa"],
        },
        "resa": resa(decisi_reali),
        "resa_per_tipo": {
            t: resa([g for g in decisi_reali if tipo[g] == t]) for t in sorted(set(tipo.values()))
        },
        "documenti_sotto_50": sotto50,
        "tipi_modifica": dict(Counter("+".join(stati[g]["tipi"]) for g in modificate)),
        "motivi_scarto": dict(
            Counter(stati[g]["motivo"] for g in decisi_reali if stati[g]["stato"] == "scartata")
        ),
        "con_riserva": {
            "n": len(riserva),
            "quota_delle_modificate": round(len(riserva) / len(modificate), 4)
            if modificate
            else None,
            "item": [
                {
                    "gid": g,
                    "qid": chiave[g]["qid"],
                    "tipi": stati[g]["tipi"],
                    "giudice": A.giudice_pulito(ris["giudizi"].get(g)),
                }
                for g in riserva
            ],
        },
        "controlli_negativi": {
            "n": len(controlli),
            "respinti": c_stato["scartata"],
            "modificati": c_stato["modificata"],
            "tenuti_invariati": c_stato["invariata"],
            "in_attesa": c_stato["in_attesa"],
            "scritta": f"{c_stato['scartata']}/{len(controlli)}",
        },
        "costi": costi_fase2(stato, righe),
        "limiti": list(LIMITI_FASE2),
    }


def report_md_fase2(rep: dict) -> str:
    c, t, cn = rep["conteggi"], rep["tranche"], rep["controlli_negativi"]
    righe = [
        f"# Fase 2: riparazione delle domande dev ({rep['quando']})",
        "",
        f"Livelli: `{rep['livelli']}`. Tranche completate {len(t['completate'])}/{t['totali']}; mancanti: "
        f"{t['mancanti'] or 'nessuna'}.",
        "",
        "## Conteggi",
        "",
        "| esito | item |",
        "|---|---|",
        f"| invariate | {c['invariate']} |",
        f"| modificate | {c['modificate']} |",
        f"| scartate | {c['scartate']} |",
        f"| in attesa | {c['in_attesa']} |",
        "",
        f"Resa (invariate + modificate su decisi): {rep['resa']}; per tipo: {rep['resa_per_tipo']}.",
        f"Tipi di modifica: {rep['tipi_modifica']}.",
        f"Motivi di scarto: {rep['motivi_scarto']}.",
        "",
        "## Con riserva",
        "",
        f"{rep['con_riserva']['n']} modifiche accettate con giudizio `autonoma=no` o `corretta` diversa da `si` "
        f"(quota delle modificate: {rep['con_riserva']['quota_delle_modificate']}).",
        "",
    ]
    for v in rep["con_riserva"]["item"]:
        righe.append(f"- {v['gid']} ({v['qid']}), tipi {v['tipi']}: giudice {v['giudice']}")
    righe += [
        "",
        "## Controlli negativi",
        "",
        f"Respinti {cn['scritta']} (attesi >= 9/10); modificati {cn['modificati']} (atteso 0); tenuti {cn['tenuti_invariati']}; "
        f"in attesa {cn['in_attesa']}.",
        "",
        "## Documenti sotto il 50% di resa",
        "",
    ]
    righe += [f"- {d['doc_id']}: {d['resa']} su {d['n']}" for d in rep["documenti_sotto_50"]] or [
        "nessuno"
    ]
    righe += ["", "## Costi per modello (dal registro, dal primo avvio)", ""]
    costi = rep["costi"]
    if costi:
        righe += ["| famiglia | chiamate | non valide | token |", "|---|---|---|---|"]
        for f, v in costi["per_famiglia"].items():
            righe.append(f"| {f} | {v['chiamate']} | {v['non_valide']} | {v['token']} |")
        righe.append(
            f"| totale | {costi['totale']['chiamate']} | {costi['totale']['non_valide']} | {costi['totale']['token']} |"
        )
    else:
        righe.append("nessun costo registrato")
    righe += ["", "## Limiti", ""] + [f"- {x}" for x in rep["limiti"]]
    return "\n".join(righe) + "\n"


def cmd_unisci(a: argparse.Namespace) -> int:
    stato = leggi_stato()
    if not stato:
        print(f"ERRORE: manca {percorso_stato()}: esegui prima `run`", file=sys.stderr)
        return 2
    if not DEV.exists():
        print(f"ERRORE: file di dev non trovato: {DEV}", file=sys.stderr)
        return 2
    items = RG.carica_items()
    chiave = json.loads((OUT / "chiave.json").read_text(encoding="utf-8"))
    originali = {r["qid"]: r for r in A.leggi_jsonl(DEV)}
    a.livelli, a.tranche_dim = stato["livelli"], stato["tranche_dim"]
    ris = assembla_tutto(a, stato, items, chiave, originali, ESTRATTI)
    cart = cartella_fase2()
    cart.mkdir(parents=True, exist_ok=True)
    A.scrivi_jsonl(cart / f"{PREFISSO}.jsonl", ris["finali"])
    A.scrivi_jsonl(cart / f"{PREFISSO}.scartate.jsonl", ris["scartate"])
    A.scrivi_jsonl(cart / f"{PREFISSO}.modifiche.jsonl", ris["modifiche"])
    rep = report_fase2(a, stato, ris, items, chiave, originali, righe_registro(OUT / "lavoro"))
    scrivi_json_atomico(cart / "report.json", rep)
    (cart / "report.md").write_text(report_md_fase2(rep), encoding="utf-8", newline="\n")
    c = rep["conteggi"]
    print(
        f"unite {len(ris['completate'])}/{stato['n_tranche']} tranche -> {cart / PREFISSO}.*: invariate "
        f"{c['invariate']}, modificate {c['modificate']}, scartate {c['scartate']}, in attesa {c['in_attesa']}; "
        f"con riserva {rep['con_riserva']['n']}; controlli respinti {rep['controlli_negativi']['scritta']}; "
        f"tranche mancanti {rep['tranche']['mancanti']}"
    )
    return 0


# ------------------------------------------------------------------------------------------ campione


def cmd_campione(a: argparse.Namespace) -> int:
    """Campione riproducibile per l'audit cieco: item finali tenuti + scartati, stratificato per tipo, senza stato."""
    cart = cartella_fase2()
    fin_p, scart_p = cart / f"{PREFISSO}.jsonl", cart / f"{PREFISSO}.scartate.jsonl"
    if not fin_p.exists() or not scart_p.exists():
        print(
            f"ERRORE: mancano {fin_p.name} / {scart_p.name}: esegui prima `unisci`", file=sys.stderr
        )
        return 2
    chiave = json.loads((OUT / "chiave.json").read_text(encoding="utf-8"))
    items = RG.carica_items()
    gid_per_qid = {c["qid"]: g for g, c in chiave.items() if not c["controllo"]}
    fase1 = json.loads((OUT / "fase1.json").read_text(encoding="utf-8"))
    escluse = set()
    if not a.includi_fase1:
        escluse = {chiave[g]["qid"] for g in fase1.get("etichettati", [])}
    popolazione = []
    for r in A.leggi_jsonl(fin_p):
        popolazione.append((r, "tenuta"))
    for r in A.leggi_jsonl(scart_p):
        popolazione.append((r, "scartata"))
    popolazione = sorted(
        (x for x in popolazione if x[0]["qid"] not in escluse), key=lambda x: x[0]["qid"]
    )
    per_tipo: dict[str, list] = defaultdict(list)
    for r, esito in popolazione:
        per_tipo[r["type"]].append((r, esito))
    rng = random.Random(a.seme)
    n_tab = round(a.n * a.quota_tabella)
    voluti = {"tabella": n_tab, "puntuale": a.n - n_tab}
    scelti = []
    for t in sorted(per_tipo):
        k = min(voluti.get(t, 0), len(per_tipo[t]))
        scelti += rng.sample(per_tipo[t], k)
    rng.shuffle(scelti)
    audit, chiave_audit = [], {}
    for n, (r, esito) in enumerate(scelti, 1):
        g = gid_per_qid[r["qid"]]
        it = items[g]
        aid = f"a{n:03d}"
        audit.append(
            {
                "id": aid,
                "tipo": it["tipo"],
                "lingua": it["lingua"],
                "meta": it["meta"],
                "domanda": r["question"],
                "intestazione": r.get("header_text"),
                "risposta": r["answer_text"],
                "contesto": it["ctx_marcato"],
            }
        )
        chiave_audit[aid] = {
            "gid": g,
            "qid": r["qid"],
            "esito": esito,
            "motivo_scarto": r.get("scarto"),
            "riparazione": (r.get("riparazione") or {}).get("tipi"),
        }
    scrivi_json_atomico(
        cart / "audit_in.json",
        {"seme": a.seme, "n": len(audit), "istruzioni": "valuta ogni item in cieco", "item": audit},
    )
    scrivi_json_atomico(cart / "audit_chiave.json", {"seme": a.seme, "chiave": chiave_audit})
    print(
        f"campione di {len(audit)} item (seme {a.seme}, fase 1 {'inclusa' if a.includi_fase1 else 'esclusa'}): "
        f"{Counter(x['tipo'] for x in audit)}; tenuti {sum(1 for v in chiave_audit.values() if v['esito'] == 'tenuta')}, "
        f"scartati {sum(1 for v in chiave_audit.values() if v['esito'] == 'scartata')} -> {cart / 'audit_in.json'} "
        f"(chiave a parte: audit_chiave.json, NON darla al revisore)"
    )
    return 0


# ----------------------------------------------------------------------------------------------- main


def _comuni(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--out", type=Path, default=None, help="cartella OUT (default: quella di revisione_gpt)"
    )
    sp.add_argument("--dev", type=Path, default=None, help="jsonl dei record originali di dev")
    sp.add_argument("--estratti", type=Path, default=None, help="cartella con <doc_id>/text.txt")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sr = sub.add_parser("run", help="esegue le tranche (o il piano con --dry-run)")
    _comuni(sr)
    sr.add_argument("--livelli", choices=list(R.LIVELLI), default="r1")
    sr.add_argument("--tranche-dim", type=int, default=150)
    sr.add_argument("--max-parallel", type=int, default=50)
    sr.add_argument("--max-parallel-sol", type=int, default=24)
    sr.add_argument(
        "--max-token-run", type=int, required=True, help="tetto dei token consumati da questo run"
    )
    sr.add_argument("--campione-puliti", type=float, default=CAMPIONE_PULITI)
    sr.add_argument("--da", type=int, default=None, help="prima tranche (indice da 0)")
    sr.add_argument("--fino-a", type=int, default=None, help="ultima tranche (inclusa)")
    sr.add_argument("--dry-run", action="store_true")
    sr.set_defaults(f=run)
    ss = sub.add_parser("stato", help="avanzamento e stima del residuo")
    _comuni(ss)
    ss.set_defaults(f=cmd_stato)
    su = sub.add_parser("unisci", help="concatena le tranche completate e scrive il report")
    _comuni(su)
    su.set_defaults(f=cmd_unisci)
    sc = sub.add_parser("campione", help="campione riproducibile per l'audit cieco")
    _comuni(sc)
    sc.add_argument("--n", type=int, default=100)
    sc.add_argument("--seme", type=int, default=RG.SEME)
    sc.add_argument(
        "--quota-tabella", type=float, default=0.6, help="quota di item di tabella (piano: 60/40)"
    )
    sc.add_argument(
        "--includi-fase1", action="store_true", help="include i 50 item etichettati della Fase 1"
    )
    sc.set_defaults(f=cmd_campione)
    a = p.parse_args(argv)
    if a.out is not None or a.dev is not None or a.estratti is not None:
        imposta_out(a.out or OUT, a.dev, a.estratti)
    if a.cmd == "run" and (a.tranche_dim < 1 or a.max_parallel < 1 or a.max_parallel_sol < 1):
        print(
            "--tranche-dim, --max-parallel e --max-parallel-sol devono essere >= 1", file=sys.stderr
        )
        return 2
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
