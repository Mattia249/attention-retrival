"""Esecuzione dei compiti ``agentflow`` con tetti di quota, interruttore sugli errori e cache dei risultati.

La quota del backend openai-codex NON e' osservabile (``pi`` non legge intestazioni di limite): si vede solo a
esaurimento avvenuto, con un 429 e il messaggio ``You have hit your ChatGPT usage limit (<piano> plan). Try again in ~N
min.`` Quindi la guardia primaria sono i **tetti per finestra** applicati qui, prima di ogni pezzo; l'interruttore e'
l'ultima linea. Piano: ``data/jobs/piano-workflow-gpt.md`` §5.

Regole: niente ripresa automatica dopo una pausa; mai ripetere un'uscita che somiglia a un messaggio di quota; una
chiamata identica (stesso modello, thinking e prompt risolto) non si paga due volte.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

AGENTFLOW = Path.home() / ".claude" / "tools" / "agentflow" / "agentflow.py"

QUOTA_RE = re.compile(
    r"usage.?limit|usage_limit_reached|usage_not_included|rate_limit_exceeded|insufficient_quota|"
    r"quota exceeded|hit your chatgpt|try again in ~?\d+ ?min|too many requests|\b429\b",
    re.IGNORECASE,
)
RESET_RE = re.compile(r"try again in ~?(\d+) ?min", re.IGNORECASE)
SEGNAPOSTO = re.compile(r"\{\{([A-Za-z0-9_-]+)\.output\}\}")
FINESTRA_TASSO = 50  # ultimi compiti considerati dall'interruttore sul tasso
SOGLIA_TASSO = 0.20


def e_quota(testo: str | None) -> bool:
    return bool(testo and QUOTA_RE.search(testo))


def minuti_al_reset(testo: str | None) -> int | None:
    m = RESET_RE.search(testo or "")
    return int(m.group(1)) if m else None


def stima_token(prompt: str, modello: str = "") -> int:
    """~3,5 caratteri per token in ingresso + una stima prudente dell'uscita (il ragionamento di Sol pesa di piu')."""
    return int(len(prompt) / 3.5) + (1500 if "sol" in modello else 150)


def _ora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Tetti:
    """Tetti rigidi di una finestra di utilizzo (``budget.json``)."""

    chiamate: int = 600
    token: int = 1_500_000
    chiamate_sol: int = 100
    chiamate_ora: int = 1500

    @classmethod
    def da_file(cls, path: Path) -> Tetti:
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def salva(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def chiave_cache(modello: str, thinking: str, prompt: str) -> str:
    return hashlib.sha256(
        json.dumps([modello, thinking, prompt], ensure_ascii=False).encode()
    ).hexdigest()


class Cache:
    """Risultati gia' pagati: ``cache.jsonl`` (una riga per chiamata riuscita)."""

    def __init__(self, path: Path):
        self.path = path
        self._d: dict[str, str] = {}
        if path.exists():
            for riga in path.read_text(encoding="utf-8").splitlines():
                if riga.strip():
                    r = json.loads(riga)
                    self._d[r["k"]] = r["o"]

    def get(self, k: str) -> str | None:
        return self._d.get(k)

    def put(self, k: str, output: str, modello: str, usage: dict | None) -> None:
        if k in self._d:
            return
        self._d[k] = output
        with self.path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"k": k, "o": output, "m": modello, "u": usage}, ensure_ascii=False)
                + "\n"
            )

    def __len__(self) -> int:
        return len(self._d)


class Registro:
    """``registro.jsonl``: una riga per compito eseguito (mai l'output: sta nella cache)."""

    def __init__(self, path: Path):
        self.path = path

    def righe(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [
            json.loads(r) for r in self.path.read_text(encoding="utf-8").splitlines() if r.strip()
        ]

    def aggiungi(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def totali(self, ultima_ora: bool = False, livelli: str | None = None) -> dict:
        """Totali del registro. Senza ``livelli`` sono TUTTI (i tetti di quota sono condivisi fra le varianti); con
        ``livelli`` solo le righe di quella variante (una riga senza il campo e' ``r1``)."""
        righe = self.righe()
        if livelli is not None:
            righe = [r for r in righe if r.get("livelli", "r1") == livelli]
        if ultima_ora:
            limite = time.time() - 3600
            righe = [r for r in righe if r.get("t", 0) >= limite]
        return {
            "chiamate": len(righe),
            "token": sum(r.get("token", 0) for r in righe),
            "chiamate_sol": sum(1 for r in righe if "sol" in r.get("modello", "")),
        }


# ------------------------------------------------------------------------------------ cache e catene


def sostituisci(prompt: str, uscite: dict[str, str]) -> str:
    """Sostituisce i segnaposto ``{{id.output}}`` noti; quelli ignoti restano com'e'."""
    return SEGNAPOSTO.sub(lambda m: uscite.get(m.group(1), m.group(0)), prompt)


def dipendenze(compito: dict) -> list[str]:
    return sorted(set(SEGNAPOSTO.findall(compito["prompt"])) | set(compito.get("depends_on") or []))


def risolvi_cache(compiti: list[dict], cache: Cache) -> tuple[list[dict], dict[str, str]]:
    """Separa i compiti gia' in cache da quelli da eseguire.

    Un compito con segnaposto e' in cache solo se lo sono tutte le sue dipendenze (il suo prompt risolto e' la chiave); i
    compiti da eseguire hanno gia' inserito le uscite delle dipendenze in cache.
    """
    per_id = {c["id"]: c for c in compiti}
    dalla_cache: dict[str, str] = {}
    da_eseguire: list[dict] = []
    visti: set[str] = set()

    def visita(c: dict) -> None:
        if c["id"] in visti:
            return
        visti.add(c["id"])
        deps = [d for d in dipendenze(c) if d in per_id]
        for d in deps:
            visita(per_id[d])
        if all(d in dalla_cache for d in deps):
            prompt = sostituisci(c["prompt"], dalla_cache)
            out = cache.get(chiave_cache(c["model"], c.get("thinking", "low"), prompt))
            if out is not None:
                dalla_cache[c["id"]] = out
                return
        residue = [d for d in deps if d not in dalla_cache]
        t = {**c, "prompt": sostituisci(c["prompt"], dalla_cache)}
        t["depends_on"] = residue
        da_eseguire.append(t)

    for c in compiti:
        visita(c)
    return da_eseguire, dalla_cache


def raggruppa(compiti: list[dict], dimensione: int) -> list[list[dict]]:
    """Pezzi da ~``dimensione`` compiti che non spezzano un item (prefisso dell'id fino al primo ``_``)."""
    per_item: dict[str, list[dict]] = {}
    for c in compiti:
        per_item.setdefault(c["id"].split("_")[0], []).append(c)
    pezzi: list[list[dict]] = [[]]
    for gruppo in per_item.values():
        if pezzi[-1] and len(pezzi[-1]) + len(gruppo) > dimensione:
            pezzi.append([])
        pezzi[-1].extend(gruppo)
    return [p for p in pezzi if p]


# ------------------------------------------------------------------------------------ esecuzione


def carica_agentflow():
    spec = importlib.util.spec_from_file_location("agentflow", AGENTFLOW)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def esecutore_agentflow(compiti: list[dict], outdir: Path, max_parallel: int) -> dict[str, dict]:
    """Esegue un pezzo con ``agentflow`` (libreria): id -> risultato del compito."""
    af = carica_agentflow()
    outdir.mkdir(parents=True, exist_ok=True)
    tasks = af.normalize({"tasks": compiti}, base_dir=outdir)
    return af.run_workflow(tasks, outdir, max_parallel, allow_strata=False)["tasks"]


def motivo_stop(
    lavoro: Path, tetti: Tetti, registro: Registro, pezzo: list[dict], controlla_strata: bool = True
) -> str | None:
    """Perche' NON si deve lanciare questo pezzo (None = via libera)."""
    if (lavoro / "STOP").exists():
        return "STOP (file STOP presente)"
    if (lavoro / "PAUSA.json").exists():
        return "PAUSA.json presente: ripresa solo manuale"
    if controlla_strata:
        from ar.gpu_guard import GpuOccupata, rifiuta_se_strata

        try:
            rifiuta_se_strata("revisione GPT")
        except GpuOccupata as e:
            return f"Strata attivo: {e}"
    tot, ora = registro.totali(), registro.totali(ultima_ora=True)
    n_sol = sum(1 for c in pezzo if "sol" in c["model"])
    token = sum(stima_token(c["prompt"], c["model"]) for c in pezzo)
    if tot["chiamate"] + len(pezzo) > tetti.chiamate:
        return f"tetto chiamate ({tot['chiamate']}+{len(pezzo)} > {tetti.chiamate})"
    if tot["token"] + token > tetti.token:
        return f"tetto token ({tot['token']}+~{token} > {tetti.token})"
    if tot["chiamate_sol"] + n_sol > tetti.chiamate_sol:
        return f"tetto chiamate Sol ({tot['chiamate_sol']}+{n_sol} > {tetti.chiamate_sol})"
    if ora["chiamate"] + len(pezzo) > tetti.chiamate_ora:
        return f"tetto chiamate/ora ({ora['chiamate']}+{len(pezzo)} > {tetti.chiamate_ora})"
    return None


def interruttore(
    risultati: dict[str, dict],
    registro: Registro,
    valida: Callable[[str, str], bool] | None,
    dopo: str | None = None,
):
    """Scatta se qualche compito riporta un messaggio di quota (anche con stato ok) o se > 20% degli ultimi 50 compiti
    e' fallito o ha un'uscita non interpretabile. Restituisce (motivo, minuti_al_reset) oppure None."""
    for tid, r in risultati.items():
        testo = f"{r.get('error') or ''} {r.get('output') or ''}"
        if r.get("status") != "skipped" and e_quota(testo):
            return f"messaggio di quota in {tid}: {testo.strip()[:160]}", minuti_al_reset(testo)
    # solo i compiti di QUESTO run (ts >= dopo): i fallimenti prima di una pausa non devono riattivare l'interruttore
    righe = [r for r in registro.righe() if dopo is None or r.get("ts", "") >= dopo]
    ultimi = righe[-FINESTRA_TASSO:]
    if len(ultimi) >= 10:
        cattivi = sum(1 for r in ultimi if r["stato"] != "ok" or not r.get("valida", True))
        if cattivi / len(ultimi) > SOGLIA_TASSO:
            return (
                f"tasso di compiti falliti/non validi {cattivi}/{len(ultimi)} > {SOGLIA_TASSO:.0%}",
                None,
            )
    return None


def esegui_compiti(
    compiti: list[dict],
    lavoro: Path,
    tetti: Tetti,
    max_parallel: int = 8,
    dimensione_pezzo: int = 60,
    esecutore: Callable[[list[dict], Path, int], dict[str, dict]] | None = None,
    valida: Callable[[str, str], bool] | None = None,
    controlla_strata: bool = True,
    log: Callable[[str], None] = print,
    livelli: str = "r1",
) -> dict:
    """Esegue ``compiti`` a pezzi, rispettando tetti, cache e interruttore.

    ``valida(id, output)`` dice se un'uscita e' interpretabile (per il tasso di fallimento). ``livelli`` e' il nome
    della variante di modelli: finisce in ogni riga di ``registro.jsonl`` (campo ``livelli``) per filtrare i costi;
    tetti, cache e registro restano condivisi. Ritorna ``{"risultati": id -> {status, output, fonte}, "fermato":
    motivo | None, ...}``.
    """
    lavoro.mkdir(parents=True, exist_ok=True)
    esecutore = esecutore or esecutore_agentflow
    cache, registro = Cache(lavoro / "cache.jsonl"), Registro(lavoro / "registro.jsonl")
    risultati: dict[str, dict] = {}
    fermato: str | None = None
    n_run = n_cache = 0
    avvio = _ora()
    pezzi = raggruppa(compiti, dimensione_pezzo)
    for n, pezzo in enumerate(pezzi):
        da_eseguire, dalla_cache = risolvi_cache(pezzo, cache)
        for tid, out in dalla_cache.items():
            risultati[tid] = {"status": "ok", "output": out, "fonte": "cache"}
        n_cache += len(dalla_cache)
        if not da_eseguire:
            continue
        fermato = motivo_stop(lavoro, tetti, registro, da_eseguire, controlla_strata)
        if fermato:
            log(f"STOP prima del pezzo {n}: {fermato}")
            break
        pre = len(registro.righe())
        res = esecutore(da_eseguire, lavoro / "runs" / f"{int(time.time())}-{n:03d}", max_parallel)
        uscite = {tid: r["output"] for tid, r in res.items() if r.get("status") == "ok"}
        for t in da_eseguire:
            r = res[t["id"]]
            if r.get("status") == "skipped":
                risultati[t["id"]] = {"status": "skipped", "output": "", "fonte": "run"}
                continue
            u = r.get("usage") or {}
            ok = r.get("status") == "ok"
            interp = bool(ok and (valida is None or valida(t["id"], r["output"])))
            registro.aggiungi(
                {
                    "t": time.time(), "ts": _ora(), "id": t["id"], "modello": t["model"], "stato": r.get("status"),
                    "valida": interp, "token": u.get("totalTokens", 0), "in": u.get("input", 0),
                    "out": u.get("output", 0), "cache": u.get("cacheRead", 0), "ragionamento": u.get("reasoning", 0),
                    "dur": r.get("duration_s"), "errore": (r.get("error") or "")[:160], "livelli": livelli,
                }
            )  # fmt: skip
            risultati[t["id"]] = {
                "status": r.get("status"), "output": r.get("output", ""), "fonte": "run", "error": r.get("error"),
            }  # fmt: skip
            if ok and not e_quota(r["output"]):
                prompt = sostituisci(t["prompt"], {**dalla_cache, **uscite})
                cache.put(
                    chiave_cache(t["model"], t.get("thinking", "low"), prompt),
                    r["output"],
                    t["model"],
                    u,
                )
        n_run += len(da_eseguire)
        scatto = interruttore(res, registro, valida, avvio)
        _scrivi_stato(lavoro, registro, n, len(pezzi), scatto)
        if scatto:
            fermato = scatto[0]
            (lavoro / "PAUSA.json").write_text(
                json.dumps(
                    {"quando": _ora(), "motivo": scatto[0], "minuti_al_reset": scatto[1], "pezzo": n,
                     "compiti_nuovi_nel_pezzo": len(registro.righe()) - pre},
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )  # fmt: skip
            log(f"INTERRUTTORE al pezzo {n}: {scatto[0]} (ripresa solo manuale, vedi PAUSA.json)")
            break
        log(f"pezzo {n}: {len(da_eseguire)} compiti eseguiti, {len(dalla_cache)} dalla cache")
    return {"risultati": risultati, "fermato": fermato, "eseguiti": n_run, "da_cache": n_cache}


def _scrivi_stato(lavoro: Path, registro: Registro, pezzo: int, di: int, scatto) -> None:
    (lavoro / "stato.json").write_text(
        json.dumps(
            {"aggiornato": _ora(), "pezzo": pezzo, "pezzi_totali": di, **registro.totali(),
             "ultima_ora": registro.totali(ultima_ora=True), "interruttore": scatto[0] if scatto else None},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )  # fmt: skip
