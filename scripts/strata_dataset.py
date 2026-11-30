#!/usr/bin/env python
"""Finestra Strata: benchmark, dev_synth e controllo di risposta, da lanciare staccata (M0-S3-T2).

Fa tutto da sola, senza nessuno che guardi (e senza consumare token di sessione):

1. controlli: dati pronti (split, testo estratto), WSL spenta (``wsl --shutdown``), GPU libera,
   porta 8080 libera. Se qualcosa non va, esce senza avviare nulla (``esito: abortito``);
2. tiene sveglio il PC (``SetThreadExecutionState``) e avvia il server Strata (come
   ``run-swift-iq3_s.bat``, ma senza ``--open`` né ``pause``, che bloccherebbero una finestra nascosta);
3. attende ``/health`` con ``loaded`` fino a ``--attesa-avvio-min``;
4. benchmark: decodifica (token/s) e prefill a ~4K/16K/32K token;
5. dev_synth: domande sui documenti ``dev`` fino a ``--obiettivo`` o a ``--budget-ore``;
6. controllo di risposta su un campione (la domanda trova la propria citazione? è autosufficiente?);
7. ferma il server che ha avviato, verifica che la GPU si liberi, scrive ``<run>.DONE.json``.

Non fa la generazione grande (50-200K domande): prima serve il giudizio su ~50 domande
(>= 70% buone) e il G1. Stato in ``data/synth/<run>.stato.json``, log in ``<run>.log``.

Uso (lo lancia ``scripts/avvia_strata_dataset.ps1``)::

    python scripts/strata_dataset.py --solo-controlli       # niente server, solo verifiche
    python scripts/strata_dataset.py --run dev-2026-11-24
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import logging
import os
import random
import subprocess
import sys
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path

if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ar import gpu_guard  # noqa: E402
from ar.data import synth  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTI = ROOT / "data" / "splits" / "documents.csv"
ESTRATTI = ROOT / "data" / "extracted"
OUT = ROOT / "data" / "synth"
STRATA = Path(r"C:\Users\Matti\Desktop\Strata")
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
log = logging.getLogger("strata_dataset")


def adesso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Stato:
    """File di stato leggibile da fuori, riscritto a ogni passo."""

    def __init__(self, path: Path):
        self.path = path
        self.d: dict = {"inizio": adesso(), "fase": "avvio", "esito": "in corso"}

    def set(self, **kw) -> None:
        self.d.update(kw, aggiornato=adesso())
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=2, ensure_ascii=False) + "\n", "utf-8")
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------------
# dati
# ----------------------------------------------------------------------------------


def carica_documenti(
    split: str, massimo: int | None = None
) -> tuple[list[synth.DocumentoSintesi], list[str]]:
    manifest = {}
    for r in MANIFEST.read_text("utf-8").splitlines():
        if r.strip():
            d = json.loads(r)
            manifest.setdefault(d["doc_id"], d)
    righe = [
        r
        for r in csv.DictReader(DOCUMENTI.open(encoding="utf-8", newline=""))
        if r["split"] == split and r["ruolo"] == "principale"
    ]
    docs, mancanti = [], []
    for r in righe:
        cart = ESTRATTI / r["doc_id"]
        f = cart / "text.txt"
        if not f.is_file():
            mancanti.append(r["doc_id"])
            continue
        m = manifest.get(r["doc_id"], {})
        docs.append(
            synth.DocumentoSintesi(
                doc_id=r["doc_id"],
                testo=f.read_text("utf-8"),
                meta={
                    "emittente": m.get("emittente"),
                    "titolo": m.get("titolo"),
                    "anno": m.get("anno"),
                    "tipo": m.get("tipo"),
                },
                lingua=r["lingua"],
                righe_tabella=synth.righe_di_tabella(cart),
                intestazioni=synth.intestazioni_di_tabella(cart),
                split=split,
                cartella=cart,
            )
        )
    if massimo:
        docs = docs[:massimo]
    return docs, mancanti


# ----------------------------------------------------------------------------------
# sistema
# ----------------------------------------------------------------------------------


def in_un_job() -> bool | None:
    """``True`` se questo processo sta in un job object di Windows.

    Un job con KILL_ON_JOB_CLOSE uccide il processo quando chi l'ha creato muore. Il
    ``python.exe`` di un venv di uv è un lanciatore che ne crea uno attorno all'interprete vero:
    per questo ``avvia_strata_dataset.ps1`` lancia l'interprete base, non quello del venv.
    """
    if not sys.platform.startswith("win"):
        return None
    try:
        from ctypes import wintypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.IsProcessInJob.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.BOOL),
        ]
        k.IsProcessInJob.restype = wintypes.BOOL
        dentro = wintypes.BOOL(0)
        ok = k.IsProcessInJob(k.GetCurrentProcess(), None, ctypes.byref(dentro))
        return bool(dentro.value) if ok else None
    except (OSError, AttributeError):
        return None


def spegni_wsl() -> None:
    try:
        subprocess.run(["wsl", "--shutdown"], capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("wsl --shutdown: %s", e)
    time.sleep(5)


def tieni_sveglio(attivo: bool) -> None:
    """Il PC non va in sospensione finché questo thread (il principale) vive."""
    if not sys.platform.startswith("win"):
        return
    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = ctypes.c_uint32
    fn(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if attivo else ES_CONTINUOUS)


def avvia_server(
    strata: Path, config: Path, porta: int, log_path: Path, comando: list[str] | None = None
) -> subprocess.Popen:
    """Come ``run-swift-iq3_s.bat`` (senza ``--open``); ``comando`` serve solo ai test con un server finto."""
    py = strata / ".venv" / "Scripts" / "python.exe"
    cmd = comando or [
        str(py),
        str(strata / "serve" / "server.py"),
        "--engine",
        "strata",
        "--config",
        str(config),
        "--port",
        str(porta),
    ]
    env = {**os.environ, "PYTHONUTF8": "1"}
    out = log_path.open("ab")
    flags = (
        (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
        if sys.platform.startswith("win")
        else 0
    )
    log.info("avvio server: %s", " ".join(cmd))
    return subprocess.Popen(
        cmd, cwd=str(strata), env=env, stdout=out, stderr=subprocess.STDOUT, creationflags=flags
    )


def attendi_pronto(cli: synth.ClientStrata, proc: subprocess.Popen, minuti: float) -> bool:
    """Attende ``/health`` con il modello caricato.

    Se il server ascolta ma ``loaded`` resta falso per 3 minuti (può caricare il modello alla
    prima richiesta), si prosegue: il primo ``chat`` lo carica e aspetta fino al suo timeout.
    """
    fine = time.time() + minuti * 60
    ascolta_da = None
    while time.time() < fine:
        if proc.poll() is not None:
            log.error("il server è uscito con codice %s durante l'avvio", proc.returncode)
            return False
        try:
            h = cli._chiama("/health", timeout=10)  # noqa: SLF001
            if h.get("status") == "ok":
                ascolta_da = ascolta_da or time.time()
                if h.get("loaded", True) or time.time() - ascolta_da > 180:
                    return True
        except Exception:  # noqa: BLE001  (finché il server non ascolta ci sono errori di connessione)
            pass
        time.sleep(10)
    return False


def ferma_server(proc: subprocess.Popen | None) -> dict:
    """Ferma il server che abbiamo avviato e i suoi motori; verifica che la GPU si liberi."""
    info: dict = {}
    if proc is not None and proc.poll() is None:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False
        )
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            info["attenzione"] = "il server non è uscito entro 60 s"
    # motori orfani: all'avvio abbiamo verificato che nessuno girava, quindi sono nostri
    for nome in ("strata.exe", "strata-vision.exe"):
        subprocess.run(["taskkill", "/IM", nome, "/F"], capture_output=True, check=False)
    for _ in range(30):
        if (
            not gpu_guard.porta_aperta()
            and (gpu_guard.memoria_gpu_usata_mib() or 0) < gpu_guard.SOGLIA_MIB_LIBERA
        ):
            break
        time.sleep(2)
    info["gpu_usata_mib_dopo"] = gpu_guard.memoria_gpu_usata_mib()
    info["porta_aperta_dopo"] = gpu_guard.porta_aperta()
    return info


# ----------------------------------------------------------------------------------
# benchmark e giudizio
# ----------------------------------------------------------------------------------


def brano(docs: list[synth.DocumentoSintesi], token: int, salta: int) -> str:
    """Testo reale di circa ``token`` token, da documenti diversi a ogni dimensione (niente prefisso in cache)."""
    n = int(token * synth.CARATTERI_PER_TOKEN)
    pezzi, tot = [], 0
    for d in docs[salta:] + docs[:salta]:
        pezzi.append(d.testo[: n - tot])
        tot += len(pezzi[-1])
        if tot >= n:
            break
    return "\n\n".join(pezzi)


def benchmark(
    cli: synth.ClientStrata,
    docs: list[synth.DocumentoSintesi],
    stato: Stato,
    dimensioni: tuple[int, ...] = (4096, 16384, 32768),
) -> dict:
    res: dict = {"prefill": {}}
    cli.chat(
        [{"role": "user", "content": "Rispondi solo: ok"}], max_token=4, temperatura=0.0
    )  # caldo
    r = cli.chat(
        [
            {
                "role": "user",
                "content": "Scrivi un testo continuo di circa 400 parole sulla "
                "manutenzione degli impianti industriali.",
            }
        ],
        max_token=500,
        temperatura=0.7,
    )
    res["decodifica"] = {
        "output_token": r["output_token"],
        "secondi": r["secondi"],
        "token_s": round((r["output_token"] or 0) / max(r["secondi"], 1e-6), 1),
        "timings": r["timings"],
    }
    stato.set(benchmark=res)
    for i, n in enumerate(dimensioni):
        nonce = uuid.uuid4().hex
        testo = f"[{nonce}]\n" + brano(docs, n, salta=(i * 7) % max(len(docs), 1))
        try:
            r = cli.chat(
                [{"role": "user", "content": testo + "\n\nRispondi solo con la parola OK."}],
                max_token=2,
                temperatura=0.0,
            )
            res["prefill"][str(n)] = {
                "prompt_token": r["prompt_token"],
                "secondi": r["secondi"],
                "token_s": round((r["prompt_token"] or 0) / max(r["secondi"], 1e-6), 1),
                "timings": r["timings"],
            }
        except Exception as e:  # noqa: BLE001
            res["prefill"][str(n)] = {"errore": f"{type(e).__name__}: {e}"}
            log.warning("prefill %d: %s", n, e)
            break
        stato.set(benchmark=res)
    return res


def campione_giudizio(accettate: list[dict], n: int, seed: int = 0) -> list[dict]:
    """``n`` domande spartite tra i documenti (una per documento, poi di nuovo)."""
    per_doc: dict[str, list[dict]] = {}
    for r in accettate:
        per_doc.setdefault(r["doc_id"], []).append(r)
    rng = random.Random(seed)
    code = [rng.sample(v, len(v)) for v in per_doc.values()]
    rng.shuffle(code)
    out: list[dict] = []
    while len(out) < n and any(code):
        for c in code:
            if c and len(out) < n:
                out.append(c.pop())
    return out


def giudizio(
    cli: synth.ClientStrata,
    docs: list[synth.DocumentoSintesi],
    accettate: list[dict],
    n: int,
    scadenza: float,
    f_out: Path,
    stato: Stato,
) -> dict:
    per_id = {d.doc_id: d for d in docs}
    righe = []
    for rec in campione_giudizio(accettate, n):
        if time.time() > scadenza:
            break
        try:
            g = synth.giudica(cli, per_id[rec["doc_id"]], rec)
        except Exception as e:  # noqa: BLE001
            log.warning("giudizio %s: %s", rec["qid"], e)
            continue
        righe.append(g)
        with f_out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
        stato.set(giudizio_parziale=len(righe))
    k = len(righe)
    buone = sum(1 for g in righe if g["ritrovata"] and g["autonoma"])
    return {
        "campione": k,
        "ritrovate": sum(1 for g in righe if g["ritrovata"]),
        "autonome": sum(1 for g in righe if g["autonoma"]),
        "buone": buone,
        "quota_buone": round(buone / k, 3) if k else None,
    }


# ----------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", default=f"dev-{datetime.now().strftime('%Y-%m-%d')}")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--obiettivo", type=int, default=1000)
    ap.add_argument("--finestre-per-documento", type=int, default=16)
    ap.add_argument(
        "--budget-ore", type=float, default=6.0, help="tempo massimo di benchmark+sintesi+giudizio"
    )
    ap.add_argument(
        "--giudizio", type=int, default=60, help="domande da controllare a fine sintesi"
    )
    ap.add_argument("--finestra-token", type=int, default=3000)
    ap.add_argument("--domande-per-finestra", type=int, default=3)
    ap.add_argument(
        "--prompt-version",
        choices=synth.PROMPT_VERSIONI,
        default=synth.PROMPT_VERSION,
        help="p2 (default) o p3 (contesto di sezione, intestazione di tabella, filtri letterali); "
        "con p3 usare un --run nuovo",
    )
    ap.add_argument("--attesa-avvio-min", type=float, default=60.0)
    ap.add_argument("--strata-dir", default=str(STRATA))
    ap.add_argument("--config", default="strata-swift-iq3_s.json")
    ap.add_argument("--porta", type=int, default=8080)
    ap.add_argument("--max-documenti", type=int, default=0)
    ap.add_argument("--min-documenti", type=int, default=10)
    ap.add_argument(
        "--comando-server-json", default="", help="solo per i test: lista JSON al posto di Strata"
    )
    ap.add_argument("--solo-controlli", action="store_true", help="verifica i prerequisiti e basta")
    a = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    stato = Stato(OUT / f"{a.run}.stato.json")
    logging.basicConfig(
        filename=OUT / f"{a.run}.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    proc: subprocess.Popen | None = None
    t_inizio = time.time()
    esito, errore = "errore", None
    try:
        stato.set(fase="controlli", run=a.run, argomenti=vars(a), processo_in_un_job=in_un_job())
        if not DOCUMENTI.is_file():
            raise RuntimeError(f"manca {DOCUMENTI}: esegui scripts/prepara_dataset.py")
        docs, mancanti = carica_documenti(a.split, a.max_documenti or None)
        stato.set(documenti=len(docs), senza_testo_estratto=len(mancanti))
        if len(docs) < a.min_documenti:
            raise RuntimeError(
                f"solo {len(docs)} documenti {a.split} con testo estratto ({len(mancanti)} senza)"
            )
        log.info("documenti %s: %d (senza testo: %d)", a.split, len(docs), len(mancanti))

        if not a.solo_controlli:
            spegni_wsl()
        problemi = gpu_guard.problemi_per_strata()
        if a.solo_controlli:
            stato.set(
                fase="controlli finiti",
                esito="ok" if not problemi else "controlli con problemi",
                problemi_gpu=problemi,
            )
            log.info("solo controlli: problemi GPU = %s", problemi)
            return 0
        if problemi:
            esito = "abortito"
            raise RuntimeError("; ".join(problemi))

        tieni_sveglio(True)
        stato.set(fase="avvio del server")
        cli = synth.ClientStrata(f"http://127.0.0.1:{a.porta}")
        proc = avvia_server(
            Path(a.strata_dir),
            Path(a.strata_dir) / a.config,
            a.porta,
            OUT / f"{a.run}.server.log",
            json.loads(a.comando_server_json) if a.comando_server_json else None,
        )
        stato.set(pid_server=proc.pid)
        t0 = time.time()
        if not attendi_pronto(cli, proc, a.attesa_avvio_min):
            raise RuntimeError("il server non è diventato pronto (vedi il log del server)")
        stato.set(fase="benchmark", secondi_avvio=round(time.time() - t0))
        scadenza = t_inizio + a.budget_ore * 3600
        bench = benchmark(cli, docs, stato)

        stato.set(fase="dev_synth")
        scadenza_sintesi = (
            scadenza - 0.2 * a.budget_ore * 3600
        )  # un quinto del budget per il giudizio
        sint = synth.genera(
            docs,
            cli,
            OUT,
            a.run,
            obiettivo=a.obiettivo,
            domande_per_finestra=a.domande_per_finestra,
            prompt_version=a.prompt_version,
            token_finestra=a.finestra_token,
            finestre_per_documento=a.finestre_per_documento,
            scadenza=scadenza_sintesi,
            avanzamento=lambda x: stato.set(
                accettate=x["accettate"], finestre_tentate=x["finestre"]
            ),
        )
        stato.set(sintesi=sint, fase="giudizio")
        accettate = synth._leggi_jsonl(OUT / f"{a.run}.jsonl")  # noqa: SLF001
        if sint.get("interrotto") and len(accettate) < 10:
            raise RuntimeError(f"generazione interrotta: {sint['interrotto']}")
        giu = giudizio(
            cli, docs, accettate, a.giudizio, scadenza, OUT / f"{a.run}.giudizio.jsonl", stato
        )
        tentativi = synth._leggi_jsonl(OUT / f"{a.run}.tentativi.jsonl")  # noqa: SLF001
        n_t = len(tentativi) or 1
        riepilogo = {
            "run": a.run,
            "split": a.split,
            "documenti": len(docs),
            "domande_accettate": len(accettate),
            "finestre_tentate": len(tentativi),
            "domande_per_chiamata": round(len(accettate) / n_t, 2),
            "secondi_per_chiamata": round(sum(t["secondi"] for t in tentativi) / n_t, 1),
            "tipi": {
                t: sum(1 for r in accettate if r["type"] == t)
                for t in {r["type"] for r in accettate}
            },
            "scarti": sint.get("scartate"),
            "json_non_valido": sint.get("json_non_valido"),
            "benchmark": bench,
            "giudizio": giu,
            "criterio_70": ("promosso" if (giu["quota_buone"] or 0) >= 0.7 else "NON promosso")
            if giu["campione"] >= 30
            else "campione troppo piccolo",
            "durata_ore": round((time.time() - t_inizio) / 3600, 2),
        }
        stato.set(riepilogo=riepilogo)
        (OUT / f"{a.run}.riepilogo.json").write_text(
            json.dumps(riepilogo, indent=2, ensure_ascii=False), "utf-8"
        )
        esito = "ok"
    except Exception as e:  # noqa: BLE001
        errore = f"{type(e).__name__}: {e}"
        log.error("%s\n%s", errore, traceback.format_exc())
        if esito != "abortito":
            esito = "errore"
    finally:
        if not a.solo_controlli:
            try:
                stato.set(fase="arresto del server")
                # solo se il server l'abbiamo avviato noi: in un abort per "porta occupata" quello
                # in ascolto è dell'utente e non si tocca
                chiusura = ferma_server(proc) if proc is not None else {"server_avviato": False}
            except Exception as e:  # noqa: BLE001
                chiusura = {"errore_arresto": str(e)}
            tieni_sveglio(False)
            (OUT / f"{a.run}.DONE.json").write_text(
                json.dumps(
                    {
                        "esito": esito,
                        "errore": errore,
                        "fine": adesso(),
                        "chiusura": chiusura,
                        "durata_ore": round((time.time() - t_inizio) / 3600, 2),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                "utf-8",
            )
            stato.set(fase="finito", esito=esito, errore=errore, chiusura=chiusura)
    return 0 if esito == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
