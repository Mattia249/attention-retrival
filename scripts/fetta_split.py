"""Split congelato dei 51 documenti dev in «sviluppo» e «conferma» per la fetta interna (docs/13).

Unita' di assegnazione: il gruppo (``gruppo`` di ``data/splits/documents.csv``), cosi' una famiglia emittente non sta
mai da entrambe le parti. Bilanciamento: tipo x lingua dei documenti (minimizza lo scarto fra le due meta'), a parita'
l'assegnazione e' deterministica (seme fisso). Il gruppo con il documento Conad (fuga di famiglia con il train, vedi
docs/09 #13) va sempre in «sviluppo»: la conferma non contiene famiglie che compaiono anche nel training.

Scrive ``data/slice-interna/split.json`` (assegnazione, conteggi e SHA-256 dell'elenco) e non lo sovrascrive se esiste
(il file e' congelato): per rifarlo bisogna cancellarlo a mano.

Uso:  .venv/Scripts/python.exe -X utf8 scripts/fetta_split.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
DOCUMENTI = RADICE / "data" / "splits" / "documents.csv"
USCITA = RADICE / "data" / "slice-interna" / "split.json"
SEME = 20261127
FORZA_SVILUPPO_EMITTENTI = ("conad",)  # famiglia che compare anche nel training (docs/09 #13)


def main() -> int:
    if USCITA.exists():
        print(f"{USCITA} esiste gia' (congelato): non si sovrascrive", file=sys.stderr)
        return 1
    righe = [r for r in csv.DictReader(DOCUMENTI.open(encoding="utf-8")) if r["split"] == "dev" and r["ruolo"] == "principale"]
    gruppi: dict[str, list[dict]] = defaultdict(list)
    for r in righe:
        gruppi[r["gruppo"]].append(r)
    forzati = {g for g, ds in gruppi.items() if any(f in (d["emittente"] or "").lower() or f in g.lower() for d in ds for f in FORZA_SVILUPPO_EMITTENTI)}

    def strati(ds):
        return Counter((d["tipo"], d["lingua"]) for d in ds)

    lato: dict[str, str] = {g: "sviluppo" for g in forzati}
    cont = {"sviluppo": Counter(), "conferma": Counter()}
    for g in forzati:
        cont["sviluppo"].update(strati(gruppi[g]))
    resto = [g for g in gruppi if g not in forzati]
    rng = random.Random(SEME)
    rng.shuffle(resto)
    resto.sort(key=lambda g: -len(gruppi[g]))  # stabile: i gruppi grandi per primi, ordine casuale tra pari
    n_doc = {"sviluppo": sum(len(gruppi[g]) for g in forzati), "conferma": 0}
    for g in resto:
        s = strati(gruppi[g])

        def costo(l: str) -> float:
            altro = "conferma" if l == "sviluppo" else "sviluppo"
            c = Counter(cont[l]) + s
            sq = sum((c[k] - cont[altro][k]) ** 2 for k in set(c) | set(cont[altro]))
            return sq + 0.5 * abs(n_doc[l] + len(gruppi[g]) - n_doc[altro])

        l = min(("sviluppo", "conferma"), key=lambda x: (costo(x), x))
        lato[g] = l
        cont[l].update(s)
        n_doc[l] += len(gruppi[g])

    assegnazione = {d["doc_id"]: lato[g] for g, ds in gruppi.items() for d in ds}
    out = {
        "creato": datetime.now(UTC).isoformat(timespec="seconds"),
        "seme": SEME,
        "regola": "unita' = gruppo; bilanciato per tipo x lingua; famiglie nel training (Conad) in sviluppo",
        "gruppi_forzati_in_sviluppo": sorted(forzati),
        "n_documenti": {"sviluppo": n_doc["sviluppo"], "conferma": n_doc["conferma"]},
        "n_gruppi": dict(Counter(lato.values())),
        "per_tipo_lingua": {l: {f"{k[0]}|{k[1]}": v for k, v in sorted(cont[l].items())} for l in cont},
        "documenti": dict(sorted(assegnazione.items())),
        "sha256_elenco": hashlib.sha256(json.dumps(sorted(assegnazione.items())).encode()).hexdigest(),
    }
    USCITA.parent.mkdir(parents=True, exist_ok=True)
    USCITA.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_documenti", "n_gruppi", "gruppi_forzati_in_sviluppo", "sha256_elenco")}, ensure_ascii=False))
    for l in ("sviluppo", "conferma"):
        print(l, dict(sorted(cont[l].items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
