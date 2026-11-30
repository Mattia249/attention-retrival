"""Hidden del backbone per le sole domande di uno o piu' file jsonl, in una cache torch SEPARATA.

Codifica le domande col backbone troncato (template e ``max_token`` di default, come ``eval_rapida``)
e le salva in ``--cache`` con lo stesso formato di ``E.codifica_domande_dev``:
``{"chiave": {"template", "max_token"}, "voci": {qid: (hidden bf16 cpu [n, H], inizio)}}``.

``--cache`` non puo' chiamarsi ``domande.pt``: quel nome e' la cache degli hidden-dir, usata da
``eval_rapida``, ``sistema_finale`` e ``dump_candidati``, e questo script non la tocca.

Le domande gia' presenti in ``--cache`` non si ricodificano. Se il file ha un'altra chiave lo script
si ferma senza sovrascriverlo (riscriverebbe il file perdendo le voci vecchie). Lo stesso qid con un
testo diverso in due file e' un errore, perche' la cache e' per qid.

Uso (GPU libera, priorita' alta):
  .venv/Scripts/python.exe -X utf8 scripts/codifica_domande.py --domande <a.jsonl> \
      [--domande <b.jsonl> ...] --cache <cartella>/domande-<nome>.pt [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from sistema_finale import _priorita_processo  # noqa: E402

NOME_VIETATO = "domande.pt"
BACKBONE_TRONCATO = RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"


def unisci_domande(gruppi: list[list[dict]]) -> list[dict]:
    """Una domanda per qid (la prima comparsa, in ordine). Stesso qid con testo diverso: errore."""
    per_qid: dict[str, dict] = {}
    for domande in gruppi:
        for q in domande:
            vecchia = per_qid.get(q["qid"])
            if vecchia is None:
                per_qid[q["qid"]] = q
            elif vecchia["question"] != q["question"]:
                raise SystemExit(f"qid {q['qid']!r} con testi diversi in due file")
    return list(per_qid.values())


def qid_in_cache(cache: Path, chiave: dict) -> set[str]:
    """I qid gia' nella cache: ``set()`` se il file non c'e'; errore se la chiave non corrisponde."""
    import torch

    if not cache.is_file():
        return set()
    dati = torch.load(cache, weights_only=False)
    if dati.get("chiave") != chiave:
        raise SystemExit(
            f"{cache}: chiave {dati.get('chiave')} diversa da {chiave}; non lo sovrascrivo"
        )
    return set(dati["voci"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--domande", action="append", required=True, metavar="JSONL", help="file di domande (ripetibile)"
    )
    p.add_argument("--cache", required=True, metavar="FILE.pt", help="cache di destinazione")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    cache = Path(a.cache)
    if cache.suffix != ".pt":
        p.error("--cache deve essere un file .pt")
    if cache.name.lower() == NOME_VIETATO:
        p.error(
            "--cache non puo' chiamarsi domande.pt: e' la cache degli hidden-dir "
            "(eval_rapida, sistema_finale, dump_candidati)"
        )

    t_inizio = time.perf_counter()
    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print("ATTENZIONE: priorita' non alta. PRIORITA' LETTA: " + priorita.upper(), flush=True)

    from transformers import AutoTokenizer

    import ar
    from ar.gpu_guard import rifiuta_se_strata
    from ar.model.backbone import Backbone
    from ar.train import data as D
    from ar.train import eval_rapida as E

    rifiuta_se_strata("codifica_domande")
    cfg = ar.config.load(RADICE / "configs", verbose=False)

    domande = unisci_domande([D.leggi_jsonl(percorso) for percorso in a.domande])
    if not domande:
        raise SystemExit("nessuna domanda nei file indicati")
    chiave = {"template": D.TEMPLATE_DOMANDA, "max_token": D.MAX_TOKEN_DOMANDA}
    gia = qid_in_cache(cache, chiave)
    mancano = [q for q in domande if q["qid"] not in gia]
    print(
        f"domande: {len(domande)} (da {len(a.domande)} file); gia' in cache: "
        f"{len(domande) - len(mancano)}; nuove da codificare: {len(mancano)}",
        flush=True,
    )

    if mancano:
        tok = AutoTokenizer.from_pretrained(
            cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
        )
        bb = Backbone.da_copia(str(BACKBONE_TRONCATO), device=a.device, attn_impl="sdpa")
        # codifica_domande_dev codifica solo le mancanti e riscrive il file con tutte le voci
        E.codifica_domande_dev(bb, tok, domande, cache=cache, device=a.device)
        print(f"codificate {len(mancano)} domande nuove", flush=True)
    print(
        f"cache: {cache} ({'aggiornata' if mancano else 'invariata'}); "
        f"secondi {time.perf_counter() - t_inizio:.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
