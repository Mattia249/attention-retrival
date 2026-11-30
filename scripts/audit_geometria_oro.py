"""Limite di budget con accesso oracolare al primo span, prima della ricerca."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from transformers import AutoTokenizer

import ar
from ar.train import data
from audit_esterni_archiviati import OUT, STORICI
from sonda6_comune import RADICE


def main():
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
    report = {}
    for sorgente in STORICI:
        cartella = RADICE / "data/esterno-preparato" / sorgente
        domande = data.leggi_jsonl(cartella / "domande.jsonl")
        per_doc = defaultdict(list)
        for q in domande:
            per_doc[q["doc_id"]].append(q["answer_char_spans"])
        lunghezze = []
        n_multi = 0
        for doc_id, liste in per_doc.items():
            _, off = data.tokenizza_documento(tok, data.leggi_testo(doc_id, cartella / "estratti"))
            for spans in liste:
                n_multi += len(spans) > 1
                span = data.span_in_token(off, *spans[0])
                lunghezze.append(span[1] - span[0] if span else 0)
        report[sorgente] = {
            "n_domande": len(domande),
            "n_multi_span": n_multi,
            "percentili_token_oro_p50_p90_p99": np.percentile(lunghezze, [50, 90, 99]).tolist(),
            "oltre_192_token_oro": sum(n > 192 for n in lunghezze),
            "impossibili_anche_con_oracolo_2k": sum(n == 0 or n > 4096 for n in lunghezze),
        }
        print(sorgente, report[sorgente], flush=True)
    (OUT / "geometria_oro.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
