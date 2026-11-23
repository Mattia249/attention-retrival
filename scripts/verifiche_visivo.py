#!/usr/bin/env python
"""V13: input visivo di Qwen3.5 (docs/fasi/M0-fondamenta.md).

Accettazione: *"Una pagina: il conteggio dei token va confrontato con i 1.280–1.792
attesi; si salva la mappa dei patch."*

Gira su **CPU**: servono solo il processor e il conteggio dei patch, non la torre
visiva in forward. Il conteggio viene da ``image_grid_thw`` diviso per il quadrato di
``merge_size`` (convenzione Qwen-VL).

Uso::

    python scripts/verifiche_visivo.py
    python scripts/verifiche_visivo.py --pdf data/raw/wikipedia/it/Sole.pdf --page 1 \
        --dpi 96,120,150,200,240

Scrive ``runs/<data>-visivo/``: ``REPORT.md``, ``conteggi.json``,
``patch_map.json`` e ``pagina-p<d>-<dpi>dpi.png`` con la griglia dei patch disegnata.
Aggiunge anche una sezione a ``runs/<data>-verifiche/REPORT.md`` (marker V13).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MARCATORE = "<!-- verifiche-visivo -->"


def render(pdf: Path, pagina: int, dpi: int):
    import io

    import pymupdf
    from PIL import Image

    doc = pymupdf.open(pdf)
    pix = doc[pagina].get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    doc.close()
    return img


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", default=str(ROOT / "data" / "raw" / "wikipedia" / "it" / "Sole.pdf"))
    p.add_argument("--page", type=int, default=1)
    p.add_argument("--dpi", default="96,120,150,192,240")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)

    from transformers import AutoProcessor

    import ar
    import new_run

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    attesi = list(cfg.backbone.vision.token_per_page)
    pdf = Path(a.pdf)
    if not pdf.is_file():
        print(f"PDF non trovato: {pdf}", file=sys.stderr)
        return 2

    processor = AutoProcessor.from_pretrained(cfg.backbone.model)
    image_processor = getattr(processor, "image_processor", None)
    classe = type(processor).__name__
    patch = getattr(image_processor, "patch_size", None)
    merge = getattr(image_processor, "merge_size", None)
    min_px = getattr(image_processor, "min_pixels", None)
    max_px = getattr(image_processor, "max_pixels", None)

    conteggi: list[dict] = []
    scelta: dict | None = None
    for dpi in [int(x) for x in a.dpi.split(",") if x.strip()]:
        img = render(pdf, a.page, dpi)
        w, h = img.size
        try:
            dati = image_processor(images=img, return_tensors="pt")
        except Exception as e:  # il processor vuole lista/pil/mask
            conteggi.append({"dpi": dpi, "pixel": [w, h], "esito": f"{type(e).__name__}: {e}"})
            continue
        chiavi = sorted(dati.keys())
        griglia = dati.get("image_grid_thw")
        if griglia is None:
            conteggi.append({"dpi": dpi, "pixel": [w, h], "chiavi": chiavi, "esito": "griglia assente"})
            continue
        t, hg, wg = [int(x) for x in griglia[0].tolist()]
        n_patch = t * hg * wg
        token = n_patch // int(merge) ** 2 if merge else n_patch
        riga = {
            "dpi": dpi,
            "pixel": [w, h],
            "chiavi": chiavi,
            "grid_thw": [t, hg, wg],
            "patch": n_patch,
            "token_pagina": token,
            "in_attesi": attesi[0] <= token <= attesi[1],
            "esito": "ok",
        }
        conteggi.append(riga)
        print(f"dpi {dpi}: {w}x{h} -> grid {t}x{hg}x{wg} patch {n_patch} token {token} "
              f"{'DENTRO' if riga['in_attesi'] else 'fuori'} [{attesi[0]}, {attesi[1]}]")
        if riga["in_attesi"] and scelta is None:
            scelta = riga

    run_dir = new_run.create_run("visivo", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "conteggi.json").write_text(
        json.dumps(
            {
                "verifica": "V13",
                "titolo": "input visivo di Qwen3.5: processor e token per pagina",
                "pdf": str(pdf).replace("\\", "/"),
                "pagina": a.page,
                "processor": classe,
                "patch_size": patch,
                "merge_size": merge,
                "min_pixels": min_px,
                "max_pixels": max_px,
                "token_attesi": attesi,
                "conteggi": conteggi,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    mappa = None
    png = None
    if scelta:
        img = render(pdf, a.page, scelta["dpi"])
        t, hg, wg = scelta["grid_thw"]
        w, h = img.size
        px, py = w / wg, h / hg
        celle = []
        for r in range(hg // int(merge)):
            for c in range(wg // int(merge)):
                celle.append(
                    {
                        "patch_token": r * (wg // int(merge)) + c,
                        "grid": [r, c],
                        "bbox_pixel": [
                            round(c * merge * px, 1),
                            round(r * merge * py, 1),
                            round((c + 1) * merge * px, 1),
                            round((r + 1) * merge * py, 1),
                        ],
                    }
                )
        mappa = {
            "pdf": str(pdf).replace("\\", "/"),
            "pagina": a.page,
            "dpi": scelta["dpi"],
            "pixel": [w, h],
            "grid_thw": [t, hg, wg],
            "merge_size": merge,
            "patch_size": patch,
            "token_pagina": scelta["token_pagina"],
            "celle": celle,
        }
        (run_dir / "patch_map.json").write_text(
            json.dumps(mappa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        from PIL import ImageDraw

        disegno = ImageDraw.Draw(img)
        for cella in celle:
            disegno.rectangle(cella["bbox_pixel"], outline=(255, 0, 0), width=1)
        png = run_dir / f"pagina-p{a.page}-{scelta['dpi']}dpi.png"
        img.save(png)

    dentro = [c for c in conteggi if c.get("in_attesi")]
    record_stato = "CHIUSA" if dentro and mappa else "APERTA"
    esito = (
        f"processor {classe}, patch {patch}, merge {merge}: a "
        f"{scelta['dpi']} dpi la pagina fa **{scelta['token_pagina']} token** "
        f"(attesi {attesi[0]}–{attesi[1]})"
        if dentro
        else f"nessun dpi produce token in {attesi}: {conteggi}"
    )

    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Input visivo di Qwen3.5 (V13)",
                "",
                f"- comando: `python scripts/verifiche_visivo.py --pdf {pdf.name} "
                f"--page {a.page} --dpi {a.dpi}`",
                f"- commit `{new_run.git_commit(ROOT)}` | modello: `{cfg.backbone.model}`",
                f"- processor: `{classe}` | patch_size: {patch} | merge_size: {merge} | "
                f"min_pixels: {min_px} | max_pixels: {max_px}",
                f"- pagina {a.page} di `{pdf.name}`",
                "",
                "| dpi | pixel | grid_thw | patch | token/pagina | nei 1.280–1.792 attesi |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {c.get('dpi')} | {c.get('pixel')} | {c.get('grid_thw', c.get('chiavi'))} | "
                f"{c.get('patch', '')} | {c.get('token_pagina', '')} | "
                f"{'si' if c.get('in_attesi') else c.get('esito')} |"
                for c in conteggi
            ]
            + [
                "",
                f"- esito: {esito}",
                f"- mappa dei patch: `{png.name if png else 'non salvata'}` "
                f"(JSON: `patch_map.json`, {len(mappa['celle']) if mappa else 0} celle)",
                f"- stato: **{record_stato}**",
                "",
                "Nota: il conteggio e` il numero di token visivi nella sequenza del LLM",
                "(patch / merge_size^2). La torre visiva in forward e` M5-S14.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # sezione nel report delle verifiche V1-V13
    v_dir = new_run.create_run("verifiche", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    report = v_dir / "REPORT.md"
    righe = [
        MARCATORE,
        "",
        "## V13 (input visivo di Qwen3.5)",
        "",
        f"- comando: `python scripts/verifiche_visivo.py` (CPU) | processor `{classe}`, "
        f"patch {patch}, merge {merge}",
        f"- pagina {a.page} di `{pdf.name}`: {esito}",
        "- mappa dei patch salvata in `runs/` (patch_map.json + PNG con la griglia)",
        f"- stato: **{record_stato}** | dettagli: `runs/<data>-visivo/REPORT.md`",
        "",
    ]
    testo = report.read_text("utf-8") if report.is_file() else "# Verifiche M0\n"
    if MARCATORE in testo:
        inizio = testo.index(MARCATORE)
        resto = testo[inizio:]
        tag = resto.find("## ", len(MARCATORE))
        fine = inizio + len(MARCATORE) + tag if tag > 0 else len(testo)
        testo = testo[:inizio] + "\n".join(righe) + "\n" + testo[fine:]
    else:
        testo = testo.rstrip() + "\n\n" + "\n".join(righe) + "\n"
    report.write_text(testo, encoding="utf-8")

    print(esito)
    print(f"stato: {record_stato} | report: {run_dir / 'REPORT.md'}")
    return 0 if record_stato == "CHIUSA" else 1


if __name__ == "__main__":
    raise SystemExit(main())
