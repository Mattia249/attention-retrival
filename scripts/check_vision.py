#!/usr/bin/env python
"""V13: Qwen3.5 visual input check (docs/fasi/M0-fondamenta.md).

Acceptance criterion: *"One page: compare token count against expected 1,280-1,792;
save the patch map."*

Runs on **CPU**: only the processor and patch counting are needed, not a vision
forward pass. Token count comes from ``image_grid_thw`` divided by ``merge_size**2``
(Qwen-VL convention).

Usage::

    python scripts/check_vision.py
    python scripts/check_vision.py --pdf data/raw/wikipedia/it/Sole.pdf --page 1 \\
        --dpi 96,120,150,200,240

Writes ``runs/<date>-vision/``: ``REPORT.md``, ``counts.json``, ``patch_map.json``,
and ``page-p<d>-<dpi>dpi.png`` with the patch grid overlaid. Also appends a V13
section to ``runs/<date>-checks/REPORT.md``.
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

MARKER = "<!-- checks-vision -->"


def render_page(pdf: Path, page_idx: int, dpi: int):
    import io

    import pymupdf
    from PIL import Image

    doc = pymupdf.open(pdf)
    pix = doc[page_idx].get_pixmap(dpi=dpi)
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

    import cr
    import new_run

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    expected_range = list(cfg.backbone.vision.tokens_per_page)
    pdf = Path(a.pdf)
    if not pdf.is_file():
        print(f"PDF not found: {pdf}", file=sys.stderr)
        return 2

    processor = AutoProcessor.from_pretrained(cfg.backbone.model)
    image_processor = getattr(processor, "image_processor", None)
    proc_class = type(processor).__name__
    patch = getattr(image_processor, "patch_size", None)
    merge = getattr(image_processor, "merge_size", None)
    min_px = getattr(image_processor, "min_pixels", None)
    max_px = getattr(image_processor, "max_pixels", None)

    counts: list[dict] = []
    choice: dict | None = None
    for dpi in [int(x) for x in a.dpi.split(",") if x.strip()]:
        img = render_page(pdf, a.page, dpi)
        w, h = img.size
        try:
            data = image_processor(images=img, return_tensors="pt")
        except Exception as e:  # processor may require list/pil/mask
            counts.append({"dpi": dpi, "pixels": [w, h], "status": f"{type(e).__name__}: {e}"})
            continue
        keys = sorted(data.keys())
        grid = data.get("image_grid_thw")
        if grid is None:
            counts.append({"dpi": dpi, "pixels": [w, h], "keys": keys, "status": "grid missing"})
            continue
        t, hg, wg = [int(x) for x in grid[0].tolist()]
        n_patches = t * hg * wg
        tokens = n_patches // int(merge) ** 2 if merge else n_patches
        row = {
            "dpi": dpi,
            "pixels": [w, h],
            "keys": keys,
            "grid_thw": [t, hg, wg],
            "patches": n_patches,
            "tokens_per_page": tokens,
            "in_expected": expected_range[0] <= tokens <= expected_range[1],
            "status": "ok",
        }
        counts.append(row)
        print(
            f"dpi {dpi}: {w}x{h} -> grid {t}x{hg}x{wg} patches {n_patches} tokens {tokens} "
            f"{'IN' if row['in_expected'] else 'out'} [{expected_range[0]}, {expected_range[1]}]"
        )
        if row["in_expected"] and choice is None:
            choice = row

    run_dir = new_run.create_run("vision", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "counts.json").write_text(
        json.dumps(
            {
                "check": "V13",
                "title": "Qwen3.5 visual input: processor and tokens per page",
                "pdf": str(pdf).replace("\\", "/"),
                "page": a.page,
                "processor": proc_class,
                "patch_size": patch,
                "merge_size": merge,
                "min_pixels": min_px,
                "max_pixels": max_px,
                "expected_tokens": expected_range,
                "counts": counts,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    patch_map = None
    png = None
    if choice:
        img = render_page(pdf, a.page, choice["dpi"])
        t, hg, wg = choice["grid_thw"]
        w, h = img.size
        px, py = w / wg, h / hg
        cells = []
        for r in range(hg // int(merge)):
            for c in range(wg // int(merge)):
                cells.append(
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
        patch_map = {
            "pdf": str(pdf).replace("\\", "/"),
            "page": a.page,
            "dpi": choice["dpi"],
            "pixels": [w, h],
            "grid_thw": [t, hg, wg],
            "merge_size": merge,
            "patch_size": patch,
            "tokens_per_page": choice["tokens_per_page"],
            "cells": cells,
        }
        (run_dir / "patch_map.json").write_text(
            json.dumps(patch_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        from PIL import ImageDraw

        draw = ImageDraw.Draw(img)
        for cell in cells:
            draw.rectangle(cell["bbox_pixel"], outline=(255, 0, 0), width=1)
        png = run_dir / f"page-p{a.page}-{choice['dpi']}dpi.png"
        img.save(png)

    in_range = [c for c in counts if c.get("in_expected")]
    status = "CLOSED" if in_range and patch_map else "OPEN"
    outcome = (
        f"processor {proc_class}, patch {patch}, merge {merge}: at "
        f"{choice['dpi']} dpi the page uses **{choice['tokens_per_page']} tokens** "
        f"(expected {expected_range[0]}–{expected_range[1]})"
        if in_range
        else f"no dpi yields tokens in {expected_range}: {counts}"
    )

    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Qwen3.5 visual input (V13)",
                "",
                f"- command: `python scripts/check_vision.py --pdf {pdf.name} "
                f"--page {a.page} --dpi {a.dpi}`",
                f"- commit `{new_run.git_commit(ROOT)}` | model: `{cfg.backbone.model}`",
                f"- processor: `{proc_class}` | patch_size: {patch} | merge_size: {merge} | "
                f"min_pixels: {min_px} | max_pixels: {max_px}",
                f"- page {a.page} of `{pdf.name}`",
                "",
                "| dpi | pixels | grid_thw | patches | tokens/page | within 1,280–1,792 expected |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {c.get('dpi')} | {c.get('pixels')} | {c.get('grid_thw', c.get('keys'))} | "
                f"{c.get('patches', '')} | {c.get('tokens_per_page', '')} | "
                f"{'yes' if c.get('in_expected') else c.get('status')} |"
                for c in counts
            ]
            + [
                "",
                f"- outcome: {outcome}",
                f"- patch map: `{png.name if png else 'not saved'}` "
                f"(JSON: `patch_map.json`, {len(patch_map['cells']) if patch_map else 0} cells)",
                f"- status: **{status}**",
                "",
                "Note: this count is the number of visual tokens entering the LLM sequence",
                "(patches / merge_size^2). Forward pass through the vision tower is M5-S14.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Section in the V1-V13 checks report
    v_dir = new_run.create_run("checks", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    report = v_dir / "REPORT.md"
    lines = [
        MARKER,
        "",
        "## V13 (Qwen3.5 visual input)",
        "",
        f"- command: `python scripts/check_vision.py` (CPU) | processor `{proc_class}`, "
        f"patch {patch}, merge {merge}",
        f"- page {a.page} of `{pdf.name}`: {outcome}",
        "- patch map saved under `runs/` (`patch_map.json` + PNG grid overlay)",
        f"- status: **{status}** | details: `runs/<date>-vision/REPORT.md`",
        "",
    ]
    text = report.read_text("utf-8") if report.is_file() else "# M0 Checks\n"
    text = new_run.replace_section(text, MARKER, lines)
    report.write_text(text, encoding="utf-8")

    print(outcome)
    print(f"status: {status} | report: {run_dir / 'REPORT.md'}")
    return 0 if status == "CLOSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
