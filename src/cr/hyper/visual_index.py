"""Native Visual / Chart / Diagram Index with Heron layout detection & pluggable VLM.

Addresses two critical blind spots of text-only RAG on corporate/technical PDFs:
  1. Eliminates decorative vector-primitive explosions in ``blocks.parquet`` (e.g. 700K+ tiny
     line primitives logged as ``figure`` blocks) via geometric clustering + optional
     ``docling-project/docling-layout-heron`` neural object detection (``RTDetrV2``).
  2. Makes charts, unlabeled bars, flag-only visuals, and technical schematics genuinely
     retrievable by combining:
       - Heron neural ``picture`` / ``caption`` bounding boxes
       - PyMuPDF native chart text-layer extraction (axis titles, legends, ticks, labels)
       - Pluggable VLM descriptions (offline local ``Qwen/Qwen3.5-0.8B`` VLM default, cleanly
         swappable for stronger local/API VLMs) + on-demand query-time visual crop inspection.
"""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cr.hyper.text_clean import clean_text_fast, tokenize_terms

_VISUAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS visual_units (
    visual_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    unit_id INTEGER NOT NULL,
    page INTEGER NOT NULL,
    bbox_json TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'geometric',
    confidence REAL NOT NULL DEFAULT 1.0,
    section_path TEXT NOT NULL DEFAULT '',
    caption TEXT NOT NULL DEFAULT '',
    embedded_labels TEXT NOT NULL DEFAULT '',
    vlm_description TEXT NOT NULL DEFAULT '',
    char_start INTEGER NOT NULL DEFAULT -1,
    char_end INTEGER NOT NULL DEFAULT -1
);
CREATE INDEX IF NOT EXISTS idx_vis_doc_page ON visual_units(doc_id, page);
CREATE INDEX IF NOT EXISTS idx_vis_unit ON visual_units(unit_id);

CREATE VIRTUAL TABLE IF NOT EXISTS visual_units_fts USING fts5(
    caption,
    embedded_labels,
    vlm_description,
    section_path,
    content='visual_units',
    content_rowid='visual_id',
    tokenize="unicode61 tokenchars '-_#./%'"
);
"""


@dataclass(frozen=True)
class DetectedVisualRegion:
    """One verified chart, diagram, or visual figure bounding box in PDF points."""

    page: int
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points
    source: str  # "heron" | "geometric_cluster" | "pdf_image"
    confidence: float = 1.0
    caption: str = ""
    embedded_labels: str = ""
    vlm_description: str = ""
    caption_char_start: int = -1
    caption_char_end: int = -1


class VisualBackend(Protocol):
    """Pluggable Vision-Language Model interface for offline indexing and on-demand inspection."""

    def describe_region(self, image: Any, *, context: str = "") -> str:
        """Return a structured textual summary of a cropped chart/diagram/figure."""
        ...

    def inspect_for_query(self, image: Any, query: str, *, context: str = "") -> tuple[str, float]:
        """Inspect a cropped visual region specifically for ``query``.

        Returns ``(extracted_visual_answer_or_facts, relevance_score_0_to_1)``.
        """
        ...


class NullVisualBackend:
    """Zero-GPU no-op VLM backend (relies on Heron bboxes + captions + embedded PDF labels)."""

    def describe_region(self, image: Any, *, context: str = "") -> str:
        return ""

    def inspect_for_query(self, image: Any, query: str, *, context: str = "") -> tuple[str, float]:
        return ("", 0.0)


class Qwen35LocalVLM:
    """Local offline VLM backend powered by ``Qwen/Qwen3.5-0.8B`` (``has_vision=True``).

    Honest capability note: 0.8B is lightweight and runs fully offline on a local GPU,
    providing coarse chart-type, legend, axis, and schematic descriptions; for dense
    unlabeled numerical charts, swap in a larger VLM implementing :class:`VisualBackend`.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.5-0.8B",
        *,
        device: str = "cuda",
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.local_files_only = bool(local_files_only)
        self._proc: Any = None
        self._mod: Any = None

    def _ensure_loaded(self) -> None:
        if self._mod is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dev = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
        dtype = (
            torch.bfloat16
            if (dev.startswith("cuda") and torch.cuda.is_bf16_supported())
            else (torch.float16 if dev.startswith("cuda") else torch.float32)
        )
        self._proc = AutoProcessor.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._mod = (
            AutoModelForImageTextToText.from_pretrained(
                self.model_name, dtype=dtype, local_files_only=self.local_files_only
            )
            .eval()
            .to(dev)
        )
        self._runtime_device = dev

    def _generate(self, image: Any, prompt: str, *, max_new_tokens: int = 120) -> str:
        import torch

        self._ensure_loaded()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        txt = self._proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self._proc(text=[txt], images=[image], return_tensors="pt").to(
            self._runtime_device
        )
        with torch.inference_mode():
            gen = self._mod.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        out = self._proc.batch_decode(
            gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0]
        return " ".join(out.strip().split())

    def describe_region(self, image: Any, *, context: str = "") -> str:
        ctx_hint = f" Context: {context[:160]}." if context else ""
        prompt = (
            "Describe this chart, graph, diagram, or figure precisely: state the visual type "
            "(bar/line/waterfall/pie/schematic/block diagram), title, axes, legend categories, "
            "visible numbers/percentages, flags/icons, or key structural connections." + ctx_hint
        )
        return self._generate(image, prompt, max_new_tokens=140)

    def inspect_for_query(self, image: Any, query: str, *, context: str = "") -> tuple[str, float]:
        ctx_hint = f" Caption/Context: {context[:160]}." if context else ""
        prompt = (
            f"Question: {query}{ctx_hint}\n"
            "First answer YES or NO if this image contains information that answers the question. "
            "Then concisely extract the exact visible values, labels, or relationships shown."
        )
        ans = self._generate(image, prompt, max_new_tokens=140)
        head = ans[:12].upper()
        rel = 0.85 if head.startswith("YES") else (0.15 if head.startswith("NO") else 0.50)
        return (ans, rel)


class HeronLayoutDetector:
    """Neural PDF layout detector using locally cached ``docling-project/docling-layout-heron``."""

    def __init__(
        self,
        model_name: str = "docling-project/docling-layout-heron",
        *,
        device: str = "cuda",
        threshold: float = 0.45,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.threshold = float(threshold)
        self.local_files_only = bool(local_files_only)
        self._proc: Any = None
        self._mod: Any = None

    def _ensure_loaded(self) -> None:
        if self._mod is not None:
            return
        import torch
        from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

        dev = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
        self._proc = AutoImageProcessor.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._mod = (
            RTDetrV2ForObjectDetection.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            )
            .eval()
            .to(dev)
        )
        self._runtime_device = dev

    def detect_page(
        self,
        page_image: Any,
        *,
        page_width_pt: float,
        page_height_pt: float,
        want_labels: Sequence[str] = ("picture", "caption", "table", "footnote"),
    ) -> list[dict[str, Any]]:
        """Detect layout regions and convert pixel boxes to PDF point coordinates."""
        import torch

        self._ensure_loaded()
        w_px, h_px = page_image.size
        sx = float(page_width_pt) / max(1.0, float(w_px))
        sy = float(page_height_pt) / max(1.0, float(h_px))

        with torch.inference_mode():
            inp = self._proc(images=page_image, return_tensors="pt").to(self._runtime_device)
            out = self._mod(**inp)
            res = self._proc.post_process_object_detection(
                out,
                threshold=self.threshold,
                target_sizes=torch.tensor([(h_px, w_px)], device=self._runtime_device),
            )[0]

        want = {w.lower() for w in want_labels}
        id2label = self._mod.config.id2label
        dets: list[dict[str, Any]] = []
        for score, lbl, box in zip(
            res["scores"].cpu().tolist(),
            res["labels"].cpu().tolist(),
            res["boxes"].cpu().tolist(),
            strict=False,
        ):
            name = str(id2label[int(lbl)]).lower()
            if name not in want:
                continue
            x0, y0, x1, y1 = [float(v) for v in box]
            dets.append(
                {
                    "label": name,
                    "score": float(score),
                    "bbox": (x0 * sx, y0 * sy, x1 * sx, y1 * sy),
                }
            )
        return dets


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _boxes_close_or_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float], margin: float = 12.0
) -> bool:
    return not (
        a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1]
    )


def filter_and_cluster_figure_blocks(
    figure_blocks: Sequence[dict[str, Any]],
    *,
    page_width: float = 595.0,
    page_height: float = 842.0,
    min_dim: float = 36.0,
    min_area: float = 3200.0,
    max_page_frac: float = 0.88,
    max_regions_per_page: int = 6,
) -> dict[int, list[tuple[float, float, float, float]]]:
    """Filter decorative vector primitives & cluster real figure regions per page.

    Specifically robust against pathological vector-primitive explosions (e.g., 700K+ tiny
    line-art blocks on a single PDF): drops tiny micro-primitives, running header/footer logos,
    and full-page background frames, then merges touching sub-shapes into coherent chart boxes.
    """
    by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for b in figure_blocks:
        if b.get("type") != "figure":
            continue
        pg = int(b.get("page", 0))
        x0 = max(0.0, float(b.get("x0", 0.0)))
        y0 = max(0.0, float(b.get("y0", 0.0)))
        x1 = min(page_width, float(b.get("x1", 0.0)))
        y1 = min(page_height, float(b.get("y1", 0.0)))
        if x1 <= x0 or y1 <= y0:
            continue
        by_page.setdefault(pg, []).append((x0, y0, x1, y1))

    page_area = max(1.0, page_width * page_height)
    out: dict[int, list[tuple[float, float, float, float]]] = {}

    for pg, raw_boxes in by_page.items():
        # Guard against vector-primitive explosion (>300 micro-segments on one page)
        # Keep only primitives inside the body band and merge via coarse spatial grid
        body_boxes: list[tuple[float, float, float, float]] = []
        for x0, y0, x1, y1 in raw_boxes:
            w, h = x1 - x0, y1 - y0
            area = w * h
            # Reject full-page background rects & tiny margin logos/rules
            if area > max_page_frac * page_area:
                continue
            if y1 < 48.0 or y0 > page_height - 48.0:
                continue
            if len(raw_boxes) <= 250:
                if w < 10.0 and h < 10.0:
                    continue
            else:
                # On vector-heavy pages, drop microscopic hairlines/dots (< 4pt in both dims)
                if w < 4.0 and h < 4.0:
                    continue
            body_boxes.append((x0, y0, x1, y1))

        if not body_boxes:
            continue

        # Fast spatial-grid clustering when > 200 boxes, exact union-merge otherwise
        if len(body_boxes) > 200:
            # Quantize into 24pt cells and find connected components of active cells
            cell = 24.0
            cells: dict[tuple[int, int], list[float]] = {}
            for x0, y0, x1, y1 in body_boxes:
                gx0, gy0 = int(x0 // cell), int(y0 // cell)
                gx1, gy1 = int(x1 // cell), int(y1 // cell)
                # Cap overly broad strokes
                if (gx1 - gx0) * (gy1 - gy0) > 400:
                    continue
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        bb = cells.get((gx, gy))
                        if bb is None:
                            cells[(gx, gy)] = [x0, y0, x1, y1]
                        else:
                            bb[0] = min(bb[0], x0)
                            bb[1] = min(bb[1], y0)
                            bb[2] = max(bb[2], x1)
                            bb[3] = max(bb[3], y1)

            visited: set[tuple[int, int]] = set()
            merged: list[tuple[float, float, float, float]] = []
            for key in cells:
                if key in visited:
                    continue
                stack = [key]
                visited.add(key)
                comp = list(cells[key])
                n_cells = 0
                while stack:
                    cx, cy = stack.pop()
                    n_cells += 1
                    bb = cells[(cx, cy)]
                    comp[0] = min(comp[0], bb[0])
                    comp[1] = min(comp[1], bb[1])
                    comp[2] = max(comp[2], bb[2])
                    comp[3] = max(comp[3], bb[3])
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nb = (cx + dx, cy + dy)
                            if nb in cells and nb not in visited:
                                visited.add(nb)
                                stack.append(nb)
                if n_cells >= 2:
                    merged.append((comp[0], comp[1], comp[2], comp[3]))
        else:
            merged = list(body_boxes)
            changed = True
            while changed:
                changed = False
                next_m: list[tuple[float, float, float, float]] = []
                used = [False] * len(merged)
                for i in range(len(merged)):
                    if used[i]:
                        continue
                    cur = list(merged[i])
                    used[i] = True
                    for j in range(i + 1, len(merged)):
                        if used[j]:
                            continue
                        if _boxes_close_or_overlap(
                            (cur[0], cur[1], cur[2], cur[3]), merged[j], margin=10.0
                        ):
                            cur[0] = min(cur[0], merged[j][0])
                            cur[1] = min(cur[1], merged[j][1])
                            cur[2] = max(cur[2], merged[j][2])
                            cur[3] = max(cur[3], merged[j][3])
                            used[j] = True
                            changed = True
                    next_m.append((cur[0], cur[1], cur[2], cur[3]))
                merged = next_m

        # Filter merged regions by realistic chart/figure size and reject page-filling boxes
        valid = [
            bb
            for bb in merged
            if (bb[2] - bb[0]) >= min_dim
            and (bb[3] - bb[1]) >= min_dim
            and ((bb[2] - bb[0]) * (bb[3] - bb[1])) >= min_area
            and ((bb[2] - bb[0]) * (bb[3] - bb[1])) <= max_page_frac * page_area
        ]
        # Sort by area descending and keep top non-duplicate boxes
        valid.sort(key=lambda bb: -((bb[2] - bb[0]) * (bb[3] - bb[1])))
        kept: list[tuple[float, float, float, float]] = []
        for bb in valid:
            if all(_box_iou(bb, k) < 0.65 for k in kept):
                kept.append(bb)
            if len(kept) >= max_regions_per_page:
                break
        if kept:
            out[pg] = kept
    return out


def render_pdf_region(
    pdf_path: Path | str,
    page_idx: int,
    bbox: tuple[float, float, float, float] | None = None,
    *,
    dpi: int = 150,
    pad_pt: float = 14.0,
) -> Any:
    """Render a PDF page or padded bounding box crop as a PIL RGB ``Image``."""
    import pymupdf
    from PIL import Image

    doc = pymupdf.open(str(pdf_path))
    try:
        if page_idx < 0 or page_idx >= len(doc):
            raise IndexError(f"Page {page_idx} out of bounds for {pdf_path} ({len(doc)} pages)")
        page = doc[page_idx]
        clip = None
        if bbox is not None:
            r = page.rect
            clip = pymupdf.Rect(
                max(r.x0, bbox[0] - pad_pt),
                max(r.y0, bbox[1] - pad_pt),
                min(r.x1, bbox[2] + pad_pt),
                min(r.y1, bbox[3] + pad_pt),
            )
            if clip.is_empty or clip.width < 4 or clip.height < 4:
                clip = None
        pix = page.get_pixmap(dpi=int(dpi), clip=clip)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    finally:
        doc.close()


def extract_chart_embedded_labels(
    pdf_path: Path | str,
    page_idx: int,
    bbox: tuple[float, float, float, float],
    *,
    pad_pt: float = 16.0,
) -> str:
    """Extract embedded PDF text labels inside/around a chart (axes, legends, values, pins)."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    try:
        if page_idx < 0 or page_idx >= len(doc):
            return ""
        page = doc[page_idx]
        r = page.rect
        clip = pymupdf.Rect(
            max(r.x0, bbox[0] - pad_pt),
            max(r.y0, bbox[1] - pad_pt),
            min(r.x1, bbox[2] + pad_pt),
            min(r.y1, bbox[3] + pad_pt),
        )
        words = page.get_text("words", clip=clip)
        if not words:
            return ""
        # Sort top-to-bottom (8pt band), then left-to-right
        words.sort(key=lambda w: (int(w[1] // 8), w[0]))
        txt = " ".join(str(w[4]) for w in words if str(w[4]).strip())
        return clean_text_fast(txt)[:1400]
    finally:
        doc.close()


def find_nearest_caption(
    page_blocks: Sequence[dict[str, Any]],
    raw_text: str,
    bbox: tuple[float, float, float, float],
) -> tuple[str, int, int]:
    """Find the closest caption/heading text block vertically adjacent to ``bbox``."""
    bx0, by0, bx1, by1 = bbox
    best_dist = 1e9
    best_cap = ("", -1, -1)

    for b in page_blocks:
        btype = b.get("type")
        if btype not in ("caption", "heading", "text"):
            continue
        cs, ce = int(b.get("char_start", -1)), int(b.get("char_end", -1))
        if cs < 0 or ce <= cs or ce > len(raw_text):
            continue
        x0, y0, x1, y1 = (
            float(b.get("x0", 0.0)),
            float(b.get("y0", 0.0)),
            float(b.get("x1", 0.0)),
            float(b.get("y1", 0.0)),
        )
        # Require some horizontal overlap or short text
        horiz_ov = min(bx1, x1) - max(bx0, x0)
        if horiz_ov < -60.0:
            continue
        v_dist = min(abs(by0 - y1), abs(y0 - by1))
        if v_dist > 110.0:
            continue
        txt = clean_text_fast(raw_text[cs:ce]).strip()
        if not txt or len(txt) > 360:
            continue
        # Prioritize genuine `caption` / `heading` blocks over generic prose
        prio = 0.0 if btype == "caption" else (12.0 if btype == "heading" else 35.0)
        score_d = v_dist + prio
        if score_d < best_dist:
            best_dist = score_d
            best_cap = (txt[:300], cs, ce)
    return best_cap


class VisualStore:
    """SQLite + FTS5 visual/chart/diagram index supporting hybrid search & VLM inspection."""

    def __init__(self, conn: sqlite3.Connection, *, read_only: bool = False) -> None:
        self.conn = conn
        if not read_only:
            self.conn.executescript(_VISUAL_SCHEMA_SQL)

    def add_visual_unit(
        self,
        *,
        doc_id: str,
        unit_id: int,
        page: int,
        bbox: tuple[float, float, float, float],
        source: str,
        confidence: float,
        section_path: str,
        caption: str,
        embedded_labels: str,
        vlm_description: str,
        char_start: int = -1,
        char_end: int = -1,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO visual_units(
                doc_id, unit_id, page, bbox_json, source, confidence,
                section_path, caption, embedded_labels, vlm_description,
                char_start, char_end
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                int(unit_id),
                int(page),
                json.dumps([round(float(x), 2) for x in bbox]),
                source,
                float(confidence),
                section_path,
                caption,
                embedded_labels,
                vlm_description,
                int(char_start),
                int(char_end),
            ),
        )
        vid = int(cur.lastrowid or 0)
        self.conn.execute(
            """
            INSERT INTO visual_units_fts(
                rowid, caption, embedded_labels, vlm_description, section_path
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (vid, caption, embedded_labels, vlm_description, section_path),
        )
        return vid

    def search_visuals(
        self,
        query: str,
        *,
        doc_ids: Sequence[str] | None = None,
        top_k: int = 24,
    ) -> list[dict[str, Any]]:
        toks = list(dict.fromkeys(t for t in tokenize_terms(clean_text_fast(query)) if len(t) >= 2))
        if not toks:
            return []
        fts_expr = " OR ".join(f'"{t}"' for t in toks[:32])
        where = ["visual_units_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if doc_ids:
            ph = ",".join("?" for _ in doc_ids)
            where.append(f"v.doc_id IN ({ph})")
            params.extend(doc_ids)

        sql = f"""
            SELECT v.*, -bm25(visual_units_fts, 2.2, 1.8, 1.6, 1.2) AS score
            FROM visual_units_fts
            JOIN visual_units v ON v.visual_id = visual_units_fts.rowid
            WHERE {" AND ".join(where)}
            ORDER BY score DESC
            LIMIT ?
        """
        params.append(int(top_k))
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "visual_id": int(r["visual_id"]),
                    "doc_id": str(r["doc_id"]),
                    "unit_id": int(r["unit_id"]),
                    "page": int(r["page"]),
                    "bbox": tuple(float(x) for x in json.loads(r["bbox_json"])),
                    "source": str(r["source"]),
                    "caption": str(r["caption"]),
                    "embedded_labels": str(r["embedded_labels"]),
                    "vlm_description": str(r["vlm_description"]),
                    "section_path": str(r["section_path"]),
                    "char_start": int(r["char_start"]),
                    "char_end": int(r["char_end"]),
                    "score": float(r["score"]),
                }
            )
        return out

    def get_visuals_on_pages(self, doc_id: str, pages: Sequence[int]) -> list[dict[str, Any]]:
        if not pages:
            return []
        ph = ",".join("?" for _ in pages)
        rows = self.conn.execute(
            f"SELECT * FROM visual_units WHERE doc_id = ? AND page IN ({ph})",
            [doc_id, *(int(p) for p in pages)],
        ).fetchall()
        return [
            {
                "visual_id": int(r["visual_id"]),
                "doc_id": str(r["doc_id"]),
                "unit_id": int(r["unit_id"]),
                "page": int(r["page"]),
                "bbox": tuple(float(x) for x in json.loads(r["bbox_json"])),
                "caption": str(r["caption"]),
                "embedded_labels": str(r["embedded_labels"]),
                "vlm_description": str(r["vlm_description"]),
            }
            for r in rows
        ]
