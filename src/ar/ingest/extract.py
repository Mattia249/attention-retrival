"""Estrazione di testo, bbox per parola e blocchi di layout da PDF.

Fase: M0-S1-T3. Contratto: docs/01-architettura-e-repository.md §``ar.ingest`` e
docs/02-formati-dati.md §``blocks.parquet``.

Cosa produce
------------
- **testo in ordine di lettura** con i **marcatori di pagina** (``⸢pagina N⸣``): i
  marcatori stanno nel testo ma **non** dentro l'intervallo di nessun blocco;
- per ogni blocco l'intervallo **``char_start``/``char_end``** nel testo estratto del
  documento: ``text[char_start:char_end]`` e` il testo del blocco (criterio di
  accettazione di M0-S1-T3);
- **bbox per parola** con gli offset di carattere della parola;
- blocchi tipizzati (``text``, ``heading``, ``table``, ``table_row``, ``figure``,
  ``caption``, ``list_item``) dalla geometria di PyMuPDF.

Il modello di layout e` intercambiabile dietro l'interfaccia ``LayoutModel.predict(page)``
(docs/01): ``PyMuPdfLayout`` e` l'implementazione di partenza; il modello che possiedi
si aggancio qui senza toccare il resto.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ar.types import Block, BlockType

NO_CHAR = -1  # blocchi senza testo (figure): docs/02, per le figure contano pagina e bbox
# marcatore di pagina nel testo estratto: sta nel testo, MA fuori da ogni blocco
PAGE_MARKER_PREFIX = "[[pagina"
PAGE_MARKER = PAGE_MARKER_PREFIX + " {n}]]"
_WORD_SPLIT = re.compile(r"\s+")
_CAPTION_START = re.compile(
    r"^(fig\.?|figura|tab\.?|tabella|table|figure|schema|grafico)\b", re.IGNORECASE
)
_BULLET = re.compile(r"^[•‣◦∙*\-–]\s")

__all__ = [
    "Block",
    "ExtractedDoc",
    "LayoutModel",
    "PyMuPdfLayout",
    "doc_id_per_path",
    "extract_pdf",
    "extract_pages",
    "validate_extraction",
    "blocks_as_dicts",
]


class LayoutModel(Protocol):
    """Interfaccia del modello di layout (docs/01: ``LayoutModel.predict(page)``).

    Ritorna i blocchi della pagina **in ordine di lettura**, senza offset di carattere
    (li assegna :func:`extract_pdf`). ``page`` e` un oggetto ``pymupdf.Page``.
    """

    def predict(self, page) -> list[Block]: ...


@dataclass
class Word:
    """Parola con bbox e offset nel testo estratto del documento."""

    page: int
    text: str
    bbox: tuple[float, float, float, float]
    char_start: int
    char_end: int
    block_id: int
    line: int


@dataclass
class ExtractedDoc:
    """Risultato dell'estrazione di un documento."""

    doc_id: str
    path: str
    title: str
    lang: str
    n_pages: int
    text: str
    blocks: list[Block] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    page_char_start: list[int] = field(default_factory=list)
    n_tables: int = 0
    n_table_rows: int = 0
    n_figures: int = 0


# ----------------------------------------------------------------------------------
# layout di partenza: geometria PyMuPDF
# ----------------------------------------------------------------------------------


@dataclass
class _RawBlock:
    bbox: tuple[float, float, float, float]
    type: BlockType
    lines: list[list[tuple[str, tuple[float, float, float, float]]]]  # righe di parole
    size: float = 0.0
    bold: bool = False


class PyMuPdfLayout:
    """Blocchi dalla geometria: colonne, tabelle (``find_tables``), figure, titoli.

    Parameters
    ----------
    column_gap_fraction:
        larghezza minima (frazione della pagina) del vuoto verticale che separa due
        colonne; sotto questa soglia i blocchi stanno nella stessa colonna.
    heading_size_factor:
    un blocco e` ``heading`` se la dimensione mediana dei suoi span supera questa
    frazione moltiplicata la dimensione mediana della pagina.
    use_tables:
        usa ``page.find_tables()`` per i blocchi ``table``/``table_row``.
    min_table_rows:
        righe minime per considerare una tabella reale (esclude layout a griglia).
    """

    def __init__(
        self,
        *,
        column_gap_fraction: float = 0.12,
        heading_size_factor: float = 1.15,
        use_tables: bool = True,
        min_table_rows: int = 2,
        table_row_sep: str = " | ",
        pagine_senza_tabelle: Iterable[int] = (),
        sentinella: str | Path | None = None,
    ) -> None:
        self.column_gap_fraction = column_gap_fraction
        self.heading_size_factor = heading_size_factor
        self.use_tables = use_tables
        self.min_table_rows = min_table_rows
        self.table_row_sep = table_row_sep
        # pagine (da 0) su cui ``find_tables`` manda in crash MuPDF (violazione di accesso nativa,
        # non catturabile): si estrae il resto della pagina senza tabelle
        self.pagine_senza_tabelle = frozenset(pagine_senza_tabelle)
        # file in cui si scrive la pagina prima di ``find_tables``: dopo un crash dice dov'era
        self.sentinella = Path(sentinella) if sentinella else None

    # ------------------------------------------------------------------ pubblica

    def predict(self, page) -> list[Block]:
        """Blocchi della pagina in ordine di lettura, senza offset di carattere."""
        raws = self._blocchi_di_testo(page)
        figure = self._figure(page)
        tabelle = self._tabelle_protette(page) if self.use_tables else []

        occupied = [t.bbox for t in tabelle] + [f.bbox for f in figure]
        raws = [r for r in raws if not self._coperto(r.bbox, occupied)]

        ordinati = self._ordine_di_lettura(raws, page)
        blocchi: list[Block] = []
        for raw in ordinati:
            blocchi.append(
                Block(
                    block_id=0,
                    doc_id="",
                    page=page.number,
                    bbox=raw.bbox,
                    type=raw.type,
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                )
            )
        # tabelle e figure vanno inserite nell'ordine verticale della pagina
        for tab in tabelle:
            blocchi.extend(tab.blocks)
        blocchi.extend(figure)
        blocchi.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        return blocchi

    # ------------------------------------------------------------------ interni

    def _blocchi_di_testo(self, page) -> list[_RawBlock]:
        """Raggruppa le parole di PyMuPDF nei blocchi, con tipo e dimensione dei span."""
        parole = page.get_text("words")  # x0,y0,x1,y1,word,block_no,line_no,word_no,dir
        if not parole:
            return []
        by_block: dict[int, dict[int, list]] = {}
        for w in parole:
            x0, y0, x1, y1, testo, blk, linea = w[0], w[1], w[2], w[3], w[4], w[5], w[6]
            by_block.setdefault(blk, {}).setdefault(linea, []).append(
                (testo, (x0, y0, x1, y1))
            )

        size_per_blocco = self._dimensione_span(page)
        mediana = _mediana(sorted(size_per_blocco.values())) if size_per_blocco else 0.0

        raws: list[_RawBlock] = []
        for blk, righe in by_block.items():
            righe_ord = []
            for linea in sorted(righe):
                parole_linea = sorted(righe[linea], key=lambda p: (p[1][0], p[1][1]))
                righe_ord.append([(p[0], p[1]) for p in parole_linea])
            bbox = _unione([p[1] for r in righe_ord for p in r])
            testo = "\n".join(" ".join(p[0] for p in r) for r in righe_ord)
            size = size_per_blocco.get(blk, mediana)
            tipo: BlockType = "text"
            if mediana and size >= mediana * self.heading_size_factor:
                tipo = "heading"
            if _CAPTION_START.match(testo.strip()):
                tipo = "caption"
            elif _BULLET.match(testo.strip()):
                tipo = "list_item"
            raws.append(_RawBlock(bbox=bbox, type=tipo, lines=righe_ord, size=size))
        return raws

    @staticmethod
    def _dimensione_span(page) -> dict[int, float]:
        """Dimensione mediana dei caratteri per blocco (dalla struttura "dict")."""
        diz = page.get_text("dict")
        out: dict[int, float] = {}
        for i, b in enumerate(diz.get("blocks", [])):
            if b.get("type") != 0:
                continue
            dimensioni = [
                span.get("size", 0.0)
                for line in b.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ]
            if dimensioni:
                out[i] = _mediana(sorted(dimensioni))
        return out

    def _tabelle_protette(self, page) -> list:
        """``_tabelle`` salvo le pagine note per far cadere MuPDF; annota la pagina in corso."""
        if page.number in self.pagine_senza_tabelle:
            return []
        if self.sentinella is not None:
            self.sentinella.write_text(str(page.number), encoding="utf-8")
        return self._tabelle(page)

    def _tabelle(self, page) -> list:
        """Blocchi ``table`` + ``table_row`` dalle tabelle trovate da PyMuPDF."""
        import pymupdf  # noqa: F401  (serve per i tipi di ritorno di find_tables)

        class _Tab:
            def __init__(self, bbox, blocks):
                self.bbox = bbox
                self.blocks = blocks

        out = []
        for tab in page.find_tables().tables:
            righe = list(tab.rows)
            if len(righe) < self.min_table_rows:
                continue
            blocchi = [
                Block(
                    block_id=0,
                    doc_id="",
                    page=page.number,
                    bbox=tuple(tab.bbox),
                    type="table",
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                )
            ]
            for row in righe:
                celle = [c for c in (row.cells or []) if c]
                if not celle:
                    continue
                bbox_riga = row.bbox if row.bbox else tab.bbox
                blocchi.append(
                    Block(
                        block_id=0,
                        doc_id="",
                        page=page.number,
                        bbox=tuple(bbox_riga),
                        type="table_row",
                        char_start=NO_CHAR,
                        char_end=NO_CHAR,
                    )
                )
            out.append(_Tab(tuple(tab.bbox), blocchi))
        return out

    @staticmethod
    def _figure(page) -> list[Block]:
        """Blocchi ``figure`` dalle immagini della pagina (bbox, nessun testo)."""
        out = []
        for info in page.get_image_info(xrefs=True):
            bbox = info.get("bbox")
            if not bbox:
                continue
            out.append(
                Block(
                    block_id=0,
                    doc_id="",
                    page=page.number,
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    type="figure",
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                )
            )
        return out

    def _coperto(self, bbox, occupied: Sequence[tuple]) -> bool:
        """True se il blocco e` dentro una tabella o una figura (testo duplicato)."""
        for reg in occupied:
            inter = _area_intersezione(bbox, reg)
            if inter >= 0.5 * _area(bbox):
                return True
        return False

    def _ordine_di_lettura(self, raws: list[_RawBlock], page) -> list[_RawBlock]:
        """Colonne per vuoto verticale, poi alto->basso; le colonne in ordine di x.

        Un blocco appartiene alla prima colonna il cui bordo destro (piu` il vuoto
        minimo) raggiunge il suo bordo sinistro; altrimenti apre una colonna nuova.
        """
        if not raws:
            return []
        vuoto = self.column_gap_fraction * page.rect.width
        colonne: list[list[_RawBlock]] = []
        for raw in sorted(raws, key=lambda r: (r.bbox[0], r.bbox[1])):
            for col in colonne:
                x1_col = max(b.bbox[2] for b in col)
                if raw.bbox[0] <= x1_col + vuoto:
                    col.append(raw)
                    break
            else:
                colonne.append([raw])
        colonne.sort(key=lambda col: min(b.bbox[0] for b in col))
        out: list[_RawBlock] = []
        for col in colonne:
            out.extend(sorted(col, key=lambda b: (b.bbox[1], b.bbox[0])))
        return out


# ----------------------------------------------------------------------------------
# estrazione
# ----------------------------------------------------------------------------------


def doc_id_per_path(path: str | Path) -> str:
    """``doc_id`` = SHA-256 dei byte del PDF, primi 16 caratteri (docs/02)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def extract_pdf(
    path: str | Path,
    layout_model: LayoutModel | None = None,
    *,
    lang: str = "it",
    title: str | None = None,
    page_marker: str = PAGE_MARKER,
) -> ExtractedDoc:
    """Estrae testo in ordine di lettura, blocchi tipizzati e bbox per parola.

    Gli offset sono **nel testo estratto di questo documento**: il set di valutazione
    ci si appoggia (docs/02 §Set di valutazione).
    """
    import pymupdf

    path = Path(path)
    layout = layout_model or PyMuPdfLayout()
    doc = pymupdf.open(path)
    estratto = ExtractedDoc(
        doc_id=doc_id_per_path(path),
        path=str(path).replace("\\", "/"),
        title=title or (doc.metadata.get("title") or path.stem),
        lang=lang,
        n_pages=doc.page_count,
        text="",
    )

    testo: list[str] = []
    pos = 0
    blocchi: list[Block] = []
    parole: list[Word] = []
    bid = 0
    for page in doc:
        marker = page_marker.format(n=page.number) + "\n"
        testo.append(marker)
        pos += len(marker)
        estratto.page_char_start.append(pos)

        for blocco in layout.predict(page):
            if blocco.type in ("table", "figure"):
                # tabella e figura: contano pagina e bbox; le righe della tabella
                # (type table_row) portano il testo, con la bbox della riga (docs/02)
                blocchi.append(dataclasses.replace(blocco, block_id=bid, doc_id=estratto.doc_id))
                bid += 1
                continue

            parole_del_blocco = _parole_nella(page, blocco.bbox)
            if not parole_del_blocco:
                continue

            righe = _raggruppa_per_riga(parole_del_blocco)
            for w in (w for r in righe for w in r):
                w.block_id = bid

            inizio = pos
            for i, riga in enumerate(righe):
                if i:
                    testo.append("\n")
                    pos += 1
                for j, w in enumerate(riga):
                    if j:
                        testo.append(" ")
                        pos += 1
                    w.char_start = pos
                    w.char_end = pos + len(w.text)
                    testo.append(w.text)
                    pos += len(w.text)
                    parole.append(w)
            fine = pos
            blocchi.append(
                dataclasses.replace(
                    blocco, block_id=bid, doc_id=estratto.doc_id, char_start=inizio, char_end=fine
                )
            )
            bid += 1
            testo.append("\n")
            pos += 1

    doc.close()
    estratto.blocks = blocchi
    estratto.words = parole
    estratto.text = "".join(testo)
    estratto.n_tables = sum(1 for b in blocchi if b.type == "table")
    estratto.n_table_rows = sum(1 for b in blocchi if b.type == "table_row")
    estratto.n_figures = sum(1 for b in blocchi if b.type == "figure")
    return estratto


def extract_pages(path: str | Path, layout_model: LayoutModel | None = None) -> list[str]:
    """Testo di ogni pagina, in ordine di lettura (per l'annotatore e i controlli)."""
    estratto = extract_pdf(path, layout_model)
    pagine = [""] * estratto.n_pages
    for i, start in enumerate(estratto.page_char_start):
        end = (
            estratto.page_char_start[i + 1]
            if i + 1 < len(estratto.page_char_start)
            else len(estratto.text)
        )
        pagine[i] = estratto.text[start:end]
    return pagine


def _parole_nella(page, bbox) -> list[Word]:
    """Parole della pagina il cui centro sta dentro ``bbox``, in ordine di lettura."""
    x0, y0, x1, y1 = bbox
    out: list[Word] = []
    for w in page.get_text("words"):
        wx0, wy0, wx1, wy1, testo = w[0], w[1], w[2], w[3], w[4]
        cx, cy = (wx0 + wx1) / 2, (wy0 + wy1) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1 and testo.strip():
            out.append(
                Word(
                    page=page.number,
                    text=testo.strip(),
                    bbox=(float(wx0), float(wy0), float(wx1), float(wy1)),
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                    block_id=-1,
                    line=int(w[6]),
                )
            )
    return out


def _raggruppa_per_riga(parole: Iterable[Word]) -> list[list[Word]]:
    """Righe di parole:.cluster per y del centro, poi ordine x (x1 della riga per y)."""
    elenco = list(parole)
    if not elenco:
        return []
    elenco.sort(key=lambda w: ((w.bbox[1] + w.bbox[3]) / 2, w.bbox[0]))
    righe: list[list[Word]] = []
    altezze = sorted((w.bbox[3] - w.bbox[1]) for w in elenco)
    soglia = max(1.0, _mediana(altezze) * 0.6)
    for w in elenco:
        y = (w.bbox[1] + w.bbox[3]) / 2
        if righe and abs(y - (righe[-1][0].bbox[1] + righe[-1][0].bbox[3]) / 2) <= soglia:
            righe[-1].append(w)
        else:
            righe.append([w])
    for r in righe:
        r.sort(key=lambda w: w.bbox[0])
    return righe


# ----------------------------------------------------------------------------------
# validazione e serializzazione
# ----------------------------------------------------------------------------------

# colonne di blocks.parquet (docs/02 §blocks.parquet)
BLOCK_COLUMNS = (
    "block_id",
    "doc_id",
    "page",
    "x0",
    "y0",
    "x1",
    "y1",
    "type",
    "char_start",
    "char_end",
    "token_start",
    "token_end",
)
WORD_COLUMNS = (
    "doc_id",
    "page",
    "block_id",
    "line",
    "x0",
    "y0",
    "x1",
    "y1",
    "text",
    "char_start",
    "char_end",
)


def blocks_as_dicts(doc: ExtractedDoc) -> list[dict]:
    """Righe di ``blocks.parquet``: i campi del dataclass ``Block`` in colonne piatte."""
    return [
        {
            "block_id": b.block_id,
            "doc_id": b.doc_id,
            "page": b.page,
            "x0": b.bbox[0],
            "y0": b.bbox[1],
            "x1": b.bbox[2],
            "y1": b.bbox[3],
            "type": b.type,
            "char_start": b.char_start,
            "char_end": b.char_end,
            "token_start": b.token_start,
            "token_end": b.token_end,
        }
        for b in doc.blocks
    ]


def words_as_dicts(doc: ExtractedDoc) -> list[dict]:
    return [
        {
            "doc_id": w.doc_id if hasattr(w, "doc_id") else doc.doc_id,
            "page": w.page,
            "block_id": w.block_id,
            "line": w.line,
            "x0": w.bbox[0],
            "y0": w.bbox[1],
            "x1": w.bbox[2],
            "y1": w.bbox[3],
            "text": w.text,
            "char_start": w.char_start,
            "char_end": w.char_end,
        }
        for w in doc.words
    ]


def validate_extraction(doc: ExtractedDoc) -> dict:
    """Controlli di accettazione di M0-S1-T3, con i numeri del caso.

    - ogni blocco di testo: ``text[char_start:char_end]`` non vuoto e senza salti di
      pagina dentro (un blocco non attraversa due pagine);
    - gli intervalli sono ordinati e **non sovrapposti**;
    - copertura: frazione di testo coperta dai blocchi (i marcatori di pagina e i
      separatori tra blocchi restano fuori, per contratto).
    """
    per_pagina = _testo_per_pagina(doc)
    problemi: list[str] = []
    testo_blocchi = 0
    precedenti: list[tuple[int, int]] = []
    per_tipo: dict[str, int] = {}
    for b in doc.blocks:
        per_tipo[b.type] = per_tipo.get(b.type, 0) + 1
        if b.type in ("figure", "table"):
            continue
        if not (0 <= b.char_start < b.char_end <= len(doc.text)):
            problemi.append(
                f"blocco {b.block_id}: intervallo {b.char_start}..{b.char_end} fuori dal testo"
            )
            continue
        slice_text = doc.text[b.char_start : b.char_end]
        if not slice_text.strip():
            problemi.append(f"blocco {b.block_id}: intervallo vuoto")
        if PAGE_MARKER_PREFIX in slice_text:
            problemi.append(f"blocco {b.block_id}: attraversa un marcatore di pagina")
        if b.page not in per_pagina:
            problemi.append(f"blocco {b.block_id}: pagina {b.page} inesistente")
        elif not _contenuto_nella_pagina(b, per_pagina):
            problemi.append(f"blocco {b.block_id}: testo fuori dalla sua pagina")
        precedenti.append((b.char_start, b.char_end))
        testo_blocchi += b.char_end - b.char_start

    precedenti.sort()
    sovrapposti = sum(
        1 for (_a0, a1), (b0, _b1) in zip(precedenti, precedenti[1:], strict=False) if b0 < a1
    )
    n_testo = sum(1 for b in doc.blocks if b.type not in ("figure", "table"))
    return {
        "doc_id": doc.doc_id,
        "pagine": doc.n_pages,
        "blocchi": len(doc.blocks),
        "blocchi_di_testo": n_testo,
        "per_tipo": per_tipo,
        "parole": len(doc.words),
        "caratteri": len(doc.text),
        "marcatori_pagina": doc.text.count(PAGE_MARKER_PREFIX),
        "tabelle": doc.n_tables,
        "righe_tabella": doc.n_table_rows,
        "figure": doc.n_figures,
        "copertura_text": round(testo_blocchi / max(1, len(doc.text)), 4),
        "intervalli_sovrapposti": sovrapposti,
        "problemi": problemi,
        "valido": not problemi and sovrapposti == 0,
    }


def _testo_per_pagina(doc: ExtractedDoc) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    for i, start in enumerate(doc.page_char_start):
        end = (
            doc.page_char_start[i + 1]
            if i + 1 < len(doc.page_char_start)
            else len(doc.text)
        )
        out[i] = (start, end)
    return out


def _contenuto_nella_pagina(blocco: Block, per_pagina: dict[int, tuple[int, int]]) -> bool:
    start, end = per_pagina[blocco.page]
    return start <= blocco.char_start and blocco.char_end <= end


# ----------------------------------------------------------------------------------
# utilita geometriche
# ----------------------------------------------------------------------------------


def _area(bbox) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _area_intersezione(a, b) -> float:
    x0, x1 = max(a[0], b[0]), min(a[2], b[2])
    y0, y1 = max(a[1], b[1]), min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _unione(bboxes: Sequence[tuple]) -> tuple[float, float, float, float]:
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def _mediana(valori: list[float]) -> float:
    if not valori:
        return 0.0
    n = len(valori)
    return float(valori[n // 2] if n % 2 else (valori[n // 2 - 1] + valori[n // 2]) / 2)
