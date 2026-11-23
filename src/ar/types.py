"""Tipi condivisi tra i moduli.

Contratto: docs/01-architettura-e-repository.md §"Tipi condivisi (`ar/types.py`)".
Se un campo cambia, si cambia prima quel file e solo dopo questo.

Convenzioni:
- gli intervalli di token sono GLOBALI nell'indice (offset dello shard + posizione
  locale) e SEMAPERTI: ``[token_start, token_end)``;
- il set di valutazione usa intervalli di CARATTERI, indipendenti dal tokenizer;
  la conversione avviene in :mod:`ar.eval.metrics`;
- ``pages`` e ``bboxes`` dei risultati derivano dai blocchi di layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:  # pragma: no cover - solo per gli annotations
    import torch

BlockType = Literal["text", "heading", "table_row", "table", "figure", "caption", "list_item"]

BlockSource = Literal["stage1", "bm25", "fused", "stage15", "stage2"]
Split = Literal["train", "dev", "test"]
QuestionType = Literal["puntuale", "multihop", "tabella", "figura"]

NO_BLOCK = 0xFFFFFFFF  # nessun blocco (docs/02 §flags.bin)


@dataclass(frozen=True)
class Block:
    """Blocco di layout: paragrafo, riga di tabella, didascalia, figura."""

    block_id: int  # globale nell'indice
    doc_id: str
    page: int  # 0-based
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in punti PDF
    type: BlockType
    char_start: int  # nel testo estratto del documento
    char_end: int
    token_start: int = -1  # globale, riempito dopo la tokenizzazione
    token_end: int = -1

    def __post_init__(self) -> None:
        if self.char_end < self.char_start:
            raise ValueError(f"span di caratteri inverso: {self.char_start}..{self.char_end}")
        x0, y0, x1, y1 = self.bbox
        if x1 < x0 or y1 < y0:
            raise ValueError(f"bbox degenere: {self.bbox}")


@dataclass(frozen=True)
class Window:
    """Finestra di token candidati (~96 token attorno a un picco dello stadio 1)."""

    doc_id: str
    token_start: int  # globale, inclusivo
    token_end: int  # globale, esclusivo
    score: float
    source: BlockSource
    hop: int = 1

    def __post_init__(self) -> None:
        if self.token_end < self.token_start:
            raise ValueError(f"intervallo di token inverso: {self.token_start}..{self.token_end}")

    @property
    def n_tokens(self) -> int:
        return self.token_end - self.token_start


@dataclass(frozen=True)
class Result:
    """Unità restituita al generatore a valle; è ciò che consuma il budget di token."""

    doc_id: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    pages: tuple[int, ...]
    bboxes: tuple[tuple[float, float, float, float], ...]
    text: str
    score: float
    rank: int


@dataclass
class QueryEncoding:
    """Vettori di query prodotti dalla domanda (o da domanda + span negli hop)."""

    q: torch.Tensor  # [n_vec, H_I, d_I] fp16
    w: torch.Tensor  # [n_vec, H_I] fp16
    n_question_tokens: int  # i primi n vettori sono della domanda (cache nel multi-hop)


# --- Tipi richiesti dalle firme di docs/01, non ancora elencati lì ------------------
# Nati dalle firme dei moduli (teacher, eval, index). Aggiungere qui e documentare
# in docs/01 nello stesso commit (regola 3 della "Definizione di fatto").


@dataclass(frozen=True)
class GoldSpan:
    """Span di riferimento nel set di valutazione: coordinate in CARATTERI."""

    doc_id: str
    char_start: int | None = None
    char_end: int | None = None
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    hop: int = 1


@dataclass(frozen=True)
class EvalQuestion:
    """Una riga di ``data/eval/real.jsonl`` o ``data/eval/dev_synth.jsonl`` (docs/02)."""

    qid: str
    type: QuestionType
    question: str
    gold: tuple[GoldSpan, ...]
    split: Split
    lang: str = "it"
    source: str = "manuale"
    annotator: str = ""
    created_at: str = ""
    notes: str = ""


@dataclass(frozen=True)
class QRExample:
    """Esempio per la ricerca delle QRHead (T0, M1-S4-T3)."""

    doc_id: str
    question: str
    context_ids: torch.Tensor  # [T] token del contesto
    query_ids: torch.Tensor  # [n_q] token della domanda
    answer_spans: tuple[tuple[int, int], ...]  # posizioni nel contesto, semiaperte


@dataclass(frozen=True)
class TrainExample:
    """Esempio di training dell'indexer (M3)."""

    example_id: str
    doc_id: str
    question: str
    input_ids: torch.Tensor  # [T] contesto + domanda
    query_start: int  # posizione del primo token della domanda
    answer_spans: tuple[tuple[int, int], ...]
    context_len_class: Literal["short", "medium", "long"] = "short"


@dataclass(frozen=True)
class TeacherLabel:
    """Etichetta del teacher: top-512 + massa residua (docs/02 §Etichette del teacher)."""

    example_id: str
    doc_id: str
    question: str
    context_tokens: int
    doc_token_start: int
    heads: tuple[tuple[int, int], ...]  # (layer, head)
    topk_idx: tuple[int, ...]
    topk_p: tuple[float, ...]
    residual_mass: float
    calibrated_mass: float
    mixed: bool
    kept: bool
    answer_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class DocMeta:
    """Riga di ``docs.parquet`` (docs/02)."""

    doc_id: str
    path: str
    title: str
    lang: str
    n_pages: int
    token_start: int
    token_end: int
    shard: int
    split: Split
    ingested_at: str
    deleted: bool = False


@dataclass(frozen=True)
class ShardInfo:
    """Contenuto di ``shard.json``: offset globale, numero di token, hash dei file."""

    name: str
    offset: int
    n_tokens: int
    file_sha256: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Manifest:
    """``manifest.json`` dell'indice (docs/02)."""

    index_version: str
    created_at: str
    backbone: dict
    indexer: dict
    quant: dict
    exclude: tuple[str, ...]
    sequence: dict
    vision: dict
    stats: dict
    shards: tuple[str, ...]


@dataclass(frozen=True)
class PrefixCache:
    """KV dei layer di attenzione piena + stato dei layer DeltaNet, per riuso (M1)."""

    doc_id: str
    n_tokens: int
    payload: torch.Tensor = field(repr=False, default=None)  # type: ignore[assignment]


@dataclass(frozen=True)
class BootstrapResult:
    """Esito del bootstrap appaiato (docs/04 §Confronto tra due sistemi)."""

    mean: float
    lo: float
    hi: float
    n: int = 10_000
    seed: int = 0

    @property
    def width(self) -> float:
        return self.hi - self.lo


Verdict = Literal["batte", "perde", "pareggio", "inconclusivo"]
