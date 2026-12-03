"""Selection and rendering of pages containing tables and figures.

Phase: M5-S14-T1.
Contract: docs/01-architecture-and-repository.md#cringest
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def select_pages(doc_id, blocks, *, max_pages: int = 30) -> list[int]:
    """Pages to render: only those containing complex tables or figures."""
    raise NI("M5-S14-T1")


def render_pages(path, pages: list[int], *, dpi: int = 100) -> list[bytes]:
    """PNG render of selected pages."""
    raise NI("M5-S14-T1")
