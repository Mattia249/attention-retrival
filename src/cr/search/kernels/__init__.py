"""Fused Stage-1 kernels (Triton).

Phase: M4-S12-T1. Written only after the PyTorch reference in
``cr.search.stage1`` has been measured (quality rule in docs/01).
"""

from __future__ import annotations
