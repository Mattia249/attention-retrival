"""Top-k equivalence with exhaustive NMS, including ties at the cutoff."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cr.search.peaks import peak_windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dump_candidates import select_radius_windows  # noqa: E402


@pytest.mark.parametrize("radius", [1, 2, 7, 48])
@pytest.mark.parametrize("max_windows", [0, 1, 3, 20, 200])
def test_peaks_equivalent(radius, max_windows):
    rng = np.random.default_rng(20261128)
    bounds = np.array([0, 2, 2, 29, 125, 135, 150])
    for x in (np.ones(150), rng.choice([0, 1, 2, -np.inf], 150), rng.normal(size=150)):
        scores = torch.tensor(x, dtype=torch.float32)
        assert peak_windows(scores, bounds, 96, radius, max_windows) == select_radius_windows(
            scores, bounds, 96, radius, max_windows
        )
