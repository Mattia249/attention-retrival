"""Equivalenza del top-k con NMS esaustiva, anche con parità al cutoff."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ar.search.picchi import finestre_picchi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dump_candidati import scegli_finestre_raggio  # noqa: E402


@pytest.mark.parametrize("raggio", [1, 2, 7, 48])
@pytest.mark.parametrize("massimo", [0, 1, 3, 20, 200])
def test_picchi_equivalenti(raggio, massimo):
    rng = np.random.default_rng(20261128)
    limiti = np.array([0, 2, 2, 29, 125, 135, 150])
    for x in (np.ones(150), rng.choice([0, 1, 2, -np.inf], 150), rng.normal(size=150)):
        scores = torch.tensor(x, dtype=torch.float32)
        assert finestre_picchi(scores, limiti, 96, raggio, massimo) == scegli_finestre_raggio(
            scores, limiti, 96, raggio, massimo
        )
