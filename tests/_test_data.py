"""Shared deterministic synthetic microscopy fixtures for tests (no skimage)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.synthetic_data import make_membranes_and_nuclei_exclusive  # noqa: E402


def make_synthetic_membrane_nuclei(
    shape: tuple[int, int] = (256, 256),
    seed: int = 3,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return deterministic mutually exclusive synthetic (membrane, nuclei) channels."""
    rng = np.random.default_rng(seed)
    return make_membranes_and_nuclei_exclusive(shape=shape, rng=rng)
