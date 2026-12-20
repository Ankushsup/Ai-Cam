"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def blank_frame() -> np.ndarray:
    """640x360 dark BGR test frame."""
    return np.zeros((360, 640, 3), dtype=np.uint8)


@pytest.fixture
def person_frame() -> np.ndarray:
    """640x360 BGR frame with a bright high-contrast moving rectangle."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[80:280, 240:360] = (230, 230, 230)
    return frame
