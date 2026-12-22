"""Observation channels for deterministic ideal-air operation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from amphisim.core.types import BodyState


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    body: BodyState
    shaft_speed_radps: NDArray[np.float64]


def sample_ideal(body: BodyState, shaft_speed_radps: NDArray[np.float64]) -> Observation:
    """Observe the committed pose and actual shaft speeds at the current sample."""
    return Observation(body, shaft_speed_radps)
