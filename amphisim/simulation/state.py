"""Committed numerical state owned by a single simulation run."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from amphisim.core.types import BodyState


@dataclass(frozen=True, slots=True, eq=False)
class RunState:
    body: BodyState
    shaft_speed_radps: NDArray[np.float64]
    duty: NDArray[np.float64]
    wet_reference_valid: NDArray[np.bool_]
    step: int = 0
