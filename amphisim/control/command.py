"""Control commands available to the simulation scheduler."""

import numpy as np
from numpy.typing import NDArray


def hold_duty(held_duty: NDArray[np.float64]) -> NDArray[np.float64]:
    """Use the externally selected fixed command for the current interval."""
    return held_duty
