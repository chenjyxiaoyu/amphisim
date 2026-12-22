"""Numerical state shared between geometry and rigid-body dynamics."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True, eq=False)
class BodyState:
    """Dry COM position and velocity in W, attitude B to W, angular velocity in B."""

    position_W: ArrayLike
    velocity_W: ArrayLike
    quaternion_wxyz: ArrayLike
    angular_velocity_B: ArrayLike


def constant_array(values: ArrayLike) -> NDArray[np.float64]:
    """Copy values to an array backed by immutable bytes."""
    array = np.asarray(values, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
