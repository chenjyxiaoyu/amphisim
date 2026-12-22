"""Geometry-based mixing for the dry-air PID."""

import numpy as np

from amphisim.core.types import constant_array
from amphisim.vehicle.definition import Geometry, ShaftLayout


def x_pid_mixer(geometry: Geometry, layout: ShaftLayout) -> np.ndarray:
    arms = geometry.hub_arm_B
    if not np.allclose(layout.axis_B, [0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError("air PID requires parallel upward thrust axes")
    matrix = np.vstack((np.ones(4), arms[:, 1], -arms[:, 0], -0.018 * np.asarray(layout.spin)))
    try:
        return constant_array(np.linalg.solve(matrix, np.eye(4)))
    except np.linalg.LinAlgError as error:
        raise ValueError("air PID requires independent thrust and moment axes") from error
