"""Right-handed frames with world Z up and body-to-world quaternions in wxyz order."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def unit_quaternion(quaternion_wxyz: ArrayLike) -> NDArray[np.float64]:
    """Validate and normalize a wxyz attitude quaternion."""
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("attitude quaternion must have four wxyz components")
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("attitude quaternion must have a finite nonzero norm")
    return quaternion / norm


def rotation_WB(quaternion_wxyz: ArrayLike) -> NDArray[np.float64]:
    """Return the active body-to-world rotation."""
    w, x, y, z = unit_quaternion(quaternion_wxyz)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


def quaternion_from_zyx(roll_rad: float, pitch_rad: float, yaw_rad: float) -> NDArray[np.float64]:
    """Construct the active body-to-world wxyz attitude from ZYX Euler angles."""
    half = 0.5 * np.array([roll_rad, pitch_rad, yaw_rad])
    cr, cp, cy = np.cos(half)
    sr, sp, sy = np.sin(half)
    return unit_quaternion([
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    ])
