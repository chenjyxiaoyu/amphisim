"""Right-handed frames with world Z up and body-to-world quaternions in wxyz order."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def rotation_WB(quaternion_wxyz: ArrayLike) -> NDArray[np.float64]:
    """Return the active body-to-world rotation, correcting quaternion norm drift."""
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("attitude quaternion must have four wxyz components")
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("attitude quaternion must have a finite nonzero norm")
    w, x, y, z = quaternion / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])
