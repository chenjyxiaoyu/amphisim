"""Background still-water surface and fluid samples."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class SurfaceSample:
    eta_m: NDArray[np.float64]
    slope: NDArray[np.float64]
    eta_rate_mps: NDArray[np.float64]
    velocity_W: NDArray[np.float64]
    acceleration_W: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class StillWater:
    height_m: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.height_m):
            raise ValueError("still-water height must be finite")

    def sample(self, points_W: ArrayLike, time_s: float) -> SurfaceSample:
        points = np.asarray(points_W, dtype=np.float64)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all() or not np.isfinite(time_s):
            raise ValueError("water sampling requires finite points ending in XYZ and a finite time")
        shape = points.shape[:-1]
        return SurfaceSample(np.full(shape, self.height_m), np.zeros((*shape, 2)),
                             np.zeros(shape), np.zeros(points.shape), np.zeros(points.shape))
