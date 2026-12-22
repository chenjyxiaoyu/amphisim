"""Baseline three-layer water samples with explicit provenance."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from amphisim.environment.water_surface import StillWater, SurfaceSample


@dataclass(frozen=True, slots=True)
class SurfaceBatch:
    background: SurfaceSample
    detection: SurfaceSample
    local: SurfaceSample
    source: tuple[str, str, str]

    def clearances(self, points_W: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.asarray(points_W)[..., 2]
        return (z - self.background.eta_m, z - self.detection.eta_m, z - self.local.eta_m)


def sample(surface: StillWater, points_W: ArrayLike, time_s: float) -> SurfaceBatch:
    """With no disturbance, use the same static solution for all three layers."""
    background = surface.sample(points_W, time_s)
    return SurfaceBatch(background, background, background, ("still", "background", "detection"))
