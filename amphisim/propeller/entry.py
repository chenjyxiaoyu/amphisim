"""Hub wetting and entry density targets."""

import numpy as np
from numpy.typing import ArrayLike


def wet_fraction(clearance_m: ArrayLike, band_m: float) -> np.ndarray:
    h = np.asarray(clearance_m, dtype=float)
    if not np.isfinite(band_m) or band_m <= 0 or not np.isfinite(h).all():
        raise ValueError("invalid hub wetting input")
    return np.clip((band_m - h) / (2 * band_m), 0, 1)


def density_target(clearance_m: ArrayLike, radius_m: float, band_m: float,
                   air_density: float, water_density: float) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(clearance_m, dtype=float)
    if not np.isfinite([radius_m, air_density, water_density]).all() or radius_m <= 0 or not 0 < air_density < water_density:
        raise ValueError("invalid entry density or radius")
    f = wet_fraction(h, band_m)
    depth = np.maximum(-h / radius_m, 0)
    beta = np.interp(depth, [0, .2, .8, 1.2, 1.8, 2.4, 3], [.1, .12, .30, .45, .65, .82, .93])
    beta += np.maximum(depth - 3, 0) * (.93 - .82) / .6
    wet_density = np.clip(water_density * beta, air_density, water_density)
    return f * (wet_density - air_density) / (water_density - air_density), depth > 2.981
