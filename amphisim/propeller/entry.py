"""Hub wetting and entry density targets."""


from dataclasses import dataclass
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




@dataclass(frozen=True, slots=True)
class VentilationParams:
    atmospheric_pressure_Pa: float = 101325.0
    vapor_pressure_Pa: float = 2330.0
    sigma_critical: float = 1.0
    ventilation: str = "typical"
    cavitation: bool = True

    def __post_init__(self):
        if (not np.isfinite([self.atmospheric_pressure_Pa, self.vapor_pressure_Pa, self.sigma_critical]).all()
            or not 0 <= self.vapor_pressure_Pa < self.atmospheric_pressure_Pa or self.sigma_critical <= 0
            or self.ventilation not in {"off", "full", "typical"}):
            raise ValueError("invalid cavitation pressure, critical number or ventilation mode")


@dataclass(frozen=True, slots=True)
class Cavitation:
    sigma: np.ndarray
    valid: np.ndarray
    factor: np.ndarray


def cavitation_diagnostic(params: VentilationParams, clearance_m: ArrayLike, rpm: ArrayLike,
                          wet: ArrayLike, *, radius_m: float, gravity_mps2: float,
                          water_density: float) -> Cavitation:
    h, speed, wet = np.broadcast_arrays(*[
        np.asarray(value, dtype=float) for value in (clearance_m, rpm, wet)
    ])
    if (not np.isfinite([radius_m, gravity_mps2, water_density]).all()
        or min(radius_m, gravity_mps2, water_density) <= 0 or not np.isfinite([h, speed, wet]).all()
        or np.any(speed < 0) or np.any((wet < 0) | (wet > 1))):
        raise ValueError("invalid cavitation sample")
    valid = (wet > 0) & (speed > 0)
    pressure = params.atmospheric_pressure_Pa - params.vapor_pressure_Pa + water_density * gravity_mps2 * np.maximum(-h, 0)
    dynamic = 0.5 * water_density * (0.75 * (speed * np.pi / 30) * radius_m)**2
    sigma = np.divide(pressure, dynamic + np.finfo(float).eps, where=valid, out=np.zeros(h.shape))
    ratio = np.clip(sigma / params.sigma_critical, 0.005, 1.0)
    factor = np.where(valid & params.cavitation, ratio**1.5, 1.0)
    return Cavitation(sigma, valid, factor)


def ventilation_factor(params: VentilationParams, clearance_m: ArrayLike, radius_m: float):
    h = np.asarray(clearance_m)
    depth_over_diameter = np.maximum(-h, 0) / (2 * radius_m)
    if params.ventilation == "typical":
        beta = np.interp(depth_over_diameter, [0, .1, .2, .4, .6, .9, 1.2, 1.5, 2, 3],
                         [.1, .12, .18, .30, .45, .65, .82, .93, .99, 1])
    else:
        beta = .12 if params.ventilation == "full" else 1.0
    return np.broadcast_to(np.asarray(beta), h.shape)


def ventilation_target(params: VentilationParams, clearance_m: ArrayLike, wet: ArrayLike,
                       diagnostic: Cavitation, *, radius_m: float,
                       air_density: float, water_density: float, factor=None) -> np.ndarray:
    if not np.isfinite([air_density, water_density, radius_m]).all() or not 0 < air_density < water_density or radius_m <= 0:
        raise ValueError("invalid ventilation density or radius")
    beta = ventilation_factor(params, clearance_m, radius_m) if factor is None else factor
    return np.clip(np.asarray(wet) * (water_density * beta * diagnostic.factor - air_density)
                   / (water_density - air_density), 0, 1)
