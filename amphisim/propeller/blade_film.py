"""Independent rotor water-film inertia and torque from committed wetness."""

from dataclasses import dataclass

import numpy as np

from amphisim.core.types import relax


@dataclass(frozen=True, slots=True)
class BladeFilm:
    inertia: bool
    torque: bool
    thickness_m: float
    drain_s: float
    torque_gain: float
    area_ratio: float


@dataclass(frozen=True, slots=True)
class FilmLoads:
    mass_kg: np.ndarray
    inertia_kg_m2: np.ndarray
    torque_Nm: np.ndarray
    next_wetness: np.ndarray


def evaluate(params, wetness, fraction, omega, clearance, torque_weight, air_torque,
             near_torque, *, radius, band, density, dt_s):
    fraction = np.asarray(fraction)
    y = fraction if wetness is None else np.asarray(wetness)
    zeros = np.zeros_like(fraction)
    if params.thickness_m == 0:
        return FilmLoads(zeros, zeros, zeros, zeros)
    wetting = fraction / .035
    drain = (1 - fraction) * (1 + np.asarray(omega)**2 * radius / 10000) / params.drain_s
    mass = 2 * params.area_ratio * np.pi * radius**2 * density * params.thickness_m * y
    release = np.clip(np.asarray(clearance) / band, 0, 1) * (1 - torque_weight)
    inertia = release * mass * (.7 * radius)**2 if params.inertia else zeros
    torque = (np.maximum(0, params.torque_gain * (params.thickness_m / .0001) * y * release * air_torque
                         - np.maximum(near_torque, 0)) if params.torque else zeros)
    rate = wetting + drain
    return FilmLoads(mass, inertia, torque, relax(y, wetting / rate, dt_s, 1 / rate))
