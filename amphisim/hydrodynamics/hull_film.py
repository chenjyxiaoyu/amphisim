"""Water retained at exposed section surfaces."""

from dataclasses import dataclass

import numpy as np

from amphisim.core.types import LoadTerms, constant_array


@dataclass(frozen=True, slots=True)
class RetainedWater:
    area_m2: np.ndarray
    thickness_m: float
    drain_s: float
    density: float
    gravity: float

    @classmethod
    def build(cls, shape, thickness_m, drain_s, density, gravity):
        axes = np.sqrt(np.maximum(0, np.linalg.eigvalsh(shape)))
        p = 1.6075
        area = 4 * np.pi * np.mean((axes * np.roll(axes, 1, axis=1))**p, axis=1)**(1/p)
        return cls(constant_array(area), thickness_m, drain_s, density, gravity)

    def evaluate(self, fraction, previous_fraction, mass, clearance_rate, dt_s, ids, arms, rotation):
        exposure = 1 - fraction
        speed = np.maximum(0, clearance_rate)
        pickup = np.zeros_like(fraction)
        remaining = np.zeros_like(fraction)
        if previous_fraction is not None:
            prev = 1 - previous_fraction
            thickness = self.thickness_m * np.minimum(3, np.log1p((speed / .3)**2) / np.log(2))
            pickup = self.density * self.area_m2 * thickness * np.maximum(0, exposure - prev)
            x = dt_s / self.drain_s
            remaining = np.minimum(1, exposure / np.maximum(prev, 1e-15)) * mass * np.exp(-x)
            remaining += pickup * -np.expm1(-x) / x
        force = np.zeros_like(arms)
        force[:, 2] = -remaining * self.gravity - pickup / dt_s * speed
        terms = LoadTerms(tuple("hull_film.retained." + name for name in ids), ids,
                          ("retained_v1",) * len(ids), (remaining + pickup) > 0,
                          force, np.cross(arms, force @ rotation))
        return remaining, pickup, terms
