"""Centered water loads with explicit force and inertia ownership."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from amphisim.core.types import LoadTerms


@dataclass(frozen=True, slots=True)
class CentralHull:
    displacement_m3: float
    half_height_m: float
    water_area_m2: float
    air_area_m2: float
    added_mass_coefficient: float
    film_coefficient: float
    water_density_kg_m3: float
    air_density_kg_m3: float

    def __post_init__(self):
        positive = (self.displacement_m3, self.half_height_m, self.water_density_kg_m3, self.air_density_kg_m3)
        nonnegative = (self.water_area_m2, self.air_area_m2, self.added_mass_coefficient, self.film_coefficient)
        if not np.isfinite((*positive, *nonnegative)).all() or min(positive) <= 0 or min(nonnegative) < 0:
            raise ValueError("invalid centered hull parameters")


@dataclass(frozen=True, slots=True)
class CentralLoads:
    submerged_height_fraction: float
    displaced_fraction: float
    added_mass_kg: float
    terms: LoadTerms


def evaluate_central(
    hull: CentralHull, *, clearance_m: float, velocity_W: ArrayLike, angular_velocity_B: ArrayLike,
    inertia_B: ArrayLike, water_velocity_W: ArrayLike = (0, 0, 0),
    water_acceleration_W: ArrayLike = (0, 0, 0), surface_path_rate_mps: float = 0.0,
    previous_fraction: float | None = None, drag: bool = True, added_inertia: bool = True,
    incident_pressure: bool = True, growth: bool = True, empirical_film: bool = False,
    angular_damping: bool = True, damping_fraction: float | None = None,
) -> CentralLoads:
    """Evaluate each centered load without applying any buoyancy or dry weight."""
    velocity, omega, flow, acceleration = [
        np.asarray(vector, dtype=float) for vector in (velocity_W, angular_velocity_B,
                                                      water_velocity_W, water_acceleration_W)
    ]
    inertia = np.asarray(inertia_B, dtype=float)
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (velocity, omega, flow, acceleration))
        or inertia.shape != (3, 3) or not np.isfinite(inertia).all()
        or not np.isfinite([clearance_m, surface_path_rate_mps]).all()):
        raise ValueError("invalid centered hull state")
    for fraction in (previous_fraction, damping_fraction):
        if fraction is not None and not 0 <= fraction <= 1:
            raise ValueError("hull fractions must lie in [0,1]")
    u = float(np.clip(-clearance_m / hull.half_height_m, -1, 1))
    a = (1 + u) / 2
    f = (1 + u)**2 * (2 - u) / 4
    rho_v = hull.water_density_kg_m3 * hull.displacement_m3
    ma = hull.added_mass_coefficient * rho_v * f if added_inertia else 0.0
    relative = velocity - flow
    ids = ("drag.air", "drag.water", "incident.central", "excitation.central",
           "transport.central", "hull_film.empirical", "damping")
    active_growth = (added_inertia and growth and previous_fraction is not None and f > previous_fraction)
    adopted = np.array([drag, drag, incident_pressure, added_inertia, active_growth, empirical_film, angular_damping])
    forces = np.zeros((len(ids), 3))
    moments = np.zeros_like(forces)
    if drag:
        for row, weight, vector in ((0, hull.air_density_kg_m3 * hull.air_area_m2 * (1-a), velocity),
                                    (1, hull.water_density_kg_m3 * hull.water_area_m2 * a, relative)):
            speed = np.r_[np.repeat(np.linalg.norm(vector[:2]), 2), abs(vector[2])]
            forces[row] = -0.5 * weight * speed * vector
    if incident_pressure:
        forces[2] = rho_v * f * acceleration
    if added_inertia:
        forces[3] = ma * acceleration
    if active_growth:
        rate = 3 * (1-u*u) / (4 * hull.half_height_m) * max(surface_path_rate_mps - velocity[2], 0)
        forces[4, 2] = -hull.added_mass_coefficient * rho_v * rate * relative[2]
    if empirical_film:
        forces[5, 2] = (-0.5 * hull.film_coefficient * 4 * a*a * (1-a)
                        * hull.water_density_kg_m3 * hull.water_area_m2 * max(relative[2], 0)**2)
    if angular_damping:
        wet = f if damping_fraction is None else damping_fraction
        moments[6] = -(0.5 + 2*wet) * (inertia @ omega)
    return CentralLoads(a, f, ma, LoadTerms(ids, ("hull",) * len(ids),
                                            ("central_v1",) * len(ids), adopted, forces, moments))
