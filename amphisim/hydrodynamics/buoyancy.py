"""Ellipsoid clipping by the local tangent plane and corresponding static loads."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from amphisim.core.types import LoadTerms
from amphisim.vehicle.geometry import DisplacementGeometry


@dataclass(frozen=True, slots=True)
class WetGeometry:
    fraction: np.ndarray
    volume_m3: np.ndarray
    clearance_m: np.ndarray
    centroid_B: np.ndarray
    valid: np.ndarray


def immerse(geometry: DisplacementGeometry, R_WB: ArrayLike, centers_W: ArrayLike,
            eta_m: ArrayLike, slope: ArrayLike) -> WetGeometry:
    rotation = np.asarray(R_WB, dtype=float)
    centers = np.asarray(centers_W, dtype=float)
    elevation, gradients = np.asarray(eta_m, dtype=float), np.asarray(slope, dtype=float)
    count = len(geometry.section_ids)
    if (rotation.shape != (3, 3) or centers.shape != (count, 3) or elevation.shape != (count,)
        or gradients.shape != (count, 2) or not all(np.isfinite(a).all() for a in (rotation, centers, elevation, gradients))):
        raise ValueError("invalid wet geometry sampling inputs")
    h = centers[:, 2] - elevation
    normal_B = np.column_stack((-gradients, np.ones(count))) @ rotation
    shape_normal = np.einsum("nij,nj->ni", geometry.shape_B_m2, normal_B)
    extent = np.sqrt(np.maximum(0, np.einsum("ni,ni->n", normal_B, shape_normal)))
    enabled = (geometry.volume_m3 > 0) & (extent > 0)
    u = np.clip(np.divide(-h, extent, out=np.full(count, -1.0), where=enabled), -1, 1)
    fraction = (1 + u)**2 * (2 - u) / 4
    volume = geometry.volume_m3 * fraction
    valid = enabled & (volume > 0)
    k = np.divide(3 * (1 - u)**2, 4 * (2 - u) * extent, out=np.zeros(count), where=valid)
    centroid = np.where(valid[:, None], geometry.centers_B - k[:, None] * shape_normal, 0)
    return WetGeometry(fraction, volume, h, centroid, valid)


def distributed_terms(wet: WetGeometry, section_ids: tuple[str, ...], R_WB: ArrayLike,
                      density_kg_m3: float, gravity_mps2: float) -> LoadTerms:
    if not np.isfinite([density_kg_m3, gravity_mps2]).all() or min(density_kg_m3, gravity_mps2) <= 0:
        raise ValueError("buoyancy requires positive density and gravity")
    force = np.zeros((len(section_ids), 3))
    force[:, 2] = density_kg_m3 * gravity_mps2 * wet.volume_m3
    moment = np.cross(wet.centroid_B, force @ np.asarray(R_WB))
    return LoadTerms(tuple("buoyancy." + name for name in section_ids), section_ids,
                     ("ellipsoid_v1",) * len(section_ids), wet.valid, force, moment)


def central_buoyancy_term(displacement_m3: float, displaced_fraction: float,
                          density_kg_m3: float, gravity_mps2: float) -> LoadTerms:
    """Separate centered buoyancy fixture for comparisons with the distributed model."""
    values = (displacement_m3, displaced_fraction, density_kg_m3, gravity_mps2)
    if (not np.isfinite(values).all() or min(displacement_m3, density_kg_m3, gravity_mps2) <= 0
        or not 0 <= displaced_fraction <= 1):
        raise ValueError("invalid centered buoyancy inputs")
    force = displacement_m3 * displaced_fraction * density_kg_m3 * gravity_mps2
    return LoadTerms(("buoyancy.central",), ("hull",), ("central_fixture_v1",),
                     [displaced_fraction > 0], [[0, 0, force]], [[0, 0, 0]])
