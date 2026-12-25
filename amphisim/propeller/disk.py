"""Equal-area disk quadrature, rigid point motion and still-water wet geometry."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from amphisim.core.types import constant_array


@dataclass(frozen=True, slots=True)
class DiskGrid:
    offset_B: np.ndarray
    axis_B: np.ndarray
    radius_m: float
    rings: int = 4
    sectors: int = 12

    load_weights: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        s = np.linalg.norm(self.offset_B, axis=-1) / self.radius_m
        weights = np.stack((s, s**2), axis=-1)
        total = weights.sum(axis=1, keepdims=True)
        if np.any(total <= 0) or not np.isfinite(total).all():
            raise ValueError("degenerate radial load weights")
        object.__setattr__(self, "load_weights", constant_array(weights / total))

    def radial_weights(self, wetting):
        fractions = wetting.point_fraction
        if fractions.shape != self.load_weights.shape[:2]:
            raise ValueError("disk wetting shape does not match grid")
        return np.clip(np.einsum("rp,rpc->rc", fractions, self.load_weights), 0, 1)

    @classmethod
    def build(cls, axes_B: ArrayLike, radius_m: float, hub_ratio: float = 0.15,
              *, rings: int = 4, sectors: int = 12, phase_cells: float = 0.):
        if not np.isfinite(phase_cells):
            raise ValueError("invalid disk quadrature phase")
        axes = np.asarray(axes_B, dtype=float)
        if axes.ndim != 2 or axes.shape[1] != 3 or not np.allclose(
            np.linalg.norm(axes, axis=1), 1, rtol=0, atol=1e-12,
        ):
            raise ValueError("disk axes must be unit vectors")
        if not np.isfinite(radius_m) or radius_m <= 0 or not 0 <= hub_ratio < 1 or min(rings, sectors) < 1:
            raise ValueError("invalid disk grid")
        seeds = np.eye(3)[np.argmin(abs(axes), axis=1)]
        e1 = np.cross(axes, seeds)
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(axes, e1)
        radial = radius_m * np.sqrt(hub_ratio**2 + (1 - hub_ratio**2) * (np.arange(rings) + 0.5) / rings)
        theta = 2 * np.pi * (np.arange(sectors) + 0.5 + phase_cells) / sectors
        offsets = radial[None, :, None, None] * (
            np.cos(theta)[None, None, :, None] * e1[:, None, None, :]
            + np.sin(theta)[None, None, :, None] * e2[:, None, None, :]
        )
        return cls(constant_array(offsets.reshape(axes.shape[0], -1, 3)), constant_array(axes), radius_m, rings, sectors)

    def kinematics(self, R_WB: ArrayLike, hub_W: ArrayLike, hub_velocity_W: ArrayLike,
                   angular_velocity_B: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        R = np.asarray(R_WB)
        return (np.asarray(hub_W)[:, None, :] + self.offset_B @ R.T,
                np.asarray(hub_velocity_W)[:, None, :] + np.cross(angular_velocity_B, self.offset_B) @ R.T)


@dataclass(frozen=True, slots=True)
class DiskWetting:
    point_fraction: np.ndarray
    wet_fraction: np.ndarray
    geometric_fraction: np.ndarray
    min_clearance_m: np.ndarray
    max_clearance_m: np.ndarray
    sampled_min_clearance_m: np.ndarray
    sampled_max_clearance_m: np.ndarray
    contact: np.ndarray
    hub_in_water: np.ndarray
    point_in_water: np.ndarray


def still_water_wetting(grid: DiskGrid, R_WB: ArrayLike, hub_clearance_m: ArrayLike,
                        point_clearance_m: ArrayLike, band_m: float) -> DiskWetting:
    """Return the soft annulus quadrature and exact full-circle intersection for a plane."""
    h = np.asarray(hub_clearance_m, dtype=float)
    points = np.asarray(point_clearance_m, dtype=float)
    if points.shape != grid.offset_B.shape[:2] or h.shape != points.shape[:1]:
        raise ValueError("disk clearance shape mismatch")
    if not np.isfinite(band_m) or band_m <= 0 or not np.isfinite(h).all() or not np.isfinite(points).all():
        raise ValueError("wetting requires finite clearances and a positive band")
    axis_W = grid.axis_B @ np.asarray(R_WB).T
    span = grid.radius_m * np.linalg.norm(axis_W[:, :2], axis=1)
    ratio = np.divide(h, span, out=np.sign(h), where=span > 0)
    ratio = np.clip(ratio, -1, 1)
    hard = (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2)) / np.pi
    soft = np.clip((band_m - points) / (2 * band_m), 0, 1)
    lo, hi = h - span, h + span
    tolerance = 8 * np.finfo(float).eps * grid.radius_m
    return DiskWetting(soft, soft.mean(axis=1), hard, lo, hi, points.min(axis=1), points.max(axis=1),
                       (lo <= tolerance) & (hi >= -tolerance), h < 0, points < 0)


def load_targets(grid, wetting, weighting):
    if weighting == "model":
        return None
    if weighting == "area":
        return np.repeat(wetting.wet_fraction[:, None], 2, axis=1)
    if weighting == "radial":
        return grid.radial_weights(wetting)
    raise ValueError("unknown disk load weighting")


def sampled_wetting(point_clearance, hub_clearance, band):
    """Use quadrature extrema and area for a spatially varying surface."""
    lo, hi = point_clearance.min(axis=1), point_clearance.max(axis=1)
    soft = np.clip((band - point_clearance) / (2 * band), 0, 1)
    wet = point_clearance < 0
    return DiskWetting(soft, soft.mean(axis=1), wet.mean(axis=1), lo, hi, lo, hi,
                       (lo <= 0) & (hi >= 0), hub_clearance < 0, wet)
