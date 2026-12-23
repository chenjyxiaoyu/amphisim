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

    def at(self, index):
        return SurfaceSample(self.eta_m[index], self.slope[index], self.eta_rate_mps[index],
                             self.velocity_W[index], self.acceleration_W[index])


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


class LinearWaves:
    """Superposed Airy waves with separate geometric and particle derivatives."""

    def __init__(self, components, gravity=9.80665):
        self.components = components
        k = np.linalg.norm(components.wavevector_radpm, axis=1)
        self.direction = np.divide(components.wavevector_radpm, k[:, None],
                                   out=np.zeros_like(components.wavevector_radpm), where=k[:, None] > 0)
        self.k = np.where(k > 0, k, components.omega_radps**2 / gravity)

        self.omega_squared = components.omega_radps**2
        self.depth_denominator = None if components.depth_m is None else -np.expm1(-2 * components.depth_m * self.k)

    def sample(self, points_W: ArrayLike, time_s: float, *, geometry_only: slice | None = None) -> SurfaceSample:
        """Sample waves, leaving particle channels zero on an optional geometry-only point slice."""
        points = np.asarray(points_W, dtype=float)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all() or not np.isfinite(time_s):
            raise ValueError("water sampling requires finite XYZ points and time")
        wave = self.components
        omega = wave.omega_radps
        phase = omega * time_s + wave.phase_rad - points[..., :2] @ wave.wavevector_radpm.T
        s, c = wave.amplitude_m * np.sin(phase), wave.amplitude_m * np.cos(phase)
        if geometry_only is None:
            velocity, acceleration = self._particle_motion(points[..., 2, None], s, c)
        else:
            if points.ndim != 2 or geometry_only.step is not None:
                raise ValueError("geometry-only points require a contiguous slice of a point batch")
            start, stop, _ = geometry_only.indices(len(points))
            selected = np.r_[0:start, stop:len(points)] if start < stop else np.arange(len(points))
            velocity = np.zeros_like(points)
            acceleration = np.zeros_like(points)
            velocity[selected], acceleration[selected] = self._particle_motion(points[selected, 2, None],
                                                                               s[selected], c[selected])
        return SurfaceSample(s.sum(axis=-1), -c @ wave.wavevector_radpm,
                             (omega * c).sum(axis=-1), velocity, acceleration)

    def _particle_motion(self, z, s, c):
        wave = self.components
        omega = wave.omega_radps
        z = np.minimum(z, 0)
        depth = wave.depth_m
        if depth is None:
            ch = cv = np.exp(z * self.k)
        else:
            z = np.maximum(z, -depth)
            e = np.exp(z * self.k) / self.depth_denominator
            arg = -2 * (z + depth) * self.k
            ch, cv = e * (1 + np.exp(arg)), e * -np.expm1(arg)
        velocity = np.concatenate(((omega * s * ch) @ self.direction,
                                   (omega * c * cv).sum(axis=-1, keepdims=True)), axis=-1)
        acceleration = np.concatenate(((self.omega_squared * c * ch) @ self.direction,
                                       (-self.omega_squared * s * cv).sum(axis=-1, keepdims=True)), axis=-1)
        return velocity, acceleration
