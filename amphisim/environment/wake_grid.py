"""Causal moving-grid and analytic downwash, with geometry-only coupling."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from amphisim.core.types import constant_array


@dataclass(frozen=True, slots=True)
class WakeFrame:
    step: int
    center_m: np.ndarray
    eta_m: np.ndarray
    rate_mps: np.ndarray
    pending_head_m: np.ndarray

    def __post_init__(self):
        for name in ("center_m", "eta_m", "rate_mps", "pending_head_m"):
            object.__setattr__(self, name, constant_array(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class WakeGrid:
    dx: float
    half_cells: int
    speed: float
    axis: np.ndarray
    damping: np.ndarray

    @classmethod
    def build(cls, radius, arm, gravity, *, refinement=1):
        length = max(1., 2.5 * arm + 3 * radius)
        dx = max(.02, radius / 4, length / 50) / refinement
        m = ceil(length / dx)
        return cls.from_spacing(dx, m, np.sqrt(gravity * radius))

    @classmethod
    def from_spacing(cls, dx, m, speed):
        axis = np.arange(-m, m + 1) * dx
        fraction = np.maximum(abs(axis)[:, None], abs(axis)[None, :]) / (m * dx)
        damping = 1.2 + 25 * np.maximum(0, (fraction - .72) / .28)**2
        return cls(dx, m, speed, constant_array(axis), constant_array(damping))

    def initialize(self, center):
        zero = np.zeros_like(self.damping)
        return WakeFrame(0, center, zero, zero, np.zeros(4))

    def sample(self, frame, points, elapsed_s=0.):
        xy = (np.asarray(points)[..., :2] - frame.center_m) / self.dx + self.half_cells
        last = 2 * self.half_cells
        outside = np.any((xy < 0) | (xy > last), axis=-1)
        i, j = np.moveaxis(np.clip(np.floor(xy).astype(int), 0, last - 1), -1, 0)
        x, y = np.moveaxis(xy - np.stack((i, j), axis=-1), -1, 0)

        def corners(field):
            return field[j, i], field[j, i+1], field[j+1, i], field[j+1, i+1]

        def interpolate(a, b, c, d):
            return (1-y)*((1-x)*a+x*b) + y*((1-x)*c+x*d)

        ra, rb, rc, rd = corners(frame.rate_mps)
        a, b, c, d = (u + elapsed_s * v for u, v in zip(corners(frame.eta_m), (ra, rb, rc, rd)))
        slope = np.stack(((1-y)*(b-a)+y*(d-c), (1-x)*(c-a)+x*(d-b)), axis=-1) / self.dx
        return (np.where(outside, 0, interpolate(a, b, c, d)),
                np.where(outside[..., None], 0, slope), np.where(outside, 0, interpolate(ra, rb, rc, rd)))

    def advance(self, frame, *, next_step, stride, dt_s, center, hubs, width, head):
        pending = frame.pending_head_m + head
        if next_step - frame.step < stride:
            return WakeFrame(frame.step, frame.center_m, frame.eta_m, frame.rate_mps, pending)
        offset = np.asarray(center) - frame.center_m
        shift = np.zeros(2, dtype=int)
        if np.max(abs(offset)) > .2 * self.half_cells * self.dx:
            shift = (np.sign(offset) * np.floor(abs(offset) / self.dx + .5)).astype(int)
        origin = frame.center_m + shift * self.dx
        last = 2 * self.half_cells

        def remap(old):
            new = np.zeros_like(old)
            x, y = shift
            if max(abs(x), abs(y)) < last - 1:
                ix = slice(max(1, 1-x), min(last, last-x))
                iy = slice(max(1, 1-y), min(last, last-y))
                new[iy, ix] = old[iy.start+y:iy.stop+y, ix.start+x:ix.stop+x]
            return new

        eta, rate = remap(frame.eta_m), remap(frame.rate_mps)
        pressure = np.zeros_like(eta)
        for xy, b, p in zip(hubs, width, pending / stride):
            if p:
                q = (((self.axis + origin[0] - xy[0]) / b)**2)[None, :] + (
                    ((self.axis + origin[1] - xy[1]) / b)**2)[:, None]
                pressure += p * np.exp(-q)
        duration = stride * dt_s
        substeps = max(1, ceil(2 * self.speed * duration / self.dx))
        delta = duration / substeps
        for _ in range(substeps):
            field = eta + pressure
            laplace = field[1:-1, :-2] + field[1:-1, 2:] + field[:-2, 1:-1] + field[2:, 1:-1] - 4 * field[1:-1, 1:-1]
            interior = rate[1:-1, 1:-1]
            interior[:] = (interior + delta * (self.speed / self.dx)**2 * laplace) / (
                1 + delta * self.damping[1:-1, 1:-1])
            eta[1:-1, 1:-1] += delta * interior
        return WakeFrame(next_step, origin, eta, rate, np.zeros(4))


def depression(points, center, velocity, width, width_rate, depth, depth_rate):
    """Return the signed height, gradient and Eulerian rate of the moving pits."""
    dx = np.asarray(points)[..., None, :2] - center
    q = np.sum(dx**2, axis=-1) / width**2
    exp = np.exp(-q)
    kernel = (q - 1) * exp
    factor = depth * (2-q) * exp
    gradient = 2 * dx * (factor / width**2)[..., None]
    fixed_rate = depth_rate * kernel - (gradient * velocity).sum(axis=-1) - 2 * factor * q * width_rate / width
    return (depth * kernel).sum(axis=-1), gradient.sum(axis=-2), fixed_rate.sum(axis=-1)


