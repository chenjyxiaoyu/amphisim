"""Depth-based disk loading and bounded transition memory."""

from dataclasses import dataclass

import numpy as np

from .contact import ContactSample, ContactWeights


def targets(clearance, weights, band, depth, exponent=1., shallow=.01, *, law="power"):
    """Return the target, deep-water floor, and wetting ceiling for T and Q."""
    h = np.asarray(clearance)
    depth, exponent, shallow = (np.broadcast_to(value, (2,)) for value in (depth, exponent, shallow))
    if (not np.isfinite(band) or band <= 0 or not np.isfinite(h).all()
            or not np.isfinite([depth, exponent, shallow]).all()
            or np.any(depth <= band) or np.any(exponent <= 0)
            or np.any((shallow < 0) | (shallow > 1))
            or weights.shape != (*h.shape[-2:], 2)
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError("invalid shallow disk inputs")
    laws = np.broadcast_to(law, (2,))
    if np.any(~np.isin(laws, ("power", "smoothstep"))):
        raise ValueError("unknown shallow recovery law")
    return _integrate(h, weights, band, depth, exponent, shallow, laws == "smoothstep")


def grid_targets(clearance, grid, band, recovery=None):
    """DiskGrid owns the normalized, immutable quadrature."""
    h = np.asarray(clearance)
    if h.ndim != 2 or h.shape != grid.load_weights[:len(h)].shape[:2] or not np.isfinite(h).all():
        raise ValueError("invalid disk samples")
    params = (grid.radius_m, 1., .01, False) if recovery is None else recovery.integration
    return _integrate(h, grid.load_weights[:len(h)], band, *params)


def _integrate(h, weights, band, depth, exponent, shallow, smooth):
    wet = np.clip((band - h) / (2 * band), 0., 1.)
    immersion = np.clip(-h[..., None] / depth, 0., 1.)
    shape = immersion**exponent
    if np.any(smooth):
        shape = np.where(smooth, immersion**2 * (3 - 2 * immersion), shape)
    recovery = shallow + np.subtract(1, shallow) * shape
    cap = np.clip(np.einsum("...rp,rpc->...rc", wet, weights), 0., 1.)
    target = np.minimum(cap, np.einsum("...rpc,rpc->...rc", wet[..., None] * recovery, weights))
    deep = -h.max(axis=-1, keepdims=True)
    # Exact endpoints avoid carrying quadrature rounding into pure-medium loads.
    fully_deep = deep >= depth
    target = np.where(fully_deep, 1., target)
    cap = np.where(fully_deep, 1., cap)
    floor = np.minimum(target, np.clip((deep - band) / np.subtract(depth, band), 0., 1.))
    return target, floor, cap


def advance_weights(target, floor, cap, previous, *, dt, radius, gravity, scale):
    if not np.isfinite([dt, radius, gravity, scale]).all() or min(dt, radius, gravity) <= 0 or scale < 0:
        raise ValueError("invalid shallow disk memory parameters")
    if previous is None or scale == 0:
        return target, target.copy()
    if (previous.shape != target.shape or not np.isfinite(previous).all()
            or np.any((previous < 0) | (previous > 1))):
        raise ValueError("invalid shallow disk memory")
    rates = memory_rates(dt, radius, gravity, scale)
    return apply_memory(target, floor, cap, previous, rates)


def memory_rates(dt, radius, gravity, scale):
    times = scale * np.sqrt(radius / gravity) * np.array([.25, .75])
    return -np.expm1(-dt / times)


def apply_memory(target, floor, cap, previous, rates):
    used = np.clip(previous, floor, cap)
    return used, used + (target - used) * np.where(target > used, rates[1], rates[0])


def trim_weights(prop, h, crossing, ventilation, gravity, grid, *, recovery=None):
    # Symmetric level trim uses the nominal still surface.
    points = h[:, None] + grid.offset_B[..., 2]
    return grid_targets(points, grid, prop.params.band_m, recovery)[0]


def weights(sample: ContactSample, propeller, curve, strategy, ventilation, *, recovery=None) -> ContactWeights:
    if sample.load_target is not None or sample.directional_memory is not None:
        raise ValueError("disk_shallow owns its disk integration and memory")
    target, floor, cap = grid_targets(sample.disk_clearance, sample.grid, propeller.params.band_m, recovery)
    used, following = advance_weights(target, floor, cap, sample.previous, dt=sample.dt_s,
                                      radius=sample.grid.radius_m, gravity=sample.gravity,
                                      scale=sample.memory_scale)
    inactive = np.zeros_like(sample.rpm, dtype=bool)
    return ContactWeights(target, used, following, np.zeros_like(sample.rpm), inactive, inactive)



@dataclass(frozen=True, slots=True)
class Recovery:
    """Effective shallow recovery for one load channel."""
    law: str = "power"
    depth_ratio: float = 1.
    shallow_factor: float = .01
    exponent: float | None = 1.

    @classmethod
    def from_config(cls, config):
        return cls(**({"exponent": None} | dict(config))) if config else cls()

    def validate(self, radius, band):
        if self.law not in ("power", "smoothstep") or (self.law == "power") != (self.exponent is not None):
            raise ValueError("invalid shallow recovery law or exponent")
        values = (self.depth_ratio, self.shallow_factor)
        if self.exponent is not None:
            values += (self.exponent,)
        if (any(isinstance(v, (bool, np.bool_)) for v in values)
                or not np.isfinite(values).all()
                or self.depth_ratio * radius <= band or not 0 <= self.shallow_factor <= 1
                or (self.exponent is not None and self.exponent <= 0)):
            raise ValueError("invalid shallow recovery parameters")


@dataclass(frozen=True, slots=True)
class DiskShallow:
    integration: tuple

    @classmethod
    def bind(cls, channels, radius, band):
        thrust, torque = channels
        for recovery in channels:
            recovery.validate(radius, band)
        if thrust == torque:
            return cls((radius * thrust.depth_ratio, thrust.exponent or 1.,
                        thrust.shallow_factor, thrust.law == "smoothstep"))
        return cls(tuple(zip(*[(radius * r.depth_ratio, r.exponent or 1.,
                                r.shallow_factor, r.law == "smoothstep") for r in channels], strict=True)))

    def trim_weights(self, prop, h, crossing, ventilation, gravity, grid):
        return trim_weights(prop, h, crossing, ventilation, gravity, grid, recovery=self)

    def weights(self, sample, propeller, curve, strategy, ventilation):
        return weights(sample, propeller, curve, strategy, ventilation, recovery=self)
