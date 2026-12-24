"""Depth-based disk loading and bounded transition memory."""

import numpy as np


def targets(clearance, weights, band, depth, exponent=1., shallow=.01):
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
    return _integrate(h, weights, band, depth, exponent, shallow)


def grid_targets(clearance, grid, band):
    """DiskGrid owns the normalized, immutable quadrature."""
    h = np.asarray(clearance)
    if h.shape != grid.load_weights.shape[:2] or not np.isfinite(h).all():
        raise ValueError("invalid disk samples")
    return _integrate(h, grid.load_weights, band, grid.radius_m, 1., .01)


def _integrate(h, weights, band, depth, exponent, shallow):
    wet = np.clip((band - h) / (2 * band), 0., 1.)
    immersion = np.clip(-h[..., None] / depth, 0., 1.)
    recovery = shallow + (1 - shallow) * immersion**exponent
    cap = np.clip(np.einsum("...rp,rpc->...rc", wet, weights), 0., 1.)
    target = np.minimum(cap, np.einsum("...rpc,rpc->...rc", wet[..., None] * recovery, weights))
    deep = -h.max(axis=-1, keepdims=True)
    # Exact endpoints avoid carrying quadrature rounding into pure-medium loads.
    fully_deep = deep >= depth
    target = np.where(fully_deep, 1., target)
    cap = np.where(fully_deep, 1., cap)
    floor = np.minimum(target, np.clip((deep - band) / (depth - band), 0., 1.))
    return target, floor, cap


def advance_weights(target, floor, cap, previous, *, dt, radius, gravity, scale):
    if not np.isfinite([dt, radius, gravity, scale]).all() or min(dt, radius, gravity) <= 0 or scale < 0:
        raise ValueError("invalid shallow disk memory parameters")
    if previous is None or scale == 0:
        return target, target.copy()
    if (previous.shape != target.shape or not np.isfinite(previous).all()
            or np.any((previous < 0) | (previous > 1))):
        raise ValueError("invalid shallow disk memory")
    used = np.clip(previous, floor, cap)
    tau = scale * np.sqrt(radius / gravity) * (.25 + .5 * (target > used))
    return used, used + (target - used) * -np.expm1(-dt / tau)
