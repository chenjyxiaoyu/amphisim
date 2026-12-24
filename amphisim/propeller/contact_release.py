"""Opt-in direct-contact boundary for fixed-input transition studies."""

import numpy as np


def release_limit(clearance, band):
    if not np.isfinite(band) or band <= 0:
        raise ValueError("contact band must be finite and positive")
    u = np.clip(np.asarray(clearance) / band, 0., 1.)
    return 1. - u * u * (3. - 2. * u)


def contact_weights(target, committed, hub, radius, gravity, dt, scale, limit=1.):
    """Evaluate the current weight and return a candidate without mutating state."""
    target = np.minimum(target, np.asarray(limit)[..., None])
    if committed is None or scale == 0:
        return target, target.copy()
    if (committed.shape != target.shape or not np.isfinite(committed).all()
            or np.any((committed < 0.) | (committed > 1.))):
        raise ValueError("incompatible committed contact weights")
    hub_limit = np.clip(2. * (1. - np.maximum(hub, 0.) / radius), 0., 1.)
    used = np.minimum(np.minimum(committed, hub_limit[..., None]), np.asarray(limit)[..., None])
    tau = scale * np.sqrt(radius / gravity) * (.25 + .5 * (target > used))
    return used, used + (target - used) * -np.expm1(-dt / tau)
