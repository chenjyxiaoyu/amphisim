"""Explicit T/Q memory used by prescribed and open-loop studies."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MemoryState:
    kind: str
    value: np.ndarray


def sample(kind, target, contrast, clearance, state, dt, radius, gravity, *, alpha=None):
    """Return current increment and next state without committing the candidate."""
    if kind not in ("W", "N", "L") or (state is not None and state.kind != kind):
        raise ValueError("incompatible load memory state")
    if (not np.isfinite(contrast).all() or np.any(contrast < 0)
            or not np.isfinite(target).all() or np.any((target < 0) | (target > 1))):
        raise ValueError("invalid static contrast or target")
    ceiling = np.clip(2 * (1 - np.maximum(clearance, 0) / radius), 0, 1)[..., None]
    scale = contrast if kind == "L" else np.ones_like(contrast)
    goal = target * scale
    used = goal if state is None or kind == "N" else np.minimum(state.value, ceiling * scale)
    if alpha is None:
        tau = np.sqrt(radius / gravity) * (.25 + .5 * (goal > used))
        alpha = -np.expm1(-dt / tau)
    increment = used if kind == "L" else used * contrast
    weight = (np.divide(used, contrast, out=target.astype(float, copy=True), where=contrast > 0)
              if kind == "L" else used)
    return increment, weight, ceiling, alpha, MemoryState(kind, used + alpha * (goal - used))
