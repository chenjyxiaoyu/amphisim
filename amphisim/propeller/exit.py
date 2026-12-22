"""Static unload curve and Froude applicability diagnostics."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from amphisim.core.types import constant_array


FR_STRATEGY_RANGE = (0.7, 1.5)


@dataclass(frozen=True, slots=True)
class ExitCurve:
    fr_train: float
    x: ArrayLike
    thrust_weight: ArrayLike
    torque_weight: ArrayLike

    def __post_init__(self):
        x, t, q = map(constant_array, (self.x, self.thrust_weight, self.torque_weight))
        if (not np.isfinite(self.fr_train) or self.fr_train <= 0 or x.ndim != 1 or x.size < 2
            or t.shape != x.shape or q.shape != x.shape or not np.isfinite([x, t, q]).all()
            or np.any(np.diff(x) <= 0) or any(np.any(np.diff(w) > 0) or w[0] != 1 or w[-1] != 0
                                          for w in (t, q))):
            raise ValueError("invalid exit reference curve")
        for field, values in zip(("x", "thrust_weight", "torque_weight"), (x, t, q), strict=True):
            object.__setattr__(self, field, values)

    def target(self, clearance_m: ArrayLike, reference_rpm: ArrayLike, *, radius_m: float,
               gravity_mps2: float, band_m: float, strategy: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, ref = np.broadcast_arrays(np.asarray(clearance_m, dtype=float), np.asarray(reference_rpm, dtype=float))
        if (strategy not in {"edge", "linear"} or not np.isfinite([radius_m, gravity_mps2, band_m]).all()
            or min(radius_m, gravity_mps2, band_m) <= 0 or not np.isfinite(h).all()
            or not np.isfinite(ref).all() or np.any(ref < 0)):
            raise ValueError("invalid exit curve query")
        fr = np.maximum(ref, 1) / 60 * np.sqrt(radius_m / gravity_mps2)
        fr_min, fr_max = FR_STRATEGY_RANGE
        out = (fr < fr_min) | (fr > fr_max)
        effective = np.clip(fr, fr_min, fr_max) if strategy == "edge" else fr
        effective = np.where(ref == 0, fr_min, effective)
        x = h / radius_m * self.fr_train / effective
        target = np.stack([np.interp(x, self.x, values) for values in
                           (self.thrust_weight, self.torque_weight)], axis=-1)
        return np.where((h > band_m)[..., None], 0.0, target), fr, out
