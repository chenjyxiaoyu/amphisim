"""Public forward and inverse queries for the pure-media propeller map."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from amphisim.propeller.static_map import StaticTable, query_inputs


@dataclass(frozen=True, slots=True)
class PropellerParams:
    """Propeller geometry and calibration inputs, using the resource field names."""

    D: float
    P: float
    B: int
    BAR: float
    hubR: float
    kCal: float
    band_m: float


@dataclass(frozen=True, slots=True, eq=False)
class PropellerLoad:
    rpm_used: NDArray[np.float64]
    T_N: NDArray[np.float64]
    Q_Nm: NDArray[np.float64]
    rpm_clipped: NDArray[np.bool_]
    rpm_clip_reason: NDArray[np.str_]
    water_weight: NDArray[np.float64]
    effective_density_kg_m3: NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class ThrustLookup:
    rpm: NDArray[np.float64]
    thrust_used_N: NDArray[np.float64]
    Q_Nm: NDArray[np.float64]
    thrust_clipped: NDArray[np.bool_]
    thrust_clip_reason: NDArray[np.str_]


@dataclass(frozen=True, slots=True, eq=False)
class PropellerMap:
    params: PropellerParams
    table: StaticTable
    air_density_kg_m3: float
    water_density_kg_m3: float
    source_sha256: str | None = None

    def lookup(self, rpm: ArrayLike, mode: ArrayLike) -> PropellerLoad:
        """Look up thrust and drag torque magnitudes, using absolute shaft rpm."""
        speeds, water = query_inputs(rpm, mode)
        magnitude = np.abs(speeds)
        clipped = np.asarray(magnitude > self.table.rpm_grid[-1])
        used = np.asarray(np.minimum(magnitude, self.table.rpm_grid[-1]))
        thrust, torque = self.table.forward(used, water)
        density = np.where(water, self.water_density_kg_m3, self.air_density_kg_m3)
        return PropellerLoad(used, thrust, torque, clipped, np.where(clipped, "above_max_rpm", ""),
                             water.astype(np.float64), density)

    def rpm_for_thrust(self, T: ArrayLike, medium: ArrayLike, *, strict: bool = False) -> ThrustLookup:
        """Invert the thrust curve and use the same torque curve at the resulting rpm."""
        target, water = query_inputs(T, medium)
        maximum = self.table.thrust_limit(water)
        below = target < 0
        above = target > maximum
        clipped = np.asarray(below | above)
        reason = np.where(below, "negative_thrust", np.where(above, "above_max_thrust", ""))
        if strict and np.any(clipped):
            index = np.unravel_index(np.argmax(clipped), clipped.shape)
            raise ValueError(f"thrust target at {index} is outside the static map: {reason[index]}")
        used = np.asarray(np.clip(target, 0, maximum))
        rpm, torque = self.table.inverse(used, water)
        return ThrustLookup(rpm, used, torque, clipped, reason)
