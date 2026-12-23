"""Validated static table and piecewise-linear numerical queries."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from amphisim.core.types import constant_array


@dataclass(frozen=True, slots=True, eq=False)
class StaticTable:
    """Rows are air and water, both on the same strictly increasing rpm grid."""

    rpm_grid: NDArray[np.float64]
    thrust_N: NDArray[np.float64]
    torque_Nm: NDArray[np.float64]

    interpolation: str = "linear_rpm_v1"
    coordinate_grid: NDArray[np.float64] = field(init=False, repr=False)

    def coordinate(self, rpm):
        return np.square(rpm) if self.interpolation == "linear_rpm_squared_v1" else rpm

    def speed(self, coordinate):
        return np.sqrt(coordinate) if self.interpolation == "linear_rpm_squared_v1" else coordinate

    def __post_init__(self) -> None:
        rpm = constant_array(self.rpm_grid)
        thrust = constant_array(self.thrust_N)
        torque = constant_array(self.torque_Nm)
        if rpm.ndim != 1 or rpm.size < 2 or thrust.shape != (2, rpm.size) or torque.shape != thrust.shape:
            raise ValueError("static table requires an rpm grid and aligned air/water thrust and torque rows")
        if not all(np.isfinite(row).all() and (row >= 0).all() for row in (rpm, thrust, torque)):
            raise ValueError("static table values must be finite and nonnegative")
        if rpm[0] != 0 or np.any(thrust[:, 0] != 0) or np.any(torque[:, 0] != 0):
            raise ValueError("static table requires zero speed, thrust and torque at its first node")
        if np.any(np.diff(rpm) <= 0) or np.any(np.diff(thrust, axis=1) <= 0):
            raise ValueError("static table rpm and thrust must be strictly increasing")
        if self.interpolation not in ("linear_rpm_v1", "linear_rpm_squared_v1"):
            raise ValueError(f"unknown static interpolation {self.interpolation!r}")
        object.__setattr__(self, "rpm_grid", rpm)
        grid = constant_array(self.coordinate(rpm))
        if not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
            raise ValueError("invalid interpolation coordinate grid")
        object.__setattr__(self, "coordinate_grid", grid)
        object.__setattr__(self, "thrust_N", thrust)
        object.__setattr__(self, "torque_Nm", torque)

    def forward(self, rpm: NDArray[np.float64], water: NDArray[np.bool_]) -> tuple[NDArray, NDArray]:
        thrust = np.empty_like(rpm)
        torque = np.empty_like(rpm)
        for medium, mask in enumerate((~water, water)):
            speeds = self.coordinate(rpm[mask])
            thrust[mask] = np.interp(speeds, self.coordinate_grid, self.thrust_N[medium])
            torque[mask] = np.interp(speeds, self.coordinate_grid, self.torque_Nm[medium])
        return thrust, torque

    def thrust_limit(self, water: NDArray[np.bool_]) -> NDArray[np.float64]:
        return self.thrust_N[water.astype(np.intp), -1]

    def inverse(self, thrust: NDArray[np.float64], water: NDArray[np.bool_]) -> tuple[NDArray, NDArray]:
        rpm = np.empty_like(thrust)
        torque = np.empty_like(thrust)
        for medium, mask in enumerate((~water, water)):
            speeds = np.interp(thrust[mask], self.thrust_N[medium], self.coordinate_grid)
            rpm[mask] = self.speed(speeds)
            torque[mask] = np.interp(speeds, self.coordinate_grid, self.torque_Nm[medium])
        return rpm, torque


def query_inputs(values: ArrayLike, medium: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    mediums = np.asarray(medium)
    if mediums.dtype.kind not in "UO" or np.any((mediums != "air") & (mediums != "water")):
        raise ValueError("static map medium must be 'air' or 'water'")
    try:
        raw = np.asarray(values)
        if np.iscomplexobj(raw):
            raise ValueError("expected real values")
        value_array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("static map requires real numeric query values") from error
    if not np.isfinite(value_array).all():
        raise ValueError("static map query values must be finite")
    try:
        values_broadcast, water = np.broadcast_arrays(value_array, mediums == "water")
        return values_broadcast, water
    except ValueError as error:
        raise ValueError("static map values and media must have broadcast-compatible shapes") from error


def blended_inverse(table: StaticTable, thrust, weights):
    """Invert the same piecewise-linear T/Q curves used by the forward blend."""
    thrust = np.asarray(thrust)
    weights = np.broadcast_to(weights, (*thrust.shape, 2))
    rows = table.thrust_N[0] + weights[..., 0, None] * (table.thrust_N[1] - table.thrust_N[0])
    coordinate = np.array([np.interp(value, row, table.coordinate_grid) for value, row in
                    zip(thrust.flat, rows.reshape(-1, table.rpm_grid.size), strict=True)]).reshape(thrust.shape)
    air_q, water_q = (np.interp(coordinate, table.coordinate_grid, row) for row in table.torque_Nm)
    return table.speed(coordinate), air_q + weights[..., 1] * (water_q - air_q)
