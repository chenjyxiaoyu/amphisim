"""Numerical state shared between geometry and rigid-body dynamics."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True, eq=False)
class BodyState:
    """Dry COM position and velocity in W, attitude B to W, angular velocity in B."""

    position_W: ArrayLike
    velocity_W: ArrayLike
    quaternion_wxyz: ArrayLike
    angular_velocity_B: ArrayLike


def constant_array(values: ArrayLike) -> NDArray[np.float64]:
    """Copy values to an array backed by immutable bytes."""
    array = np.asarray(values, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, eq=False)
class LoadTerms:
    """One batch of aligned component loads about the dry COM."""

    ids: tuple[str, ...]
    components: tuple[str, ...]
    versions: tuple[str, ...]
    adopted: ArrayLike
    force_W: ArrayLike
    moment_B: ArrayLike


@dataclass(frozen=True, slots=True, eq=False)
class BodyLoads:
    force_W: NDArray[np.float64]
    moment_B: NDArray[np.float64]
    extra_inertia: NDArray[np.float64]
    terms: tuple[LoadTerms, ...]

    def __post_init__(self) -> None:
        for field in ("force_W", "moment_B"):
            vector = constant_array(getattr(self, field))
            if vector.shape != (3,):
                raise ValueError(f"{field} must be a three-vector")
            object.__setattr__(self, field, vector)
        inertia = validate_extra_inertia(self.extra_inertia, "extra_inertia")
        object.__setattr__(self, "extra_inertia", constant_array(inertia))


@dataclass(frozen=True, slots=True, eq=False)
class BodySolution:
    acceleration_W: NDArray[np.float64]
    angular_acceleration_B: NDArray[np.float64]
    constraint: NDArray[np.float64]
    residual: float
    next_body: BodyState | None
    effective_inertia: NDArray[np.float64]
    equation_rhs: NDArray[np.float64]


def validate_extra_inertia(value: ArrayLike, channel: str) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (6, 6) or not np.isfinite(matrix).all():
        raise ValueError(f"{channel} must be a finite 6×6 matrix")
    magnitude = np.max(np.abs(matrix))
    tolerance = 1e-12 * magnitude
    if np.max(np.abs(matrix - matrix.T)) > tolerance:
        raise ValueError(f"{channel} must be symmetric")
    matrix = 0.5 * matrix + 0.5 * matrix.T
    if np.linalg.eigvalsh(matrix)[0] < -tolerance:
        raise ValueError(f"{channel} must be positive semidefinite")
    return matrix


@dataclass(frozen=True, slots=True, eq=False)
class Reference:
    """World-frame target associated with one simulation sample."""

    t_s: float
    position_W: ArrayLike
    velocity_W: ArrayLike
    yaw_rad: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.t_s, self.yaw_rad]).all():
            raise ValueError("reference time and yaw must be finite")
        for field in ("position_W", "velocity_W"):
            vector = constant_array(getattr(self, field))
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"reference {field} must be a finite three-vector")
            object.__setattr__(self, field, vector)


def relax(value, target, dt_s, time_constant):
    """Exact update over one interval of a frozen first-order target."""
    return value + (target - value) * -np.expm1(-dt_s / time_constant)
