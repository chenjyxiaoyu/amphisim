"""Rigid-body acceleration, reactions and fixed-step candidates."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from amphisim.core.frames import unit_quaternion
from amphisim.core.types import BodyLoads, BodySolution, BodyState
from amphisim.vehicle.definition import DryBody

_ACTIVE = {
    "free": np.arange(6),
    "locked": np.array([2, 3, 4, 5]),
    "heave": np.array([2]),
}


class BodySolveError(RuntimeError):
    def __init__(self, step: int, time_s: float, residual: float, matrix: NDArray[np.float64], reason: str):
        self.step = step
        self.time_s = time_s
        self.channel = "rigid_body"
        self.residual = residual
        self.matrix = matrix.copy()
        super().__init__(f"{self.channel} step={step} t={time_s:g}s residual={residual:g}: {reason}")


def _state_vector(value: ArrayLike, name: str) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must be a three-vector")
    return vector


def solve(
    dry: DryBody, body: BodyState, loads: BodyLoads, dt_s: float, *,
    mode: str = "free", step: int = 0, advance: bool = True,
) -> BodySolution:
    """Solve active degrees of freedom and return an independent next-state candidate."""
    if mode not in _ACTIVE:
        raise ValueError(f"unsupported rigid-body mode {mode!r}")
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")

    position = _state_vector(body.position_W, "position_W")
    velocity = _state_vector(body.velocity_W, "velocity_W")
    omega = _state_vector(body.angular_velocity_B, "angular_velocity_B")
    attitude = np.asarray(body.quaternion_wxyz, dtype=np.float64)
    if attitude.shape != (4,):
        raise ValueError("attitude quaternion must have four wxyz components")

    matrix = np.array(loads.extra_inertia, dtype=np.float64, copy=True)
    if matrix.shape != (6, 6):
        raise ValueError("extra_inertia must be a 6×6 matrix")
    matrix[np.arange(3), np.arange(3)] += dry.mass_kg
    matrix[3:, 3:] += dry.inertia_B
    time_s = step * dt_s
    if not np.isfinite([position, velocity, omega]).all():
        raise BodySolveError(step, time_s, np.inf, matrix, "nonfinite body state")
    try:
        q = unit_quaternion(attitude)
    except ValueError as error:
        raise BodySolveError(step, time_s, np.inf, matrix, "invalid attitude") from error
    if mode == "heave":
        omega = np.zeros(3)
    rhs = np.concatenate((
        _state_vector(loads.force_W, "force_W") - [0, 0, dry.mass_kg * dry.gravity_mps2],
        _state_vector(loads.moment_B, "moment_B") - np.cross(omega, dry.inertia_B @ omega),
    ))
    active = _ACTIVE[mode]
    reduced = matrix[np.ix_(active, active)]
    reduced_rhs = rhs[active]
    # Length scaling puts linear and angular rows in comparable units.
    scale = np.where(active < 3, 1.0, 1.0 / dry.characteristic_length_m)
    scaled = scale[:, None] * reduced * scale
    if not np.isfinite(scaled).all() or not np.isfinite(rhs).all():
        raise BodySolveError(step, time_s, np.inf, matrix, "nonfinite equation")
    try:
        solved = scale * np.linalg.solve(scaled, scale * reduced_rhs)
    except np.linalg.LinAlgError as error:
        raise BodySolveError(step, time_s, np.inf, matrix, str(error)) from error
    active_error = reduced @ solved - reduced_rhs
    residual = np.linalg.norm(active_error) / (
        np.linalg.norm(reduced) * np.linalg.norm(solved) + np.linalg.norm(reduced_rhs) + np.finfo(float).eps
    )
    if not np.isfinite(residual) or residual > 1e-10:
        raise BodySolveError(step, time_s, residual, matrix, "active equation failed residual check")

    acceleration = np.zeros(6)
    acceleration[active] = solved
    constraint = matrix @ acceleration - rhs
    constraint[active] = 0.0
    if not np.isfinite(constraint).all():
        raise BodySolveError(step, time_s, residual, matrix, "nonfinite reaction")
    linear, angular = acceleration[:3], acceleration[3:]
    next_body = None
    if advance:
        velocity = velocity.copy()
        if mode != "free":
            velocity[:2] = 0.0
        mid_omega = omega + 0.5 * dt_s * angular
        w, xyz = q[0], q[1:]
        derivative = np.r_[-xyz @ mid_omega, w * mid_omega + np.cross(xyz, mid_omega)]
        next_position = position + dt_s * (velocity + 0.5 * dt_s * linear)
        next_velocity = velocity + dt_s * linear
        next_omega = omega + dt_s * angular
        try:
            next_q = unit_quaternion(q + 0.5 * dt_s * derivative)
        except ValueError as error:
            raise BodySolveError(step, time_s, residual, matrix, "invalid attitude candidate") from error
        if not np.isfinite([next_position, next_velocity, next_omega]).all():
            raise BodySolveError(step, time_s, residual, matrix, "nonfinite state candidate")
        next_body = BodyState(next_position, next_velocity, next_q, next_omega)
    return BodySolution(linear, angular, constraint, float(residual), next_body, matrix, rhs)
