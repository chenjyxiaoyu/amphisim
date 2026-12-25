"""Values shared across the restricted, in-process controller boundary."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike

from .types import BodyState, Reference, constant_array


def _time(value, name):
    if np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(f"{name}: expected a finite real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name}: expected a finite real scalar") from error
    if not isfinite(result):
        raise ValueError(f"{name}: expected a finite real scalar")
    return result


def vector(value: ArrayLike, size: int, name: str):
    if np.iscomplexobj(value):
        raise ValueError(f"{name}: expected real values")
    result = constant_array(value)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name}: expected {size} finite values")
    return result


def duty_vector(value: ArrayLike):
    result = vector(value, 4, "duty")
    if np.any((result < 0) | (result > 1)):
        raise ValueError("duty: each value must be in [0, 1]")
    return result


def _switches(value):
    if not isinstance(value, (list, tuple, np.ndarray)) or np.shape(value) != (4,) or any(
        type(bit) not in (bool, np.bool_) for bit in value
    ):
        raise ValueError("wet switch: expected four boolean values")
    return tuple(map(bool, value))


@dataclass(frozen=True, slots=True)
class Stamp:
    sampled_s: float
    arrived_s: float

    def __post_init__(self):
        for field in ("sampled_s", "arrived_s"):
            object.__setattr__(self, field, _time(getattr(self, field), field))
        if not 0 <= self.sampled_s <= self.arrived_s:
            raise ValueError("measurement time: require 0 <= sampled_s <= arrived_s")


@dataclass(frozen=True, slots=True, eq=False)
class ControlFrame:
    now_s: float
    period_s: float
    reference: Reference
    body: BodyState
    shaft_speed_radps: ArrayLike
    wet_switch: tuple[bool, ...]
    body_time: Stamp
    shaft_time: Stamp
    switch_time: Stamp
    held_duty: ArrayLike
    held_since_s: float
    switch_runs: tuple[tuple[tuple[bool, ...], int], ...]

    def __post_init__(self):
        for field in ("now_s", "period_s", "held_since_s"):
            object.__setattr__(self, field, _time(getattr(self, field), field))
        if not (self.period_s > 0 and 0 <= self.held_since_s <= self.now_s):
            raise ValueError("invalid frame time, control period or held command time")
        if type(self.reference) is not Reference:
            raise ValueError("expected a current Reference")
        reference = self.reference
        time = _time(reference.t_s, "reference time")
        if time != self.now_s:
            raise ValueError("reference must describe the current frame time")
        object.__setattr__(self, "reference", Reference(
            time, reference.position_W, reference.velocity_W, _time(reference.yaw_rad, "reference yaw"),
        ))
        if type(self.body) is not BodyState:
            raise ValueError("expected a body measurement")
        for stamp in (self.body_time, self.shaft_time, self.switch_time):
            if type(stamp) is not Stamp or stamp.arrived_s > self.now_s:
                raise ValueError("measurement must have arrived by the decision time")
        body = BodyState(
            vector(self.body.position_W, 3, "position"),
            vector(self.body.velocity_W, 3, "velocity"),
            vector(self.body.quaternion_wxyz, 4, "quaternion"),
            vector(self.body.angular_velocity_B, 3, "angular velocity"),
        )
        if not np.isclose(np.linalg.norm(body.quaternion_wxyz), 1., rtol=0, atol=1e-8):
            raise ValueError("quaternion must have unit norm")
        shaft = vector(self.shaft_speed_radps, 4, "shaft speed")
        if np.any(shaft < 0):
            raise ValueError("shaft speed must be nonnegative")
        switches = _switches(self.wet_switch)
        try:
            runs = tuple((_switches(bits), count) for bits, count in self.switch_runs)
        except (TypeError, ValueError) as error:
            raise ValueError("expected switch runs with four switches and a length") from error
        if any(type(count) is not int or count <= 0 for _, count in runs):
            raise ValueError("switch run length must be a positive integer")
        if runs and runs[-1][0] != switches:
            raise ValueError("last switch run must match the current switch measurement")
        object.__setattr__(self, "body", body)
        object.__setattr__(self, "shaft_speed_radps", shaft)
        object.__setattr__(self, "wet_switch", switches)
        object.__setattr__(self, "held_duty", duty_vector(self.held_duty))
        object.__setattr__(self, "switch_runs", runs)


@dataclass(frozen=True, slots=True, eq=False)
class ControlDiagnostics:
    """Optional requested/allocated [T, Mx, My, Mz] and per-rotor targets."""

    requested_wrench: ArrayLike | None = None
    allocated_wrench: ArrayLike | None = None
    target_thrust_N: ArrayLike | None = None
    target_speed_radps: ArrayLike | None = None
    limited: ArrayLike | None = None
    load_weights: ArrayLike | None = None
    allocation_stage: int | None = None
    thrust_limit_N: ArrayLike | None = None
    yaw_degenerate: bool = False
    candidate_bus_V: float = 0.
    candidate_current_A: ArrayLike | None = None
    inverse_requested_thrust_N: ArrayLike | None = None
    target_thrust_clipped: ArrayLike | None = None
    desired_axis_W: ArrayLike | None = None
    horizontal_force_W: ArrayLike | None = None
    load_evidence: tuple | None = None

    def __post_init__(self):
        if self.requested_wrench is not None:
            object.__setattr__(self, "requested_wrench", vector(self.requested_wrench, 4, "requested_wrench"))
        if self.allocated_wrench is not None:
            object.__setattr__(self, "allocated_wrench", vector(self.allocated_wrench, 4, "allocated_wrench"))
        if self.target_thrust_N is not None:
            object.__setattr__(self, "target_thrust_N", vector(self.target_thrust_N, 4, "target_thrust_N"))
        if self.target_speed_radps is not None:
            object.__setattr__(self, "target_speed_radps", vector(self.target_speed_radps, 4, "target_speed_radps"))
        if self.thrust_limit_N is not None:
            object.__setattr__(self, "thrust_limit_N", vector(self.thrust_limit_N, 4, "thrust_limit_N"))
        if self.candidate_current_A is not None:
            object.__setattr__(self, "candidate_current_A", vector(self.candidate_current_A, 4, "candidate_current_A"))
        if self.inverse_requested_thrust_N is not None:
            object.__setattr__(self, "inverse_requested_thrust_N", vector(self.inverse_requested_thrust_N, 4, "inverse_requested_thrust_N"))
        if self.desired_axis_W is not None:
            object.__setattr__(self, "desired_axis_W", vector(self.desired_axis_W, 3, "desired_axis_W"))
        if self.horizontal_force_W is not None:
            object.__setattr__(self, "horizontal_force_W", vector(self.horizontal_force_W, 2, "horizontal_force_W"))
        if self.target_thrust_clipped is not None:
            object.__setattr__(self, "target_thrust_clipped", _switches(self.target_thrust_clipped))
        if self.load_evidence is not None:
            evidence = tuple(np.frombuffer(np.asarray(item).tobytes(), dtype=np.asarray(item).dtype)
                             .reshape(np.shape(item)) for item in self.load_evidence)
            object.__setattr__(self, "load_evidence", evidence)
        if self.limited is not None:
            object.__setattr__(self, "limited", _switches(self.limited))
        if self.load_weights is not None:
            weights = constant_array(self.load_weights)
            if weights.shape != (4, 2) or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
                raise ValueError("load_weights: expected four thrust and torque weights in [0, 1]")
            object.__setattr__(self, "load_weights", weights)


@dataclass(frozen=True, slots=True)
class ControlStatus:
    """Small public summary of the controller state at a sample boundary."""

    height_integral: float = 0.
    xy_integral: tuple[float, float] = (0., 0.)
    engagement: float = 0.
    recovering: bool = False
    priority_active: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class Decision:
    duty: ArrayLike
    next_state: object
    diagnostics: ControlDiagnostics | None = None

    def __post_init__(self):
        object.__setattr__(self, "duty", duty_vector(self.duty))
        if self.diagnostics is not None and type(self.diagnostics) is not ControlDiagnostics:
            raise ValueError("invalid control diagnostics")
