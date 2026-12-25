"""Values shared across the restricted, in-process controller boundary."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike

from .types import BodyState, Reference, constant_array


def vector(value: ArrayLike, size: int, name: str):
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
    if len(value) != 4 or any(type(bit) not in (bool, np.bool_) for bit in value):
        raise ValueError("wet switch: expected four boolean values")
    return tuple(map(bool, value))


@dataclass(frozen=True, slots=True)
class Stamp:
    sampled_s: float
    arrived_s: float

    def __post_init__(self):
        if not all(map(isfinite, (self.sampled_s, self.arrived_s))) or not (
            0 <= self.sampled_s <= self.arrived_s
        ):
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
        if not all(map(isfinite, (self.now_s, self.period_s, self.held_since_s))) or not (
            self.period_s > 0 and 0 <= self.held_since_s <= self.now_s
        ):
            raise ValueError("invalid frame time, control period or held command time")
        if type(self.reference) is not Reference or self.reference.t_s != self.now_s:
            raise ValueError("reference must describe the current frame time")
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
        runs = tuple((_switches(bits), count) for bits, count in self.switch_runs)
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
class Decision:
    duty: ArrayLike
    next_state: object

    def __post_init__(self):
        object.__setattr__(self, "duty", duty_vector(self.duty))
