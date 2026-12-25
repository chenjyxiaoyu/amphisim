"""Committed numerical state owned by a single simulation run."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from amphisim.control.attitude_priority import PriorityState
from amphisim.control.load_aware import EstimateState
from amphisim.simulation.sensors import SensorState
from amphisim.core.types import BodyState, constant_array
from amphisim.propeller.transition import DirectionState
from amphisim.environment.wake_grid import WakeFrame


@dataclass(frozen=True, slots=True)
class MediumState:
    frame: WakeFrame | None = None
    weights: np.ndarray | None = None
    wake_depth: np.ndarray | None = None
    wake_target: np.ndarray | None = None
    vortex_depth: np.ndarray | None = None
    vortex_target: np.ndarray | None = None
    fractions: np.ndarray | None = None
    carried: np.ndarray | None = None
    film_wetness: np.ndarray | None = None
    section_clearance: np.ndarray | None = None

    def __post_init__(self):
        for name in ("weights", "wake_depth", "wake_target", "vortex_depth", "vortex_target",
                     "fractions", "carried", "film_wetness", "section_clearance"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, constant_array(value))


@dataclass(frozen=True, slots=True)
class DispatchState:
    controller_state: object
    held_since_s: float = 0.
    switch_runs: tuple[tuple[tuple[bool, ...], int], ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class RunState:
    body: BodyState
    shaft_speed_radps: NDArray[np.float64]
    duty: NDArray[np.float64]
    wet_reference_valid: NDArray[np.bool_]
    step: int = 0
    previous_bus_V: float | None = None
    height_integral_m_s: float = 0.0

    directions: tuple[DirectionState, ...] = ()
    hull_fraction: float | None = None
    wet_detection: NDArray[np.float64] | None = None
    medium: MediumState | None = None
    priority: PriorityState = PriorityState()
    sensor: SensorState = SensorState()
    load_estimate: EstimateState = EstimateState()
    dispatch: DispatchState | None = None
    legacy_held_since_s: float = 0.

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or not isinstance(self.step, Integral) or self.step < 0:
            raise ValueError("step must be a nonnegative integer")
        body = self.body
        object.__setattr__(self, "body", BodyState(
            constant_array(body.position_W), constant_array(body.velocity_W),
            constant_array(body.quaternion_wxyz), constant_array(body.angular_velocity_B),
        ))
        object.__setattr__(self, "shaft_speed_radps", constant_array(self.shaft_speed_radps))
        object.__setattr__(self, "duty", constant_array(self.duty))
        valid = np.asarray(self.wet_reference_valid)
        if valid.shape != (4,) or valid.dtype != np.bool_:
            raise ValueError("wet_reference_valid must have four boolean channels")
        object.__setattr__(self, "wet_reference_valid", np.frombuffer(valid.tobytes(), dtype=np.bool_))
        if self.wet_detection is not None:
            object.__setattr__(self, "wet_detection", constant_array(self.wet_detection))
