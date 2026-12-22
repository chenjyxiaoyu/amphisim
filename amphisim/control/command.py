"""Control commands available to the simulation scheduler."""

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt, tau

import numpy as np
from numpy.typing import NDArray

from amphisim.core.types import constant_array


def hold_duty(held_duty: NDArray[np.float64]) -> NDArray[np.float64]:
    """Use the externally selected fixed command for the current interval."""
    return held_duty


@dataclass(frozen=True, slots=True)
class AirCommand:
    duty: NDArray[np.float64]
    thrust_N: NDArray[np.float64]
    rpm: NDArray[np.float64]
    limited: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class AirCommandMap:
    """Translate thrust to a steady command within the motor and bus envelope."""

    inverse: Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]]
    max_thrust_N: float
    ke_kt: NDArray[np.float64]
    resistance: NDArray[np.float64]
    idle_current: NDArray[np.float64]
    limit_current: NDArray[np.float64]
    esc_gain: NDArray[np.float64]
    open_circuit_V: float
    battery_resistance: float
    loaded_feedforward: bool = True

    def compute(self, requested: NDArray[np.float64], *, inverse=None, max_thrust_N=None) -> AirCommand:
        inverse = self.inverse if inverse is None else inverse
        maximum = self.max_thrust_N if max_thrust_N is None else max_thrust_N
        target = np.clip(requested, 0, maximum)

        def candidate(thrust):
            rpm, torque = inverse(thrust)
            current = np.where(thrust > 0, torque / self.ke_kt + self.idle_current, 0)
            voltage = (self.ke_kt * rpm * (tau / 60) + self.resistance * current) / self.esc_gain
            discriminant = self.open_circuit_V**2 - 4 * self.battery_resistance * float(voltage @ current)
            if discriminant < 0 or np.any(current > self.limit_current):
                return None
            bus = 0.5 * (self.open_circuit_V + sqrt(discriminant))
            if bus <= 0 or np.any(voltage > bus):
                return None
            return rpm, voltage / (bus if self.loaded_feedforward else self.open_circuit_V)

        adopted = target
        solution = candidate(target)
        if solution is None:
            lo, hi = 0.0, 1.0
            adopted = np.zeros(4)
            solution = (np.zeros(4), np.zeros(4))
            for _ in range(24):
                scale = (lo + hi) * 0.5
                trial = scale * target
                feasible = candidate(trial)
                if feasible is None:
                    hi = scale
                else:
                    lo, adopted, solution = scale, trial, feasible
        rpm, duty = solution
        return AirCommand(constant_array(duty), adopted, rpm, adopted != requested)
