"""Control commands available to the simulation scheduler."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import sqrt, tau

import numpy as np
from numpy.typing import NDArray

from amphisim.control.allocation import PriorityAllocation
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
    requested_wrench: np.ndarray | None = None
    achieved_wrench: np.ndarray | None = None
    thrust_limit: np.ndarray | None = None
    allocation_stage: int = 0
    yaw_degenerate: bool = False
    candidate_bus_V: float = 0.
    candidate_current_A: np.ndarray | None = None
    target_thrust_clipped: np.ndarray | None = None
    inverse_requested_thrust_N: np.ndarray | None = None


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
        return AirCommand(constant_array(duty), adopted, rpm, adopted != requested,
                          target_thrust_clipped=target != requested, inverse_requested_thrust_N=requested)


@dataclass(frozen=True, slots=True)
class PriorityCommandMap:
    rpm_grid: np.ndarray
    thrust_rows: np.ndarray
    torque_rows: np.ndarray
    electrical: AirCommandMap
    allocation: PriorityAllocation
    speed_feedback: float
    loaded_feedforward: bool

    coordinate: Callable = lambda value: value
    speed_from_coordinate: Callable = lambda value: value
    coordinate_grid: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "coordinate_grid", constant_array(self.coordinate(self.rpm_grid)))

    def compute(self, demand, speed, weights):
        electrical = self.electrical
        rpm_grid = self.rpm_grid
        thrust = self.thrust_rows[0] + weights[:, :1] * (self.thrust_rows[1] - self.thrust_rows[0])
        torque = self.torque_rows[0] + weights[:, 1:] * (self.torque_rows[1] - self.torque_rows[0])
        gain, k, resistance = electrical.esc_gain, electrical.ke_kt, electrical.resistance
        voc, rb = electrical.open_circuit_V, electrical.battery_resistance
        currents = torque / k[:, None] + electrical.idle_current[:, None]
        required = (k[:, None] * rpm_grid * (tau / 60) + resistance[:, None] * currents) / gain[:, None]
        allowed = (currents <= electrical.limit_current[:, None]) & (required <= voc - 4 * rb * currents)
        limits = np.max(np.where(allowed, thrust, 0.), axis=1)
        actual_rpm = speed * (60 / tau)
        def interpolate(values, x, rows):
            return np.array([np.interp(value, nodes, row) for value, nodes, row in zip(values, x, rows, strict=True)])
        grid = np.broadcast_to(self.coordinate_grid, thrust.shape)
        actual_thrust = interpolate(self.coordinate(actual_rpm), grid, thrust)
        actual_torque = interpolate(self.coordinate(actual_rpm), grid, torque)
        yaw_slope = np.divide(actual_torque, actual_thrust, out=torque[:, -1] / thrust[:, -1], where=actual_thrust >= 1e-6)

        def candidate(target):
            coordinate = interpolate(target, thrust, grid)
            rpm = self.speed_from_coordinate(coordinate)
            q = interpolate(coordinate, grid, torque)
            current = np.where(target > 0, q / k + electrical.idle_current, 0.)
            voltage = (k * rpm * (tau / 60) + resistance * current) / gain
            discriminant = voc**2 - 4 * rb * float(voltage @ current)
            if discriminant < 0 or np.any(current > electrical.limit_current):
                return None
            bus = .5 * (voc + sqrt(discriminant))
            if np.any(voltage > bus):
                return None
            feedback = self.speed_feedback * k * (rpm * (tau / 60) - speed) / gain
            duty = np.where(target > 0, (voltage + feedback) / (bus if self.loaded_feedforward else voc), 0.)
            return rpm, q, duty, bus, current

        requested = np.r_[demand.thrust_N, demand.moment_B]
        trial = requested.copy()
        target, degenerate = self.allocation.mix(trial[0], trial[1:], limits, yaw_slope)
        solution = candidate(target)
        stage = 0
        if solution is None:
            for stage, indices in enumerate(((3,), (0,), (1, 2)), start=1):
                for numerator in range(15, -1, -1):
                    trial[list(indices)] = requested[list(indices)] * (numerator / 16)
                    target, degenerate = self.allocation.mix(trial[0], trial[1:], limits, yaw_slope)
                    solution = candidate(target)
                    if solution is not None:
                        break
                if solution is not None:
                    break
        if solution is None or (not limits.any() and requested.any()):
            target = np.zeros(4)
            solution = (target, target, target, voc, target)
            stage = 4
        rpm, q, duty, bus, current = solution
        achieved = self.allocation.wrench(target, q)
        limited = ((duty < 0.) | (duty > 1.) |
                   (stage > 0 or not np.allclose(achieved, requested, atol=1e-7, rtol=0)))
        return AirCommand(constant_array(np.clip(duty, 0., 1.)), target, rpm, limited, requested, achieved, limits,
                          stage, degenerate, bus, current,
                          (target < thrust[:, 0]) | (target > thrust[:, -1]), target)
