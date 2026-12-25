"""Independent PID and load-aware decisions over the restricted control port."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import isfinite, tau
from typing import Protocol

import numpy as np

from amphisim.core.control_port import ControlDiagnostics, ControlFrame, ControlStatus, Decision, duty_vector
from .attitude_priority import PriorityState
from .command import AirCommand, PriorityCommandMap
from .controller import AirPID
from .load_aware import EstimateState, RotorLoadEstimator
from .observations import Observation, filtered_wet


@dataclass(frozen=True, slots=True)
class PIDState:
    integral: float = 0.
    detection: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class LoadAwareState:
    priority: PriorityState = PriorityState()
    estimate: EstimateState = EstimateState()


class PriorityLaw(Protocol):
    def request(self, observation, reference, state, dt, *, buoyancy_N, added_mass_kg): ...


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    """Detailed actuation diagnostics before projecting onto the public decision."""

    command: AirCommand
    next_state: PIDState | LoadAwareState
    weights: np.ndarray
    demand: object | None = None
    evidence: tuple | None = None
    estimate_before_issue: EstimateState | None = None

    def decision(self):
        command = self.command
        return Decision(command.duty, self.next_state, ControlDiagnostics(
            command.requested_wrench, command.achieved_wrench, command.thrust_N,
            command.rpm * (tau / 60), command.limited, self.weights, command.allocation_stage,
            thrust_limit_N=command.thrust_limit, yaw_degenerate=command.yaw_degenerate,
            candidate_bus_V=command.candidate_bus_V, candidate_current_A=command.candidate_current_A,
            inverse_requested_thrust_N=command.inverse_requested_thrust_N,
            target_thrust_clipped=command.target_thrust_clipped,
            desired_axis_W=None if self.demand is None else self.demand.desired_axis_W,
            horizontal_force_W=None if self.demand is None else self.demand.horizontal_force_W,
            load_evidence=self.evidence,
        ))


def pid_command(compute, observation, reference, integral, period, weights, inverse, maximum, hydro):
    options = {}
    if inverse is not None:
        options = dict(buoyancy_N=hydro[0], added_mass_kg=hydro[1],
                       inverse=lambda thrust: inverse(thrust, weights),
                       max_thrust_N=maximum(weights))
    return compute(observation, reference, integral, period, **options)


@dataclass(frozen=True, slots=True)
class PIDPolicy:
    law: AirPID
    wet_alpha: float
    hydrostatics: Callable | None = None
    inverse: Callable | None = None
    maximum: Callable | None = None

    def initial_state(self, initial_duty, start_s):
        return PIDState()

    def evaluate(self, frame: ControlFrame, state: PIDState) -> PolicyEvaluation:
        detection = state.detection
        for switches, count in frame.switch_runs:
            for _ in range(count):
                detection = filtered_wet(detection, switches, self.wet_alpha)
        if detection is None:
            detection = filtered_wet(None, frame.wet_switch, self.wet_alpha)
        wet = np.asarray(detection) > .5 if self.inverse is not None else np.zeros(4, dtype=bool)
        obs = Observation(frame.body, frame.shaft_speed_radps)
        hydro = self.hydrostatics(frame.body) if self.hydrostatics is not None else (0., 0.)
        command, integral = pid_command(self.law.compute, obs, frame.reference, state.integral,
                                        frame.period_s, wet, self.inverse, self.maximum, hydro)
        return PolicyEvaluation(command, PIDState(integral, tuple(map(float, detection))),
                                np.repeat(wet[:, None], 2, axis=1).astype(float))

    def compute(self, frame: ControlFrame, state: PIDState) -> Decision:
        return self.evaluate(frame, state).decision()


@dataclass(frozen=True, slots=True)
class LoadAwarePolicy:
    law: PriorityLaw
    command_map: PriorityCommandMap
    estimator: RotorLoadEstimator | None = None
    hydrostatics: Callable | None = None

    def initial_state(self, initial_duty, start_s):
        estimate = EstimateState()
        if self.estimator is not None:
            estimate = estimate.issue(start_s, initial_duty)
        return LoadAwareState(estimate=estimate)

    def evaluate(self, frame: ControlFrame, state: LoadAwareState) -> PolicyEvaluation:
        obs = Observation(frame.body, frame.shaft_speed_radps)
        hydro = self.hydrostatics(frame.body) if self.hydrostatics is not None else (0., 0.)
        return priority_evaluation(
            self.law.request, self.command_map, self.estimator, obs, frame.reference,
            state, frame.period_s, frame.now_s, frame.shaft_time.sampled_s, hydro,
        )

    def compute(self, frame: ControlFrame, state: LoadAwareState) -> Decision:
        return self.evaluate(frame, state).decision()


def priority_evaluation(request, command_map, estimator, observation, reference,
                        state, period, now, sampled, hydro):
    estimate, evidence = state.estimate, None
    if estimator is None:
        weights = np.zeros((4, 2))
    else:
        weights, estimate, evidence = estimator.update(estimate, now, sampled, observation, period)
    demand = request(observation, reference, state.priority, period,
                     buoyancy_N=hydro[0], added_mass_kg=hydro[1])
    command = command_map.compute(demand, observation.shaft_speed_radps, weights)
    priority = demand.feedback(float(command.thrust_N.sum()))
    following = estimate if estimator is None else estimate.issue(now, command.duty)
    return PolicyEvaluation(command, LoadAwareState(priority, following), weights, demand, evidence, estimate)


def pid_status(state):
    return ControlStatus(height_integral=state.integral)


def priority_status(state):
    return ControlStatus(state.height_integral, state.xy_integral, state.engagement,
                         state.recovering, priority_active=True)


def load_aware_status(state):
    return priority_status(state.priority)


def _number(value):
    if not isinstance(value, (float, int, np.floating)) or type(value) is bool or not isfinite(value):
        raise ValueError("controller state requires finite numbers")
    return float(value)


def _vector(values, size):
    result = tuple(map(_number, values))
    if len(result) != size:
        raise ValueError("invalid controller state vector size")
    return result


def decode_pid(data):
    if not isinstance(data, dict) or set(data) != {"integral", "detection"}:
        raise ValueError("invalid PID state fields")
    detection = None if data["detection"] is None else _vector(data["detection"], 4)
    if detection is not None and any(not 0 <= value <= 1 for value in detection):
        raise ValueError("invalid PID wet detection state")
    return PIDState(_number(data["integral"]), detection)


def decode_load_aware(data):
    if not isinstance(data, dict) or set(data) != {"priority", "estimate"}:
        raise ValueError("invalid load_aware state fields")
    priority, estimate = data["priority"], data["estimate"]
    if not isinstance(priority, dict) or set(priority) != {
        "height_integral", "xy_integral", "recovering", "engagement"
    } or not isinstance(estimate, dict) or set(estimate) != {"stamp", "speed", "commands", "weights"}:
        raise ValueError("invalid load_aware state fields")
    recovering = priority["recovering"]
    engagement = _number(priority["engagement"])
    if type(recovering) is not bool or not 0 <= engagement <= 1:
        raise ValueError("invalid recovery state")
    law = PriorityState(_number(priority["height_integral"]), _vector(priority["xy_integral"], 2),
                        recovering, engagement)
    stamp = None if estimate["stamp"] is None else _number(estimate["stamp"])
    speed = _vector(estimate["speed"], 0 if stamp is None else 4)
    weights = tuple(_vector(row, 2) for row in estimate["weights"])
    commands = tuple((_number(time), tuple(map(float, duty_vector(duty))))
                     for time, duty in estimate["commands"])
    if (len(weights) != (0 if stamp is None else 4) or (stamp is not None and stamp < 0)
            or any(value < 0 for value in speed)
            or any(not 0 <= value <= 1 for row in weights for value in row)
            or any(time < 0 for time, _ in commands)
            or any(a[0] >= b[0] for a, b in zip(commands, commands[1:]))):
        raise ValueError("invalid estimator state")
    return LoadAwareState(law, EstimateState(stamp, speed, commands, weights))


def encode_state(state):
    return asdict(state)
