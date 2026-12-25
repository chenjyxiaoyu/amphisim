"""Compatibility bindings for historical observations and checkpoint state."""

from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256

import numpy as np

from amphisim.control.attitude_priority import PriorityState
from amphisim.control.command import AirCommand
from amphisim.control.load_aware import EstimateState
from amphisim.control.policies import LoadAwareState, pid_command, priority_evaluation
from amphisim.simulation.still_water import control_hydrostatics
from amphisim.vehicle.geometry import kinematics


@dataclass(frozen=True, slots=True)
class LegacyEvaluation:
    command: AirCommand
    weights: np.ndarray
    integral: float
    priority: PriorityState
    estimate: EstimateState
    axis: np.ndarray | None = None
    horizontal: np.ndarray | None = None
    evidence: tuple | None = None


def _nominal_hydro(model, observation):
    if model.wet_step is None:
        return 0., 0.
    body = observation.body
    return control_hydrostatics(model, kinematics(model.geometry, body), body.position_W[2])


def legacy_pid(model, state, reference, sample, wet_detection, hydro, now, estimate):
    observation = sample.observation
    if model.sensor is not None:
        wet_detection = sample.state.detection
        hydro = _nominal_hydro(model, observation)
    in_water = np.zeros(4, dtype=bool) if wet_detection is None else np.asarray(wet_detection) > .5
    table = None if model.wet_step is None else model.controller_map.table
    command, integral = pid_command(
        model.pid, observation, reference, state.height_integral_m_s, model.clock.control_period_s,
        in_water, None if table is None else table.inverse, None if table is None else table.thrust_limit, hydro,
    )
    weights = np.repeat(in_water[:, None], 2, axis=1).astype(float)
    return LegacyEvaluation(command, weights, integral, state.priority, estimate)


def legacy_priority(model, state, reference, sample, wet_detection, hydro, now, estimate):
    observation = sample.observation
    sampled = sample.stamps[1].sampled_s if sample.stamps else now
    result = priority_evaluation(
        model.priority, model.priority_command, model.load_estimator,
        observation, reference, LoadAwareState(state.priority, estimate),
        model.clock.control_period_s, now, sampled, _nominal_hydro(model, observation),
    )
    next_state = result.next_state
    return LegacyEvaluation(result.command, result.weights, state.height_integral_m_s,
                            next_state.priority, next_state.estimate, result.demand.desired_axis_W,
                            result.demand.horizontal_force_W, result.evidence)


def bind_historical_variant(model, variant):
    """Bind a named historical diagnostic without sharing its restart identity."""
    if model.control is not None or model.legacy_policy is not legacy_priority or model.model_digest is None:
        raise ValueError("historical diagnostic requires a versioned limited legacy controller")
    if variant == "loaded_feedforward":
        changes = {"priority_command": replace(model.priority_command, loaded_feedforward=True)}
    elif variant == "integral_limit_2":
        law = replace(model.priority.args[0], integral_limit=2.)
        changes = {"priority": partial(model.priority.func, law)}
    elif variant == "delay_5ms":
        changes = {"sensor": replace(model.sensor, delay_s=.005)}
    elif variant == "feedback_035":
        changes = {"priority_command": replace(model.priority_command, speed_feedback=.35)}
    else:
        raise ValueError(f"unknown historical diagnostic: {variant}")
    identity = sha256(f"{model.model_digest}:legacy-diagnostic-v1:{variant}".encode()).hexdigest()
    return replace(model, **changes, model_digest=identity, legacy_variant=variant)
