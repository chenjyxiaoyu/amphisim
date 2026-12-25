"""One sensor and command schedule for restricted and historical control."""

from dataclasses import dataclass
from math import tau

import numpy as np

from amphisim.control.command import AirCommand
from amphisim.control.attitude_priority import PriorityState
from amphisim.control.load_aware import EstimateState
from amphisim.control.observations import Observation, ObservationTimeout
from amphisim.core.control_port import ControlFrame, Decision, Stamp
from amphisim.simulation.clocks import ClockState
from amphisim.simulation.sensors import SensorState
from amphisim.simulation.state import DispatchState
from amphisim.simulation.still_water import control_hydrostatics
from amphisim.vehicle.geometry import kinematics


@dataclass(frozen=True, slots=True)
class ScheduledCommand:
    duty: np.ndarray
    sensor: SensorState
    observation: Observation | None
    switches: tuple[bool, ...] | None
    stamps: tuple[Stamp | None, ...]
    source: str
    extended: bool
    updated: bool = False
    command: AirCommand | None = None
    dispatch: DispatchState | None = None
    frame: ControlFrame | None = None
    decision: Decision | None = None
    integral: float = 0.
    priority: PriorityState = PriorityState()
    estimate: EstimateState = EstimateState()
    weights: np.ndarray | None = None
    axis: np.ndarray | None = None
    horizontal: np.ndarray | None = None
    evidence: tuple | None = None
    held_since_s: float = 0.

    @property
    def recovering(self):
        priority = getattr(self.dispatch.controller_state, "priority", None) if self.dispatch else None
        return (self.priority if priority is None else priority).recovering


def _measure(model, state, clearance, now):
    observation = None
    switches = None
    stamps = ()
    sensor = state.sensor
    if model.sensor is None:
        return model.air_step.observe(state.body, state.shaft_speed_radps), None, (), sensor
    sensor = model.sensor.sample_clearance(
        sensor, state.step, model.clock.dt_s, state.body, state.shaft_speed_radps,
        clearance, model.wet_detection_alpha,
    )
    if isinstance(sensor, ClockState):
        channels = {p.channel: p for p in sensor.latest}
        stamps = tuple(
            Stamp(channels[name].stamp, min(now, channels[name].arrival)) if name in channels else None
            for name in ("imu", "rpm", "switch")
        )
    if sensor.available is not None:
        available = sensor.available
        observation, switches = available.observation, available.wet_switch
        if not isinstance(sensor, ClockState):
            stamp = Stamp(available.time_s, min(now, available.time_s + model.sensor.delay_s))
            stamps = (stamp,) * 3
    if model.control is not None and model.wet_step is not None:
        deadline = model.control.registration.shaft_deadline_s
        shaft = stamps[1] if stamps else None
        sampled = 0. if shaft is None else shaft.sampled_s
        if deadline is not None and now - sampled > deadline + 1e-12:
            raise ObservationTimeout(f"shaft expired at {now:g} s (sampled at {sampled:g} s)")
    return observation, switches, stamps, sensor


def _archive_command(decision):
    info = decision.diagnostics
    if info is None or info.target_thrust_N is None or info.target_speed_radps is None:
        return None
    allocated = info.requested_wrench is not None and info.allocated_wrench is not None
    return AirCommand(
        decision.duty, info.target_thrust_N, info.target_speed_radps * (60 / tau),
        np.zeros(4, dtype=bool) if info.limited is None else np.asarray(info.limited),
        info.requested_wrench if allocated else None, info.allocated_wrench if allocated else None,
        info.thrust_limit_N if info.thrust_limit_N is not None else np.zeros(4),
        allocation_stage=0 if info.allocation_stage is None else info.allocation_stage,
        yaw_degenerate=info.yaw_degenerate, candidate_bus_V=info.candidate_bus_V,
        candidate_current_A=info.candidate_current_A if info.candidate_current_A is not None else np.zeros(4),
        target_thrust_clipped=None if info.target_thrust_clipped is None else np.asarray(info.target_thrust_clipped),
        inverse_requested_thrust_N=info.inverse_requested_thrust_N,
    )


def _append_run(runs, switches):
    if switches is None:
        return runs
    if runs and runs[-1][0] == switches:
        return (*runs[:-1], (switches, runs[-1][1] + 1))
    return (*runs, (switches, 1))


def _research(model, state, reference, now, ready, observation, switches, stamps, sensor):
    current = state.dispatch
    if current is None:
        raise ValueError("research dispatch requires initialized controller state")
    runs = _append_run(current.switch_runs, switches)
    if not ready:
        return ScheduledCommand(
            state.duty, sensor, observation, switches, stamps,
            "waiting" if observation is None else "hold", True,
            dispatch=DispatchState(current.controller_state, current.held_since_s, runs),
            held_since_s=current.held_since_s,
        )
    try:
        frame = ControlFrame(
            now, model.clock.control_period_s, reference, observation.body, observation.shaft_speed_radps,
            switches, *stamps, state.duty, current.held_since_s, runs,
        )
        decision = model.control.compute(frame, current.controller_state)
        command = _archive_command(decision)
    except Exception as error:
        if getattr(error, "channel", None) is not None:
            raise
        raise ControlDispatchError(str(error)) from error
    since = current.held_since_s if np.array_equal(decision.duty, state.duty) else now
    info = decision.diagnostics
    return ScheduledCommand(
        decision.duty, sensor, observation, switches, stamps, "controller", True,
        True, command, DispatchState(decision.next_state, since), frame, decision,
        weights=None if info is None else info.load_weights,
        axis=None if info is None else info.desired_axis_W,
        horizontal=None if info is None else info.horizontal_force_W,
        evidence=None if info is None else info.load_evidence,
        held_since_s=since,
    )


class ControlDispatchError(RuntimeError):
    channel = "controller"


def _historical(model, state, reference, now, ready, observation, switches, stamps, sensor,
                wet_detection, buoyancy_N, added_mass):
    """Keep historical privileged inputs and test injection inside this adapter."""
    closed = model.pid is not None or model.priority is not None
    extended = model.priority is not None or model.sensor is not None
    estimate = state.load_estimate
    if model.load_estimator is not None and not estimate.commands:
        estimate = estimate.issue(now, state.duty)
    values = dict(integral=state.height_integral_m_s, priority=state.priority, estimate=estimate)
    if not closed or not ready:
        duty = state.duty if closed else model.air_step.command(state.duty)
        source = "fixed" if not closed else "waiting" if observation is None else "hold"
        return ScheduledCommand(duty, sensor, observation, switches, stamps, source, extended, **values)

    wet = model.wet_step is not None
    period = model.clock.control_period_s
    if wet and (model.priority is not None or model.sensor is not None):
        points = kinematics(model.geometry, observation.body)
        buoyancy_N, added_mass = control_hydrostatics(model, points, observation.body.position_W[2])
    try:
        if model.priority is not None:
            if model.load_estimator is not None:
                weights, estimate, evidence = model.load_estimator.update(
                    estimate, now, stamps[1].sampled_s if stamps else now, observation, period)
            else:
                weights, evidence = np.zeros((4, 2)), None
            demand = model.priority(observation, reference, state.priority, period,
                                    buoyancy_N=buoyancy_N, added_mass_kg=added_mass)
            command = model.priority_command.compute(demand, observation.shaft_speed_radps, weights)
            values.update(priority=demand.feedback(float(command.thrust_N.sum())),
                          axis=demand.desired_axis_W, horizontal=demand.horizontal_force_W,
                          evidence=evidence,
                          estimate=estimate if model.load_estimator is None else estimate.issue(now, command.duty))
        else:
            detection = wet_detection if model.sensor is None else sensor.detection
            in_water = np.zeros(4, dtype=bool) if detection is None else np.asarray(detection) > .5
            weights = np.repeat(in_water[:, None], 2, axis=1).astype(float)
            options = {}
            if wet:
                table = model.controller_map.table
                options = dict(buoyancy_N=buoyancy_N, added_mass_kg=added_mass,
                               inverse=lambda thrust: table.inverse(thrust, in_water),
                               max_thrust_N=table.thrust_limit(in_water))
            command, integral = model.pid(observation, reference, state.height_integral_m_s, period, **options)
            values.update(integral=integral)
    except Exception as error:
        if getattr(error, "channel", None) is not None:
            raise
        raise ControlDispatchError(str(error)) from error
    return ScheduledCommand(command.duty, sensor, observation, switches, stamps, "controller", extended,
                            True, command, weights=weights, **values)


def schedule(model, state, reference, clearance, wet_detection, buoyancy_N, added_mass):
    """Evaluate the current sample without publishing any state."""
    now = model.clock.time_s(state.step)
    observation, switches, stamps, sensor = _measure(model, state, clearance, now)
    ready = state.step % model.clock.control_stride == 0 and observation is not None
    if model.control is not None:
        return _research(model, state, reference, now, ready, observation, switches, stamps, sensor)
    return _historical(model, state, reference, now, ready, observation, switches, stamps, sensor,
                       wet_detection, buoyancy_N, added_mass)
