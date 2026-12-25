"""Versioned, portable snapshots of the next sample to evaluate."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np

from amphisim.control.attitude_priority import PriorityState
from amphisim.control.load_aware import EstimateState
from amphisim.simulation.clocks import ClockSensor, ClockState, accept
from amphisim.control.observations import Observation
from amphisim.simulation.sensors import Measurement, SensorState
from amphisim.core.control_port import duty_vector, vector
from amphisim.core.types import BodyState
from amphisim.environment.wake_grid import WakeFrame
from amphisim.propeller.transition import DirectionState
from amphisim.results.six_dof import json_ready
from amphisim.simulation.state import DispatchState, MediumState, RunState


@dataclass(frozen=True, slots=True)
class Checkpoint:
    model_digest: str
    state: RunState
    controller: dict | None = None


def capture(model, state):
    controller = None if state.dispatch is None else model.control.encode_state(state.dispatch.controller_state)
    return Checkpoint(model.model_digest, state, controller)

def restore(model, checkpoint: Checkpoint) -> RunState:
    """Require full model identity and valid committed clock and wet state."""
    if model.model_digest is None or checkpoint.model_digest != model.model_digest:
        raise ValueError("checkpoint model digest does not match the prepared model")
    state = checkpoint.state
    if state.step > model.clock.intervals:
        raise ValueError("checkpoint step exceeds the physical clock")
    if model.control is not None:
        _validate_physical_state(state)
        _validate_sensor(model, state)
        dispatch = state.dispatch
        last = model.clock.time_s(max(0, state.step - 1))
        if (dispatch is None or not 0 <= dispatch.held_since_s <= last
                or sum(count for _, count in dispatch.switch_runs) > state.step):
            raise ValueError("invalid committed research dispatch state")
        payload = checkpoint.controller
        if payload is None:
            payload = model.control.encode_state(dispatch.controller_state)
        controller_state = model.control.decode_state(payload)
        state = replace(state, dispatch=replace(dispatch, controller_state=controller_state))
        if model.wet_step is None:
            if state.step > model.clock.intervals or state.directions or state.medium is not None:
                raise ValueError("invalid dry checkpoint state")
            return state
    elif model.wet_step is None or state.dispatch is not None:
        raise ValueError("checkpoint requires a versioned crossing model")
    detection = state.wet_detection
    if (state.step > model.clock.intervals or len(state.directions) != 4
        or detection is None or detection.shape != (4,) or not np.all((0 <= detection) & (detection <= 1))
        or state.shaft_speed_radps.shape != (4,) or not np.all(np.isfinite(state.shaft_speed_radps))
        or np.any(state.shaft_speed_radps < 0) or state.duty.shape != (4,)
        or not np.all((0 <= state.duty) & (state.duty <= 1))
        or state.previous_bus_V is None or not np.isfinite(state.previous_bus_V) or state.previous_bus_V < 0
        or not np.isfinite(state.height_integral_m_s)):
        raise ValueError("invalid committed checkpoint state")
    previous_time = model.clock.time_s(state.step - 1) if state.step else None
    estimate = state.load_estimate
    if model.load_estimator is None and (estimate.stamp is not None or estimate.commands):
        raise ValueError("unexpected load estimator state")
    if estimate.stamp is not None:
        speed, weights = np.asarray(estimate.speed), np.asarray(estimate.weights)
        if (previous_time is None or not 0 <= estimate.stamp <= previous_time + 1e-12
                or speed.shape != (4,) or not np.isfinite(speed).all() or np.any(speed < 0)
                or weights.shape != (4, 2) or not np.all((weights >= 0) & (weights <= 1))):
            raise ValueError("invalid load estimator checkpoint measurement")
    times = [time for time, _ in estimate.commands]
    if times and (previous_time is None or not 0 <= times[0] <= times[-1] <= previous_time + 1e-12
                  or np.any(np.diff(times) <= 0)
                  or any(np.shape(duty) != (4,) or not np.all((np.asarray(duty) >= 0) &
                             (np.asarray(duty) <= 1)) for _, duty in estimate.commands)):
        raise ValueError("invalid load estimator checkpoint command history")

    for direction in state.directions:
        if ((direction.samples[-1][0] if direction.samples else None) != previous_time
            or direction.direction not in {"undecided", "entering", "exiting"}
            or direction.pending not in {"undecided", "entering", "exiting"}):
            raise ValueError("checkpoint direction samples do not match the committed clock")
    if (state.hull_fraction is None) != (state.step == 0) or (
        state.hull_fraction is not None and not 0 <= state.hull_fraction <= 1
    ):
        raise ValueError("checkpoint hull state does not match the committed clock")
    water, medium = model.wet_step.water, state.medium
    if water is None and model.wet_step.directional_memory is not None:
        if state.step == 0 and medium is None:
            return state
        weights = None if medium is None else medium.weights
        if (weights is None or weights.shape != (4, 2) or not np.isfinite(weights).all()
            or np.any((weights < 0) | (weights > 1))):
            raise ValueError("invalid checkpoint directional memory")
        if any(getattr(medium, field) is not None for field in
               ("frame", "wake_depth", "wake_target", "vortex_depth", "vortex_target",
                "fractions", "carried", "film_wetness", "section_clearance")):
            raise ValueError("unexpected wave state in a static-water checkpoint")
        return state
    if (water is None) != (medium is None):
        raise ValueError("checkpoint medium state does not match the prepared model")
    if medium is not None:
        for value in (medium.wake_depth, medium.wake_target, medium.vortex_depth, medium.vortex_target):
            if value is None or value.shape != (4,) or not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError("invalid checkpoint depression state")
        sections = len(model.geometry.section_ids)
        for value, shape, maximum in (
            (medium.weights, (4, 2), 1), (medium.fractions, (sections,), 1),
            (medium.carried, (sections,), np.inf), (medium.film_wetness, (4,), 1),
        ):
            if ((value is None) != (state.step == 0) or (value is not None and (
                value.shape != shape or not np.isfinite(value).all() or np.any((value < 0) | (value > maximum))
            ))):
                raise ValueError("invalid checkpoint water or film memory")
        local = medium.section_clearance
        if (local is None and water.background_rate and state.step
            or local is not None and (local.shape != (sections,) or not np.isfinite(local).all())):
            raise ValueError("invalid checkpoint section clearance")
        frame, grid = medium.frame, water.grid
        if (frame is None) != (grid is None):
            raise ValueError("checkpoint wake frame does not match model")
        if frame is not None:
            stride = model.clock.wake_stride
            if (type(frame.step) is not int or frame.step != state.step // stride * stride
                or frame.center_m.shape != (2,) or frame.eta_m.shape != grid.damping.shape
                or frame.rate_mps.shape != frame.eta_m.shape or frame.pending_head_m.shape != (4,)
                or not all(np.isfinite(x).all() for x in (frame.center_m, frame.eta_m, frame.rate_mps, frame.pending_head_m))
                or np.any(frame.pending_head_m < 0) or (frame.step == state.step and np.any(frame.pending_head_m))):
                raise ValueError("invalid checkpoint wake clock or frame arrays")
    return state


def _validate_physical_state(state):
    body = state.body
    vector(body.position_W, 3, "checkpoint position")
    vector(body.velocity_W, 3, "checkpoint velocity")
    vector(body.angular_velocity_B, 3, "checkpoint angular velocity")
    quaternion = vector(body.quaternion_wxyz, 4, "checkpoint quaternion")
    speed = vector(state.shaft_speed_radps, 4, "checkpoint shaft speed")
    duty_vector(state.duty)
    if (not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-8, rtol=0)
            or np.any(speed < 0) or state.previous_bus_V is None
            or not np.isfinite(state.previous_bus_V) or state.previous_bus_V < 0):
        raise ValueError("invalid committed physical state")


def _validate_sensor(model, state):
    sensor = state.sensor
    last = model.clock.time_s(state.step - 1) if state.step else -model.clock.dt_s
    if sensor.detection is not None:
        detection = vector(sensor.detection, 4, "checkpoint switch filter")
        if np.any((detection < 0) | (detection > 1)):
            raise ValueError("invalid checkpoint switch filter")
    if isinstance(sensor, ClockState):
        if not isinstance(model.sensor, ClockSensor) or len({p.channel for p in sensor.latest}) != len(sensor.latest):
            raise ValueError("checkpoint sensor protocol mismatch")
        for packet in sensor.latest:
            accept(packet, None, last)
        for packet in sensor.queue:
            accept(packet, None, packet.arrival)
            if packet.stamp > last or packet.arrival <= last + 1e-12:
                raise ValueError("queued packet is outside the committed sensor clock")
        vector(sensor.gyro_bias, 3, "checkpoint gyro bias")
        if sensor.latch and (len(sensor.latch) != 4 or any(type(bit) is not bool for bit in sensor.latch)):
            raise ValueError("invalid checkpoint switch latch")
    else:
        if isinstance(model.sensor, ClockSensor) and state.step:
            raise ValueError("checkpoint sensor protocol mismatch")
        delay = model.sensor.delay_s
        previous = -1. if sensor.available is None else sensor.available.time_s
        if sensor.available is not None and not 0 <= previous <= last - delay + 1e-12:
            raise ValueError("available measurement is outside the committed sensor clock")
        for packet in sensor.pending:
            if not previous < packet.time_s <= last or packet.time_s + delay <= last + 1e-12:
                raise ValueError("pending measurement is outside the committed sensor clock")
            previous = packet.time_s


def checkpoint_snapshot(checkpoint: Checkpoint) -> dict:
    state = checkpoint.state
    fields = asdict(replace(state, dispatch=None))
    fields.pop("dispatch")
    if state.dispatch is not None:
        if checkpoint.controller is None:
            raise ValueError("missing versioned controller state")
        return json_ready({
            "schema_version": 2, "model_digest": checkpoint.model_digest,
            "physical": {key: value for key, value in fields.items() if key not in {
                "sensor", "priority", "height_integral_m_s", "load_estimate", "legacy_held_since_s",
            }},
            "sensor": fields["sensor"],
            "dispatch": {"held_since_s": state.dispatch.held_since_s,
                         "switch_runs": state.dispatch.switch_runs},
            "controller": checkpoint.controller,
        })
    if fields["legacy_held_since_s"] == 0.:
        fields.pop("legacy_held_since_s")
    return {"schema_version": 1, "model_digest": checkpoint.model_digest, "state": json_ready(fields)}


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Read a JSON restart without evaluating any model or loading executable objects."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return decode_checkpoint(data)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid checkpoint: {error}") from error


def decode_checkpoint(data, *, physical_only=False):
    try:
        version = data["schema_version"]
        controller = None
        if version == 1 and not physical_only:
            state = dict(data["state"])
        elif version == 2:
            state = dict(data["physical"])
            if not physical_only:
                state["sensor"] = data["sensor"]
                dispatch = data["dispatch"]
                runs = tuple((tuple(bits), count) for bits, count in dispatch["switch_runs"])
                if any(len(bits) != 4 or any(type(bit) is not bool for bit in bits)
                       or type(count) is not int or count <= 0 for bits, count in runs):
                    raise ValueError("invalid checkpoint switch history")
                state["dispatch"] = DispatchState(None, dispatch["held_since_s"], runs)
                controller = data["controller"]
                if not isinstance(controller, dict):
                    raise ValueError("missing controller state envelope")
        else:
            raise ValueError("unsupported checkpoint version")
        state["body"] = BodyState(**state["body"])
        state["directions"] = tuple(DirectionState(
            **{**item, "samples": tuple(map(tuple, item["samples"])),
               "deep_samples": tuple(map(tuple, item["deep_samples"]))},
        ) for item in state["directions"])
        medium = state.get("medium")
        if medium is not None:
            if medium["frame"] is not None:
                medium["frame"] = WakeFrame(**medium["frame"])
            state["medium"] = MediumState(**medium)
        priority = state.get("priority")
        if priority is not None:
            priority["xy_integral"] = tuple(priority["xy_integral"])
            state["priority"] = PriorityState(**priority)
        sensor = state.get("sensor")
        if sensor is not None:
            def measurement(item):
                observed = item["observation"]
                observation = Observation.from_measurement(BodyState(**observed["body"]), observed["shaft_speed_radps"])
                return Measurement(item["time_s"], observation, tuple(item["wet_switch"]))
            state["sensor"] = SensorState(
                None if sensor["available"] is None else measurement(sensor["available"]),
                tuple(map(measurement, sensor["pending"])),
                None if sensor["detection"] is None else tuple(sensor["detection"]),
            )
            if "queue" in sensor:
                state["sensor"] = ClockState.restore(state["sensor"], sensor)
        if "load_estimate" in state:
            state["load_estimate"] = EstimateState.from_snapshot(state["load_estimate"])
        checkpoint = Checkpoint(data["model_digest"] if not physical_only else "", RunState(**state), controller)
        return checkpoint
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid checkpoint: {error}") from error
