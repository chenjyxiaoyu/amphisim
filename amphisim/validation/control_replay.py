"""Replay actual restricted observations using only nominal controller resources."""

from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from amphisim.core.control_port import duty_vector
from amphisim.nominal import NominalSnapshot, bind_control_snapshot
from amphisim.results.control_frames import frame_at
from amphisim.results.six_dof import json_ready


class ControlReplayDifference(ValueError):
    def __init__(self, step, time_s, channel, prefix, error):
        super().__init__(channel)
        self.detail = dict(step=int(step), time_s=float(time_s), channel=channel,
                           valid_prefix=prefix, max_abs_error=error)


def run_observations(start, frames):
    """Yield independently generated decisions, including the uncommitted terminal one."""
    if start["version"] != 1:
        raise ValueError("unsupported replay control protocol")
    identity, initial = start["identity"], start["initial"]
    payload = json.dumps(start["nominal"], sort_keys=True, allow_nan=False, separators=(",", ":"))
    order = tuple(rotor["id"] for rotor in start["nominal"]["rotors"])
    if list(order) != identity["rotor_ids"] or sha256(payload.encode()).hexdigest() != identity["nominal_sha256"]:
        raise ValueError("nominal resource or rotor identity mismatch")
    period = start["period_s"]
    if (start["dt_s"] != start["nominal"]["dt_s"] or period != start["nominal"]["control_period_s"]
            or type(start["stride"]) is not int or start["stride"] <= 0
            or abs(period - start["dt_s"] * start["stride"]) > 1e-12):
        raise ValueError("nominal clock identity mismatch")
    controller = bind_control_snapshot(
        initial["state"]["control_mode"], NominalSnapshot(order, payload), identity["tuning"],
        parameters=identity["parameters"], version=identity["controller_version"],
    )
    if identity["state_version"] != controller.registration.state_version:
        raise ValueError("controller replay state version mismatch")
    state = controller.decode_state(initial["state"])
    duty = duty_vector(initial["held_duty"])
    since = initial["held_since_s"]
    last_step = initial["step"] - 1
    max_age = start["sensor_timing"]["max_age_s"]
    for index, step in enumerate(frames["step"]):
        now = frames["time_s"][index]
        interval = frames["interval"][index]
        if (step <= last_step or step > start["intervals"] or step % start["stride"]
                or now != step * start["dt_s"] or interval != (step < start["intervals"])):
            raise ControlReplayDifference(step, now, "decision_clock", index, None)
        if (not np.array_equal(duty, frames["held"][index]) or since != frames["since_s"][index]):
            error = max(float(np.max(abs(duty - frames["held"][index]))), abs(since - frames["since_s"][index]))
            raise ControlReplayDifference(step, now, "held_command", index, error)
        frame = frame_at(frames, index, period, duty, since)
        if any(now - stamp.sampled_s > max_age + 1e-12
               for stamp in (frame.body_time, frame.shaft_time, frame.switch_time)):
            raise ControlReplayDifference(step, now, "observation_age", index, None)
        decision = controller.compute(frame, state)
        yield int(step), frame, decision, bool(interval)
        if interval:
            # The decision yielded above is also the only source of the next held command.
            state = decision.next_state
            if not np.array_equal(duty, decision.duty):
                duty, since = decision.duty, now
        last_step = step


def score_observations(decisions, history, initial_step, terminal):
    prefix = 0
    for step, frame, decision, interval in decisions:
        if interval:
            expected = history["duty"][step - initial_step]
            if not np.array_equal(decision.duty, expected):
                raise ControlReplayDifference(step, frame.now_s, "issued_duty", prefix,
                                              float(np.max(abs(decision.duty - expected))))
        else:
            actual = json_ready(asdict(decision.diagnostics)) if decision.diagnostics else None
            if actual != terminal["diagnostics"]:
                raise ControlReplayDifference(step, frame.now_s, "terminal_diagnostics", prefix, None)
        prefix += 1
    return prefix
