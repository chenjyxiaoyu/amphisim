"""Replay actual restricted observations using only nominal controller resources."""

from dataclasses import asdict
import argparse
import json
from pathlib import Path

import numpy as np

from amphisim.core.control_port import duty_vector
from amphisim.nominal import NominalSnapshot, bind_control_snapshot
from amphisim.results.comparison import replay_difference
from amphisim.results.control_frames import frame_at, load_frames, verified_nominal
from amphisim.results.six_dof import json_ready


class ControlReplayDifference(ValueError):
    def __init__(self, step, time_s, channel, prefix, **difference):
        super().__init__(channel)
        self.detail = dict(step=int(step), time_s=float(time_s), channel=channel,
                           valid_prefix=prefix, **difference)


def run_observations(start, frames):
    """Yield independently generated decisions, including the uncommitted terminal one."""
    if start["version"] != 1:
        raise ValueError("unsupported replay control protocol")
    identity, initial = start["identity"], start["initial"]
    order, payload = verified_nominal(start)
    period = start["period_s"]
    if (start["dt_s"] != start["nominal"]["dt_s"] or abs(period - start["nominal"]["control_period_s"]) > 1e-12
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
            raise ControlReplayDifference(step, now, "decision_clock", index)
        difference = replay_difference(frames["held"][index], duty, rotor_ids=order)
        if difference is not None:
            raise ControlReplayDifference(step, now, "held_command", index, **difference)
        if since != frames["since_s"][index]:
            raise ControlReplayDifference(step, now, "held_since_s", index,
                                          expected=float(frames["since_s"][index]), actual=since)
        frame = frame_at(frames, index, period, duty, since)
        if any(now - stamp.sampled_s > max_age + 1e-12
               for stamp in (frame.body_time, frame.shaft_time, frame.switch_time)):
            raise ControlReplayDifference(step, now, "observation_age", index)
        decision = controller.compute(frame, state)
        yield int(step), frame, decision, bool(interval)
        if interval:
            # The decision yielded above is also the only source of the next held command.
            state = decision.next_state
            if not np.array_equal(duty, decision.duty):
                duty, since = decision.duty, now
        last_step = step


def main():
    """Generate a decision stream using only the two restricted input files."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("start", type=Path)
    parser.add_argument("frames", type=Path)
    args = parser.parse_args()
    try:
        start = json.loads(args.start.read_text(encoding="utf-8"))
        frames = load_frames(args.frames)
        for step, frame, decision, interval in run_observations(start, frames):
            row = {"step": step, "time_s": frame.now_s, "interval": interval}
            if interval:
                row["issued_duty"] = decision.duty.tolist()
            else:
                row["diagnostics"] = json_ready(asdict(decision.diagnostics)) if decision.diagnostics else None
            print(json.dumps(row, ensure_ascii=False, allow_nan=False))
    except ControlReplayDifference as error:
        print(json.dumps({"failure": error.detail}, ensure_ascii=False))
        return 1
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(json.dumps({"failure": {"reason": str(error)}}, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
