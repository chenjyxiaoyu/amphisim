"""Columnar storage for the restricted inputs delivered at actual decisions."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from amphisim.core.control_port import ControlFrame, Stamp
from amphisim.core.types import BodyState, Reference


COLUMNS = {
    "step": ("int64", ()), "time_s": ("float64", ()), "interval": ("bool", ()),
    "body": ("float64", (13,)), "shaft": ("float64", (4,)), "switch": ("bool", (4,)),
    "sampled_s": ("float64", (3,)), "arrived_s": ("float64", (3,)),
    "reference": ("float64", (7,)), "held": ("float64", (4,)), "since_s": ("float64", ()),
    "run_end": ("int64", ()),
}
RUNS = {"run_switch": ("bool", (4,)), "run_count": ("int64", ())}


@dataclass
class DecisionFrames:
    columns: dict[str, list] = field(default_factory=lambda: {name: [] for name in COLUMNS | RUNS})

    def append(self, step: int, frame: ControlFrame, interval: bool):
        body, ref = frame.body, frame.reference
        stamps = (frame.body_time, frame.shaft_time, frame.switch_time)
        values = {
            "step": step, "time_s": frame.now_s, "interval": interval,
            "body": np.concatenate((body.position_W, body.velocity_W, body.quaternion_wxyz, body.angular_velocity_B)),
            "shaft": frame.shaft_speed_radps, "switch": frame.wet_switch,
            "sampled_s": [stamp.sampled_s for stamp in stamps],
            "arrived_s": [stamp.arrived_s for stamp in stamps],
            "reference": np.r_[ref.position_W, ref.velocity_W, ref.yaw_rad],
            "held": frame.held_duty, "since_s": frame.held_since_s,
        }
        for switch, count in frame.switch_runs:
            self.columns["run_switch"].append(switch)
            self.columns["run_count"].append(count)
        values["run_end"] = len(self.columns["run_count"])
        for key, value in values.items():
            self.columns[key].append(value)

    def arrays(self):
        return {key: np.asarray(self.columns[key], dtype=dtype).reshape((len(self.columns[key]), *shape))
                for key, (dtype, shape) in (COLUMNS | RUNS).items()}


def load_frames(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(COLUMNS | RUNS):
            raise ValueError("missing or unexpected control frame columns")
        arrays = {key: archive[key] for key in archive.files}
    n, runs = len(arrays["step"]), len(arrays["run_count"])
    for key, (dtype, shape) in (COLUMNS | RUNS).items():
        value = arrays[key]
        if value.dtype != np.dtype(dtype) or value.shape != (n if key in COLUMNS else runs, *shape):
            raise ValueError(f"invalid control frame column {key}")
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite control frame column {key}")
    if (np.any(np.diff(arrays["step"]) <= 0) or np.any(arrays["step"] < 0)
            or np.any(np.diff(np.r_[0, arrays["run_end"]]) < 0)
            or (arrays["run_end"][-1] if n else 0) != runs or np.any(arrays["run_count"] <= 0)):
        raise ValueError("invalid control frame ordering or switch offsets")
    return arrays


def frame_at(data: Mapping, index: int, period: float, duty, since: float) -> ControlFrame:
    now = data["time_s"][index]
    body = data["body"][index]
    ref = data["reference"][index]
    begin = data["run_end"][index - 1] if index else 0
    end = data["run_end"][index]
    runs = tuple((tuple(bits), int(count)) for bits, count in zip(
        data["run_switch"][begin:end], data["run_count"][begin:end], strict=True,
    ))
    return ControlFrame(
        now, period, Reference(now, ref[:3], ref[3:6], ref[6]),
        BodyState(body[:3], body[3:6], body[6:10], body[10:]), data["shaft"][index],
        tuple(data["switch"][index]), *(Stamp(sampled, arrived) for sampled, arrived in
            zip(data["sampled_s"][index], data["arrived_s"][index], strict=True)), duty, since, runs,
    )


def verified_nominal(start):
    payload = json.dumps(start["nominal"], sort_keys=True, allow_nan=False, separators=(",", ":"))
    order = tuple(rotor["id"] for rotor in start["nominal"]["rotors"])
    identity = start["identity"]
    if list(order) != identity["rotor_ids"] or sha256(payload.encode()).hexdigest() != identity["nominal_sha256"]:
        raise ValueError("nominal resource or rotor identity mismatch")
    return order, payload


class ReplayInputDifference(ValueError):
    def __init__(self, step, time_s, channel, prefix, expected, actual):
        super().__init__(f"{channel} differs from the recorded schedule")
        self.detail = dict(step=int(step), time_s=float(time_s), channel=channel,
                           valid_prefix=prefix, expected=np.asarray(expected).tolist(),
                           actual=np.asarray(actual).tolist())


def check_frame_index(data, history, start):
    """Associate recorded decisions with existing history without copying the trajectory."""
    first = start["initial"]["step"]
    steps = data["step"]
    rows = steps - first
    expected_rows = np.flatnonzero(history["control_updated"])
    if not np.array_equal(rows, expected_rows):
        prefix = next((i for i, (actual, expected) in enumerate(zip(rows, expected_rows))
                       if actual != expected), min(len(rows), len(expected_rows)))
        expected = expected_rows[prefix] + first if prefix < len(expected_rows) else None
        actual = steps[prefix] if prefix < len(steps) else None
        k = min(i for i in (expected, actual) if i is not None)
        raise ReplayInputDifference(k, k * start["dt_s"], "decision_index", prefix, expected, actual)
    for key, field in (("time_s", "t"), ("interval", "control_has_interval"),
                       ("sampled_s", "measurement_sampled_s"), ("arrived_s", "measurement_arrived_s")):
        actual, expected = data[key], history[field][rows]
        different = np.flatnonzero(np.any(actual != expected, axis=1) if actual.ndim == 2 else actual != expected)
        if different.size:
            index = int(different[0])
            k = steps[index]
            raise ReplayInputDifference(k, k * start["dt_s"], key, index, expected[index], actual[index])
    if (np.any(data["sampled_s"] < 0) or np.any(data["arrived_s"] < data["sampled_s"])
            or np.any(data["arrived_s"] > data["time_s"][:, None])
            or np.any(np.diff(data["sampled_s"], axis=0) < 0)):
        raise ValueError("invalid decision measurement chronology")
