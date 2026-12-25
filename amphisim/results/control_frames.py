"""Columnar storage for the restricted inputs delivered at actual decisions."""

from collections.abc import Mapping
from dataclasses import dataclass, field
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


def check_frame_index(data, history, start):
    """Associate recorded decisions with existing history without copying the trajectory."""
    first = start["initial"]["step"]
    steps = data["step"]
    rows = steps - first
    if (not np.array_equal(rows, np.flatnonzero(history["control_updated"]))
            or not np.array_equal(data["time_s"], history["t"][rows])
            or not np.array_equal(data["interval"], history["control_has_interval"][rows])
            or not np.array_equal(data["sampled_s"], history["measurement_sampled_s"][rows])
            or not np.array_equal(data["arrived_s"], history["measurement_arrived_s"][rows])):
        raise ValueError("decision index, interval or measurement stamps differ from the recorded schedule")
    if (np.any(data["sampled_s"] < 0) or np.any(data["arrived_s"] < data["sampled_s"])
            or np.any(data["arrived_s"] > data["time_s"][:, None])
            or np.any(np.diff(data["sampled_s"], axis=0) < 0)):
        raise ValueError("invalid decision measurement chronology")
