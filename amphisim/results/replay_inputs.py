"""Check archive input availability independently for each direction."""

from hashlib import file_digest
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .control_frames import check_frame_index, load_frames, verified_nominal


PLANT_FIELDS = (
    "t", "position_world_m", "velocity_world_mps", "quaternion_wxyz", "omega_body_radps",
    "rpm", "T", "Q", "bus", "I", "Ibat",
)


def read_json(directory, name):
    return json.loads((Path(directory) / name).read_text(encoding="utf-8"))


def check_replay_files(directory, meta, names):
    inventory = meta["replay_input"]
    hashes = inventory["sha256"]
    for name in names:
        path = Path(directory) / name
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != hashes[name] or path.stat().st_size != inventory["files"][name]:
            raise ValueError(f"replay input digest mismatch: {name}")


def control_inputs(directory, meta, history):
    start = read_json(directory, "control_start.json")
    frames = load_frames(Path(directory) / "control_frames.npz")
    terminal = read_json(directory, "control_terminal.json")
    manifest = meta["manifest"]
    if (manifest.get("control_protocol") != "research_v1" or start["version"] != 1
            or start["identity"] != manifest["control_identity"]
            or start["identity"]["rotor_ids"] != meta["rotor_ids"]
            or start["initial"] != manifest["control_initial"]
            or start["initial"]["step"] != meta["runtime"]["first_sample_step"]
            or start["dt_s"] != meta["runtime"]["dt_s"]
            or start["period_s"] != meta["runtime"]["control_period_s"]
            or start["intervals"] != meta["runtime"]["intervals"]
            or start["sensor_timing"] != manifest["observations"]["sensor_timing"]
            or set(terminal) != {"diagnostics"}):
        raise ValueError("control replay identity does not match the archive")
    verified_nominal(start)
    check_frame_index(frames, history, start)
    check_replay_files(directory, meta, ("control_start.json", "control_frames.npz", "control_terminal.json"))
    return start, frames, terminal


def plant_inputs(directory, meta, history):
    start = read_json(directory, "plant_start.json")
    checkpoint = read_json(directory, "initial_checkpoint.json")
    physical = checkpoint["physical"]
    if (start["version"] != 1 or start["rotor_ids"] != meta["rotor_ids"]
            or checkpoint["schema_version"] != 2 or physical["step"] != 0
            or meta["runtime"]["first_sample_step"] != 0
            or start["physical_digest"] != meta["manifest"]["physical_replay_sha256"]):
        raise ValueError("plant replay requires matching rotor order and a pre-command initial state")
    body = physical["body"]
    for key, width in (("position_W", 3), ("velocity_W", 3), ("quaternion_wxyz", 4), ("angular_velocity_B", 3)):
        if np.shape(body[key]) != (width,) or not np.isfinite(body[key]).all():
            raise ValueError(f"invalid plant initial {key}")
    for key in ("duty", "shaft_speed_radps", "wet_reference_valid"):
        if np.shape(physical[key]) != (4,) or not np.isfinite(physical[key]).all():
            raise ValueError(f"invalid plant initial {key}")
    time = np.arange(meta["runtime"]["intervals"] + 1) * meta["runtime"]["dt_s"]
    duty = history["duty"]
    if (not np.array_equal(history["t"], time)
            or duty.shape != (len(time), 4) or not np.isfinite(duty).all()
            or np.any((duty < 0) | (duty > 1))
            or any(len(history[key]) != len(time) for key in PLANT_FIELDS)):
        raise ValueError("invalid plant replay sample clock or issued duty")
    check_replay_files(directory, meta, ("plant_start.json", "initial_checkpoint.json"))
    return start, checkpoint


def replay_availability(directory, meta, history):
    if meta.get("recording_level", "full") != "full":
        return dict.fromkeys(("control_replay", "plant_replay"), "requires full recording")
    if meta.get("replay_input", {}).get("version") != 1:
        return dict.fromkeys(("control_replay", "plant_replay"), "no declared replay inputs")
    result = {}
    for name, read in (("control_replay", control_inputs), ("plant_replay", plant_inputs)):
        try:
            read(directory, meta, history)
        except (OSError, KeyError, ValueError, TypeError, IndexError, EOFError, BadZipFile) as error:
            result[name] = str(error)
        else:
            result[name] = None
    return result
