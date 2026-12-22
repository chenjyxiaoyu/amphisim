"""Read a completed dry-hover archive without accessing project inputs."""

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from amphisim.results.schema import FIELDS, WET_FIELDS, WAVE_FIELDS


@dataclass(frozen=True, slots=True, eq=False)
class Archive:
    config: dict
    history: Mapping[str, np.ndarray]
    assessment: dict


def read_history(path: Path, meta: dict) -> Mapping[str, np.ndarray]:
    """Verify the recorded dry-air layout and return independent read-only arrays."""
    if meta["schema_version"] != 1 or meta["archive_kind"] not in {"dry_hover_core_v1", "still_water_v1", "wave_crossing_v1"}:
        raise ValueError("unsupported archive schema")
    rotor_ids = [rotor["id"] for rotor in meta["resolved_config"]["vehicle"]["rotors"]]
    if len(rotor_ids) != 4 or len(set(rotor_ids)) != 4 or meta["rotor_ids"] != rotor_ids:
        raise ValueError("invalid rotor ordering")
    runtime = meta["runtime"]
    first = runtime.get("first_sample_step", 0)
    if type(first) is not int or not 0 <= first <= runtime["intervals"]:
        raise ValueError("invalid first sample step")
    wet = meta["archive_kind"] != "dry_hover_core_v1"
    fields = {"still_water_v1": WET_FIELDS, "wave_crossing_v1": WAVE_FIELDS}.get(meta["archive_kind"], FIELDS)
    count = runtime["intervals"] + 1 - first
    term_ids = meta["manifest"]["history"]["term_ids"]
    history_meta = meta["manifest"]["history"]
    if (meta["last_valid_step"] != runtime["intervals"] or history_meta["samples"] != count
        or history_meta["planned_samples"] != count):
        raise ValueError("inconsistent sample count metadata")
    if len(term_ids) != len(set(term_ids)) or count < (1 if wet else 2):
        raise ValueError("invalid archive axes")
    with np.load(path, allow_pickle=False) as file:
        if set(file.files) != {*fields, "step_t"} or len(file.files) != len(fields) + 1:
            raise ValueError("history fields do not match schema")
        arrays = dict(file)
    for name, field in fields.items():
        array = arrays[name]
        expected = (count, *field.sample_shape(len(term_ids), len(meta.get("float_ids", ()))))
        if array.shape != expected or array.dtype != np.dtype(field.dtype):
            raise ValueError(f"{name}: expected {expected} {field.dtype}, got {array.shape} {array.dtype}")
        bad = np.flatnonzero(~np.isfinite(array).reshape(count, -1).all(axis=1))
        if bad.size:
            raise ValueError(f"{name}: nonfinite values at sample {bad[0]}")
        descriptor = meta["manifest"]["history"]["fields"][name]
        if descriptor["shape"] != list(expected) or descriptor["dtype"] != field.dtype:
            raise ValueError(f"{name}: history metadata differs from data")
    dt = runtime["dt_s"]
    t = arrays["t"]
    if not np.isfinite(dt) or dt <= 0 or not np.array_equal(t, np.arange(first, first + count) * dt):
        raise ValueError("invalid physics sample clock")
    if arrays["step_t"].dtype != t.dtype or not np.array_equal(arrays["step_t"], t[:-1]):
        raise ValueError("invalid interval time axis")
    if not np.allclose(np.linalg.norm(arrays["quaternion_wxyz"], axis=1), 1, rtol=0, atol=1e-9):
        raise ValueError("quaternion_wxyz: attitude is not normalized")
    return MappingProxyType({
        name: np.asarray(memoryview(values).toreadonly()) for name, values in arrays.items()
    })


def open_archive(path: str | Path) -> Archive:
    """Read a completed archive, rejecting incomplete or inconsistent data."""
    directory = Path(path)
    if (directory / ".incomplete").exists():
        raise ValueError("archive is incomplete")
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        assessment = json.loads((directory / "assessment.json").read_text(encoding="utf-8"))
        if config["status"] != "complete" or not isinstance(assessment["passed"], bool):
            raise ValueError("archive completion metadata is invalid")
        return Archive(config, read_history(directory / "history.npz", config), assessment)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid archive {directory}: {error}") from error
