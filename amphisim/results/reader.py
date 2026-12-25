"""Read a completed dry-hover archive without accessing project inputs."""

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping
from zipfile import BadZipFile

import numpy as np

from amphisim.results.assessment import assess
from amphisim.results.evaluation import history_support
from amphisim.results.domains import unknown_domains
from amphisim.results.inventory import validate_inventory
from amphisim.results.replay_inputs import replay_availability
from amphisim.results.schema import AUXILIARY_FIELDS, WAKE_FIELDS, fields_for


@dataclass(frozen=True, slots=True, eq=False)
class Archive:
    config: dict
    history: Mapping[str, np.ndarray]
    assessment: dict
    wake: Mapping[str, np.ndarray] | None = None
    replay_status: Mapping[str, str | None] | None = None

    @property
    def capabilities(self) -> frozenset[str]:
        level = self.config.get("recording_level", "full")
        capabilities = {"assessment"}
        if level in {"trajectory", "full"}:
            capabilities.add("trajectory")
        if level == "full":
            capabilities.update(("diagnostics", "replay"))
        if self.wake is not None:
            capabilities.add("wake_grid")
        capabilities.update(name for name, reason in (self.replay_status or {}).items() if reason is None)
        return frozenset(capabilities)

    def require(self, capability: str) -> None:
        if capability not in self.capabilities:
            reason = (self.replay_status or {}).get(capability, self.config.get("recording_level", "full"))
            raise ValueError(f"archive has no {capability} capability ({reason})")


TRAJECTORY_FIELDS = frozenset({
    "t", "position_world_m", "velocity_world_mps", "quaternion_wxyz", "omega_body_radps",
    "reference_position_world_m", "reference_velocity_world_mps", "reference_valid", "height", "height_local_m",
    "height_background_m", "disk_min_clearance_m", "disk_max_clearance_m",
})


def read_history(path: Path, meta: dict) -> Mapping[str, np.ndarray]:
    """Verify recorded schema and return independent read-only arrays."""
    with np.load(path, allow_pickle=False) as file:
        arrays = _validate_history(file, meta, retain=True)
    return MappingProxyType({
        name: np.asarray(memoryview(values).toreadonly()) for name, values in arrays.items()
    })


def validate_history_file(path: Path, meta: dict) -> None:
    """Apply the reader's checks to a staged archive without retaining its columns."""
    with np.load(path, allow_pickle=False) as file:
        _validate_history(file, meta, retain=False)


def _validate_history(file, meta, *, retain):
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
    fields = fields_for(meta["manifest"]["history"]["fields"], archive_kind=meta["archive_kind"])
    level = meta.get("recording_level", "full")
    if level == "trajectory":
        fields = {name: field for name, field in fields.items() if name in TRAJECTORY_FIELDS}
        fields.update({key: AUXILIARY_FIELDS[key] for key in ("reference_position_world_m", "reference_velocity_world_mps", "reference_valid")
                       if key in meta["manifest"]["history"]["fields"]})
    count = runtime["intervals"] + 1 - first
    term_ids = meta["manifest"]["history"]["term_ids"]
    history_meta = meta["manifest"]["history"]
    if (meta["last_valid_step"] != runtime["intervals"] or history_meta["samples"] != count
        or history_meta["planned_samples"] != count
        or set(history_meta["fields"]) != {*fields, "step_t"}):
        raise ValueError("inconsistent sample count metadata")
    if len(term_ids) != len(set(term_ids)) or count < (1 if wet else 2):
        raise ValueError("invalid archive axes")
    inventory = meta["manifest"].get("inventory", {})
    expected_fields = {*fields, "step_t", *inventory}
    if set(file.files) != expected_fields or len(file.files) != len(expected_fields):
        raise ValueError("history fields do not match schema")
    arrays = dict(file) if retain else file
    for name, field in fields.items():
        array = arrays[name]
        expected = (count, *field.sample_shape(len(term_ids), len(meta.get("float_ids", ()))))
        if array.shape != expected or array.dtype != np.dtype(field.dtype):
            raise ValueError(f"{name}: expected {expected} {field.dtype}, got {array.shape} {array.dtype}")
        bad = np.flatnonzero(~np.isfinite(array).reshape(count, -1).all(axis=1))
        if bad.size:
            raise ValueError(f"{name}: nonfinite values at sample {bad[0]}")
        descriptor = meta["manifest"]["history"]["fields"][name]
        if descriptor["shape"] != list(expected) or descriptor["dtype"] != field.dtype or descriptor["unit"] != field.unit or descriptor["source"] != field.source or descriptor["axis"] != field.axis:
            raise ValueError(f"{name}: history metadata differs from data")
    if inventory:
        validate_inventory(arrays, meta, count)
    if "active_terms" in expected_fields:
        declared = meta["manifest"].get("load_terms")
        if declared is not None and [term["id"] for term in declared] != term_ids:
            raise ValueError("load term ordering contradicts manifest")
        mask = arrays["active_terms"][..., None]
        for terms, total in (("force_terms_world_N", "force_world_N"), ("moment_terms_body_Nm", "torque_body_Nm")):
            if not np.allclose(np.where(mask, arrays[terms], 0.).sum(axis=1), arrays[total], rtol=1e-10, atol=1e-10):
                raise ValueError(f"{terms}: adopted terms do not reconstruct {total}")
    dt = runtime["dt_s"]
    t = arrays["t"]
    if not np.isfinite(dt) or dt <= 0 or not np.array_equal(t, np.arange(first, first + count) * dt):
        raise ValueError("invalid physics sample clock")
    if arrays["step_t"].dtype != t.dtype or not np.array_equal(arrays["step_t"], t[:-1]):
        raise ValueError("invalid interval time axis")
    if not np.allclose(np.linalg.norm(arrays["quaternion_wxyz"], axis=1), 1, rtol=0, atol=1e-9):
        raise ValueError("quaternion_wxyz: attitude is not normalized")
    return arrays


def _archive(config, history, assessment, wake=None, *, directory):
    level = config.get("recording_level", "full")
    if "evaluation" not in assessment:
        fields = config["manifest"].get("history", {}).get("fields", {})
        native = {k:v for k,v in history.items() if k in fields}
        evaluation = assess(native, config)["evaluation"]
        evaluation["reconstructed"] = True
        assessment["evaluation"] = evaluation
    assessment["evaluation"]["native_history"] = history_support(level)
    return Archive(config, history, assessment, wake,
                   MappingProxyType(replay_availability(directory, config, history)))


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
        if config["schema_version"] != 1 or config["archive_kind"] not in {
            "dry_hover_core_v1", "still_water_v1", "wave_crossing_v1",
        }:
            raise ValueError("unsupported archive schema")
        level = config.get("recording_level", "full")
        if level not in {"full", "trajectory", "summary"}:
            raise ValueError(f"unsupported recording level: {level}")
        if "domains" not in assessment:
            assessment["domains"] = unknown_domains(config["rotor_ids"], "legacy_archive_no_domain_evidence")
        if level == "summary":
            if (directory / "history.npz").exists() or "history" in config["manifest"]:
                raise ValueError("summary contains undeclared history")
            return _archive(config, MappingProxyType({}), assessment, directory=directory)
        history = read_history(directory / "history.npz", config)
        dynamic = config["resolved_config"].get("wake_clock", {}).get("active", False)
        if level == "full" and (dynamic or "wake_grid" in config):
            wake = _read_wake_grid(directory, config, history)
        else:
            wake = None
        return _archive(config, history, assessment, wake, directory=directory)
    except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile) as error:
        raise ValueError(f"invalid archive {directory}: {error}") from error


def open_wake_grid(path: str | Path, *, archive: Archive | None = None) -> Mapping[str, np.ndarray]:
    """Return the independently validated committed dynamic wake stream."""
    archive = open_archive(path) if archive is None else archive
    if archive.wake is None:
        raise ValueError("archive has no recorded wake grid capability")
    return archive.wake


def _read_wake_grid(path, config, history):
    metadata = config.get("wake_grid")
    if metadata is None:
        raise ValueError("archive has no recorded wake grid")
    try:
        with np.load(Path(path) / "wake_grid.npz", allow_pickle=False) as source:
            fields = dict(source)
        if set(fields) not in ({"height_m", "rate_mps", "time_s", "lower_xy_m", "dx_m", "sample_frame"},
                               {"height_m", "time_s", "lower_xy_m", "dx_m", "sample_frame"}):
            raise ValueError("invalid wake fields")
        height, rate = fields["height_m"], fields.get("rate_mps")
        time, origin, mapping = fields["time_s"], fields["lower_xy_m"], fields["sample_frame"]
        count = metadata["frames"]
        dx = fields["dx_m"]
        if (height.ndim != 3 or height.shape[0] != count or min(height.shape) < 1 or (rate is not None and (rate.shape != height.shape or rate.dtype != np.float64))
            or any(fields[key].dtype != np.float64 for key in ("height_m", "time_s", "lower_xy_m", "dx_m"))
            or origin.shape != (count, 2) or time.shape != (count,) or np.any(np.diff(time) <= 0)
            or dx.shape != () or dx != metadata["dx_m"] or dx <= 0
            or mapping.dtype != np.int64 or mapping.shape != history["t"].shape
            or np.any(np.diff(mapping) < 0) or not np.array_equal(np.unique(mapping), np.arange(count))
            or np.any(mapping < 0) or np.any(mapping >= count)
            or not all(np.isfinite(field).all() for field in fields.values())):
            raise ValueError("invalid wake frame axes")
        if "fields" in metadata:
            expected = {name: {"dtype": dtype, "unit": unit, "source": source,
                               "shape": list(fields[name].shape)}
                        for name, (dtype, unit, source) in WAKE_FIELDS.items() if name in fields}
            if expected != metadata["fields"]:
                raise ValueError("wake field manifest contradicts the grid")
        clock = config["runtime"]["dt_s"]
        if not np.array_equal(time[mapping], history["wake_frame_step"] * clock):
            raise ValueError("wake mapping disagrees with committed frame history")
        stride = config["resolved_config"].get("wake_clock", {}).get("stride")
        if stride is not None:
            first = config["runtime"].get("first_sample_step", 0)
            steps = first + np.arange(len(mapping))
            if type(stride) is not int or stride <= 0 or not np.array_equal(history["wake_frame_step"], steps // stride * stride):
                raise ValueError("wake mapping disagrees with configured frame cadence")
        if "wake_frame" in history and "inventory" in config["manifest"]:
            numbers = history["wake_frame"]
            if not np.array_equal(numbers - numbers[0], mapping):
                raise ValueError("wake inventory frame numbers disagree with the frame map")
        expected_origin = history["wake_frame_center_m"] - (np.array(height.shape[:0:-1]) - 1) * float(dx) / 2
        if not np.allclose(origin[mapping], expected_origin, rtol=0, atol=1e-12):
            raise ValueError("wake frame origin disagrees with recorded center")
        return MappingProxyType({name: np.asarray(memoryview(value).toreadonly()) for name, value in fields.items()})
    except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile) as error:
        raise ValueError(f"invalid wake grid in {path}: {error}") from error
