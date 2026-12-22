"""Command-line entry point for the dry-air hover executable."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import platform
import signal
from threading import Event

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.assessment import assess
from amphisim.results.six_dof import (
    ArchiveCancelled, json_ready, reserve_output_dir, write_archive, write_incomplete,
)
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import Checkpoint, restore
from amphisim.simulation.state import MediumState, RunState
from amphisim.results.wake import WakeRecorder
from amphisim.environment.wake_grid import WakeFrame
from amphisim.core.types import BodyState
from amphisim.control.attitude_priority import PriorityState
from amphisim.control.observations import Measurement, Observation, SensorState
from amphisim.propeller.transition import DirectionState
from amphisim.simulation.run import simulate
from amphisim.visualization.plots import render_hover


def checkpoint_snapshot(checkpoint: Checkpoint) -> dict:
    return {"schema_version": 1, "model_digest": checkpoint.model_digest,
            "state": json_ready(asdict(checkpoint.state))}


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Read a JSON restart without evaluating any model or loading executable objects."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["schema_version"] != 1:
            raise ValueError("unsupported checkpoint version")
        state = data["state"]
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
        checkpoint = Checkpoint(data["model_digest"], RunState(**state))
        return checkpoint
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid checkpoint: {error}") from error


def _metadata(model, result) -> dict:
    resolved = model.manifest()
    scenario = resolved["scenario"]
    trim = result.trim
    manifest = result.manifest.copy()
    if "history" in manifest:
        history = manifest["history"]
        manifest["history"] = {**history, "fields": {
            **{name: {**field, "time_semantics": "current sample t[k]", "validity": "recorded"}
               for name, field in history["fields"].items()},
            "step_t": {"unit": "s", "source": "t[:-1]", "shape": [max(0, history["samples"] - 1)],
                       "dtype": "float64", "axis": "interval", "time_semantics": "interval start",
                       "validity": "recorded"},
        }}
    state = result.final_state
    initial = None if result.history is None or not result.history.sample_count else {
        field: result.history[field][0] for field in (
            "position_world_m", "velocity_world_mps", "quaternion_wxyz", "omega_body_radps", "rpm", "duty",
        )
    }
    return {
        "schema_version": 1,
        "archive_kind": resolved.get("model_version", "dry_hover_core_v1"),
        "scenario_id": resolved["scenario_id"],
        "case": resolved["case"],
        "status": result.status,
        "last_valid_step": result.last_valid_step,
        "vehicle_id": scenario["vehicle"],
        "propulsion_id": scenario["propulsion"],
        "environment_id": scenario["environment"],
        "rotor_ids": list(model.geometry.rotor_ids),
        "float_ids": list(model.geometry.section_ids),
        "coordinates": {"world": "right-handed Z up", "attitude": "body-to-world wxyz"},
        "resolved_config": resolved,
        "effective_models": resolved["effective_models"],
        "manifest": manifest,
        "runtime": {"dt_s": model.clock.dt_s, "intervals": model.clock.intervals,
                    "first_sample_step": result.manifest["first_sample_step"],
                    "platform": platform.platform(),
                    "duration_s": model.clock.time_s(model.clock.intervals),
                    "control_period_s": model.clock.control_period_s,
                    "wake_period_s": resolved.get("wake_clock", {}).get("period_s"), "python": platform.python_version(), "numpy": np.__version__,
                    "phase_ns": result.report.phase_ns, "peak_rss_bytes": result.report.peak_rss_bytes},
        "wave_components": resolved.get("background_wave", []),
        "trim": None if trim is None else asdict(trim),
        "initial_state": initial,
        "final_state": None if state is None else asdict(state),
        "failure": None if result.report.failure is None else asdict(result.report.failure),
    }


def _default_path(model) -> Path:
    config = model.manifest()
    milliseconds = format(model.clock.dt_s * 1000, ".12g").replace(".", "p")
    path = Path("runs") / config["scenario_id"] / f"{milliseconds}ms"
    if config["sources"].get("scenario.initial_yaw_rad") in {"cli", "overrides"}:
        yaw = format(np.rad2deg(config["scenario"]["initial_yaw_rad"]), ".12g").replace(".", "p")
        path /= f"yaw{yaw}"
    return path


def execute(options, *, resource_root: Path, cancelled) -> tuple[int, dict]:
    """Resolve, run and publish one CLI invocation. The callback only requests a stop."""
    directory = None
    summary = {"scenario": options.scenario, "case": None, "output_dir": None,
               "passed": False, "checks": {}, "crossings": {}}
    try:
        overrides = None
        if options.config_overrides is not None:
            overrides = json.loads(Path(options.config_overrides).read_text(encoding="utf-8"))
            if not isinstance(overrides, dict):
                raise ValueError("config overrides must be a JSON object")
        cli = {key: value for key, value in (
            ("dt", options.dt), ("duration", options.duration), ("initial-yaw-deg", options.initial_yaw_deg),
        ) if value is not None}
        config = ScenarioResolver(resource_root).resolve(options.scenario, cli, overrides)
        summary["case"] = config.snapshot()["case"]
        if config.snapshot()["scenario"]["recording"]["level"] != "full":
            raise ValueError("CLI currently supports recording.level=full")
        model = prepare(config, resource_root)
        checkpoint = None if getattr(options, "resume", None) is None else load_checkpoint(options.resume)
        if checkpoint is not None:
            restore(model, checkpoint)
        directory = reserve_output_dir(options.output_dir, _default_path(model))
    except (ValueError, OSError) as error:
        return 2, {**summary, "status": "parameter_error", "error": str(error)}

    summary["output_dir"] = str(directory)
    with TemporaryDirectory(dir=directory) as tmp:
        return _run_and_publish(model, checkpoint, directory, Path(tmp), summary, cancelled)


def _run_and_publish(model, checkpoint, directory, scratch, summary, cancelled):
    grid = model.wet_step.water.grid if model.wet_step is not None and model.wet_step.water is not None else None
    writer = None

    def save_frame(mark):
        frame = mark.state.medium.frame
        writer.write(frame.step, frame.center_m, frame.eta_m, frame.rate_mps)

    if grid is not None:
        writer = WakeRecorder(scratch, first_step=0 if checkpoint is None else checkpoint.state.step,
                              last_step=model.clock.intervals, stride=model.clock.wake_stride,
                              shape=grid.damping.shape, dt_s=model.clock.dt_s, dx_m=grid.dx)
    result = simulate(model, cancelled=cancelled, resume=checkpoint, on_checkpoint=None if writer is None else save_frame)
    meta = _metadata(model, result)
    report = None
    diagnostics = {}
    if result.initial_checkpoint is not None:
        diagnostics["initial_checkpoint.json"] = checkpoint_snapshot(result.initial_checkpoint)
    if result.checkpoint is not None:
        diagnostics["checkpoint.json"] = checkpoint_snapshot(result.checkpoint)
    if result.report.failure_window is not None:
        diagnostics["first_failure_window.json"] = result.report.failure_window
    if cancelled() and meta["status"] == "complete":
        meta["status"] = "cancelled"
    try:
        history = {} if result.history is None else result.history.arrays
        report = result.report.acceptance
        if report is None or meta["status"] != result.status:
            report = assess(history, meta)
        if meta["status"] == "complete":
            plots = meta["resolved_config"]["scenario"]["recording"]["plots"]
            wake_archive = None
            if writer is not None:
                save_frame(result.initial_checkpoint)
                meta["wake_grid"] = {"file": "wake_grid.npz", "frames": writer.count, "dx_m": grid.dx}
                wake_archive = writer.finish(history)
            write_archive(directory, meta, history, report, cancelled=cancelled,
                          render=render_hover if plots else None, diagnostics=diagnostics, wake_archive=wake_archive)
        else:
            write_incomplete(directory, meta, report, diagnostics=diagnostics)
    except Exception as error:
        meta["status"] = "cancelled" if isinstance(error, ArchiveCancelled) else "failed"
        meta["failure"] = {"phase": "archive", "message": str(error), "error_type": type(error).__name__}
        if report is not None and not report["passed"] and meta["status"] != "cancelled":
            report["archive_failure"] = meta["failure"]
        else:
            report = assess({}, meta)
        try:
            write_incomplete(directory, meta, report, diagnostics=diagnostics)
        except OSError as diagnostic_error:
            report["diagnostic_error"] = str(diagnostic_error)
    summary.update(report, status=meta["status"])
    return (0 if summary["passed"] else 1), summary


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None) -> int:
    parser = _ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="hover")
    parser.add_argument("--dt", type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--initial-yaw-deg", type=float)
    parser.add_argument("--config-overrides")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", type=Path)
    try:
        options = parser.parse_args(argv)
    except ValueError as error:
        print(json.dumps({"scenario": None, "case": None, "output_dir": None, "passed": False,
                          "checks": {}, "crossings": {}, "status": "parameter_error", "error": str(error)}))
        return 2

    stop = Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in signals}
    try:
        code, summary = execute(options, resource_root=Path(__file__).resolve().parents[1], cancelled=stop.is_set)
        print(json.dumps(json_ready(summary), ensure_ascii=False, allow_nan=False))
        return code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
