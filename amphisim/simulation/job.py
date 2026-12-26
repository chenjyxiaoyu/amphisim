"""Shared single-run orchestration for CLI, interactive runs and trials."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import platform

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.assessment import assess
from amphisim.results.control_frames import DecisionFrames
from amphisim.results.six_dof import (
    ArchiveCancelled, json_ready, reserve_output_dir, write_archive, write_incomplete,
)
from amphisim.simulation.build import prepare, runtime_source_digest
from amphisim.simulation.checkpoint import checkpoint_snapshot, load_checkpoint, restore
from amphisim.results.wake import WakeRecorder
from amphisim.simulation.run import simulate


def _metadata(model, result) -> dict:
    resolved = model.manifest()
    resolved["rotor_ids"] = list(model.geometry.rotor_ids)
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
    full = scenario["recording"]["level"] == "full"
    initial = None if result.history is None or not result.history.sample_count else {
        field: result.history[field][0] for field in (
            "position_world_m", "velocity_world_mps", "quaternion_wxyz", "omega_body_radps", "rpm", "duty",
        )
    }
    return {
        "schema_version": 1,
        "runtime_source_sha256": runtime_source_digest(),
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
        "mount_geometry": {"hub_arm_body_m": model.geometry.hub_arm_B,
                           "section_centers_body_m": model.geometry.section_arm_B},
        "rotor_radius_m": resolved["propulsion"]["propeller"]["params"]["D"] / 2,
        "trim": None if trim is None else asdict(trim),
        "initial_state": initial,
        "final_state": None if state is None else asdict(state) if full else {"step": state.step, "body": asdict(state.body)},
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


def execute(options, *, resource_root: Path, cancelled, progress=None, render=None, timings=None, plant_trial=None, model_options=None,
            saving=None, capture_unexpected=False) -> tuple[int, dict]:
    """Resolve, run and publish one CLI invocation. The callback only requests a stop."""
    start = perf_counter_ns()
    directory = None
    summary = {"scenario": options.scenario, "case": None, "output_dir": None,
               "passed": False, "checks": {}, "crossings": {}}
    try:
        overrides = getattr(options, "overrides", None)
        if options.config_overrides is not None:
            overrides = json.loads(Path(options.config_overrides).read_text(encoding="utf-8"))
            if not isinstance(overrides, dict):
                raise ValueError("config overrides must be a JSON object")
        cli = {key: value for key, value in (
            ("dt", options.dt), ("duration", options.duration), ("initial-yaw-deg", options.initial_yaw_deg),
        ) if value is not None}
        config = ScenarioResolver(resource_root).resolve(
            options.scenario, cli, overrides, water_surface=getattr(options, "water_surface", None)
        )
        summary.update(scenario=config.snapshot()["scenario_id"], case=config.snapshot()["case"])
        prepared_start = perf_counter_ns()
        model = prepare(config, resource_root, plant_trial=plant_trial, **(model_options or {}))
        if timings is not None:
            timings["resolve"] = prepared_start - start
            timings["prepare"] = perf_counter_ns() - prepared_start
        checkpoint = None if getattr(options, "resume", None) is None else load_checkpoint(options.resume)
        if checkpoint is not None:
            restore(model, checkpoint)
        output = options.output_dir
        root = getattr(options, "output_root", None)
        if root is not None:
            from tempfile import mkdtemp

            try:
                root.mkdir(parents=True, exist_ok=True)
                output = mkdtemp(prefix=f"{options.scenario}_", dir=root.resolve())
            except OSError as error:
                raise OSError(f"output_root: {error}") from error
            except ValueError as error:
                raise ValueError(f"output_root: {error}") from error
        directory = reserve_output_dir(output, _default_path(model))
    except (ValueError, OSError) as error:
        return 2, {**summary, "status": "parameter_error", "error": str(error), "error_type": type(error).__name__, "io_error": isinstance(error, OSError)}

    except Exception as error:
        if not capture_unexpected:
            raise
        return 1, {**summary, "status": "failed", "error": str(error), "error_type": type(error).__name__}

    summary["output_dir"] = str(directory)
    try:
        with TemporaryDirectory(dir=directory) as tmp:
            return _run_and_publish(model, checkpoint, directory, Path(tmp), summary, cancelled,
                                    progress, render, timings, saving=saving)
    except Exception as error:
        if not capture_unexpected:
            raise
        return 1, {**summary, "status": "failed", "error": str(error), "error_type": type(error).__name__}


def _run_and_publish(model, checkpoint, directory, scratch, summary, cancelled, progress=None, render=None, timings=None, *, saving=None):
    grid = model.wet_step.water.grid if model.wet_step is not None and model.wet_step.water is not None else None
    level = model.manifest()["scenario"]["recording"]["level"]
    writer = None

    def save_frame(mark):
        frame = mark.state.medium.frame
        writer.write(frame.step, frame.center_m, frame.eta_m, frame.rate_mps)

    if grid is not None and level == "full":
        writer = WakeRecorder(scratch, first_step=0 if checkpoint is None else checkpoint.state.step,
                              last_step=model.clock.intervals, stride=model.clock.wake_stride,
                              shape=grid.damping.shape, dt_s=model.clock.dt_s, dx_m=grid.dx)
    frames = DecisionFrames() if model.control is not None and level == "full" else None
    terminal = None

    def record_decision(view):
        nonlocal terminal
        if view.control_frame is not None:
            frames.append(view.current.step, view.control_frame, view.has_interval)
            if not view.has_interval:
                terminal = json_ready(asdict(view.control_decision.diagnostics)) if view.control_decision.diagnostics else None

    result = simulate(model, cancelled=cancelled, progress=progress, resume=checkpoint,
                      on_sample=None if frames is None else record_decision,
                      on_checkpoint=None if writer is None else save_frame)
    meta = _metadata(model, result)
    meta["recording_level"] = level
    report = None
    diagnostics = {}
    if result.initial_checkpoint is not None and level == "full":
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
        if saving is not None:
            saving()
        if meta["status"] == "complete":
            plots = meta["resolved_config"]["scenario"]["recording"]["plots"]
            wake_archive = None
            if writer is not None:
                save_frame(result.initial_checkpoint)
                meta["wake_grid"] = writer.describe(len(history["t"]))
                compression_start = perf_counter_ns()
                wake_archive = writer.finish(history)
                if timings is not None:
                    timings["wake_finish_and_compress"] = perf_counter_ns() - compression_start
            replay = None
            if frames is not None:
                identity = result.manifest["control_identity"]
                diagnostics["control_start.json"] = {
                    "version": 1, "identity": identity, "initial": result.manifest["control_initial"],
                    "nominal": model.control.nominal.export(), "dt_s": model.clock.dt_s,
                    "intervals": model.clock.intervals, "stride": model.clock.control_stride,
                    "period_s": model.clock.control_period_s,
                    "sensor_timing": result.manifest["observations"]["sensor_timing"],
                }
                diagnostics["control_terminal.json"] = {"diagnostics": terminal}
                if model.physical_digest is not None and result.manifest["first_sample_step"] == 0:
                    meta["manifest"]["physical_replay_sha256"] = model.physical_digest
                    diagnostics["plant_start.json"] = {
                        "version": 1, "physical_digest": model.physical_digest,
                        "rotor_ids": list(model.geometry.rotor_ids), "configuration": model._config.snapshot(),
                        "plant_options": json.loads(model.physical_options_json),
                    }
                replay = frames.arrays()
            publication_start = perf_counter_ns()
            write_archive(directory, meta, history, report, cancelled=cancelled,
                          render=render if plots else None, diagnostics=diagnostics, wake_archive=wake_archive, control_frames=replay)
            if timings is not None:
                timings["publish_archive"] = perf_counter_ns() - publication_start
        else:
            write_incomplete(directory, meta, report, diagnostics=diagnostics,
                             history=history if meta["status"] == "cancelled" and level != "summary" else None)
    except Exception as error:
        meta["status"] = "cancelled" if isinstance(error, ArchiveCancelled) else "failed"
        meta["failure"] = {"phase": "archive", "message": str(error), "error_type": type(error).__name__}
        if report is not None and not report["passed"] and meta["status"] != "cancelled":
            report["evaluation"] = assess({}, meta)["evaluation"]
            report["archive_failure"] = meta["failure"]
        else:
            report = assess({}, meta)
        try:
            write_incomplete(directory, meta, report, diagnostics=diagnostics,
                             history=history if meta["status"] == "cancelled" and level != "summary" else None)
        except OSError as diagnostic_error:
            report["diagnostic_error"] = str(diagnostic_error)
    summary.update(report, status=meta["status"], last_valid_step=meta["last_valid_step"])
    return (0 if summary["passed"] else 1), summary
