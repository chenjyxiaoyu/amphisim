"""Freeze inputs and archive the standard full-system regression cases."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from amphisim.results.reader import open_archive
from amphisim.results.six_dof import json_ready
from amphisim.simulation.job import execute
from amphisim.validation.cases import BENCHMARK_CASE, CASE_OVERRIDES, SPECTRUM_CLOCKS, STANDARD_CASES


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(json_ready(value), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _freeze_inputs(source, target):
    files = sorted((*source.joinpath("configs").rglob("*.json"),
                    source / "data/spectrum_48_seed15.json", source / "data/measurements/figure_samples.csv",
                    source / "requirements.txt"))
    for case in STANDARD_CASES:
        if not (source / "configs/scenarios" / f"{case}.json").is_file():
            raise ValueError(f"standard scenario is missing: {case}")
    digests = {}
    for path in files:
        relative = path.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        digests[relative.as_posix()] = _digest(destination)
    _write(target / "sha256.json", digests)
    return digests


def _archive_evidence(path, report):
    config_path = path / "config.json"
    if not config_path.is_file():
        return {}
    config = json.loads(config_path.read_text())
    resolved = config["resolved_config"]
    metadata = {
        "model": {"archive_kind": config["archive_kind"], "effective_models": resolved["effective_models"],
                  "active_capabilities": resolved["active_capabilities"], "model_digest": resolved.get("model_digest"),
                  "static_table": resolved["static_table"], "drive": resolved["drive_source"]},
        "initial_state": config["initial_state"], "trim": config["trim"],
        "clock": config["runtime"], "wake_clock": resolved.get("wake_clock"),
        "stability": {"status": report.get("stability", "not_applicable"),
                      **{key: value for key, value in report["metrics"].items() if key.startswith("stability_")}},
    }
    archive = None
    if config["status"] == "complete":
        archive = open_archive(path)
        history = archive.history
    elif (path / "partial_history.npz").is_file():
        with np.load(path / "partial_history.npz", allow_pickle=False) as partial:
            history = dict(partial)
    else:
        history = {}
    metadata["samples"] = len(history.get("t", ()))
    metadata["intervals"] = max(0, metadata["samples"] - 1)
    rotors = {}
    for index, rotor in enumerate(config["rotor_ids"]):
        rpm = history["rpm"][:, index] if metadata["samples"] else None
        current = history["I"][:, index] if metadata["samples"] else None
        rotors[rotor] = {
            "rpm_min": None if rpm is None else rpm.min(),
            "rpm_max": None if rpm is None else rpm.max(),
            "peak_current_A": None if current is None else current.max(),
            "domains": {name: rule["rotors"][rotor] for name, rule in report.get("domains", {}).items()},
            "crossings": {surface: events.get(rotor, []) for surface, events in report["crossings"].items()},
        }
    metadata["rotors"] = rotors
    waves = config["wave_components"]
    metadata["waves"] = {"seed": waves.get("seed"), "components": len(waves.get("omega_radps", ()))
                         } if isinstance(waves, dict) else None
    metadata["wake_frames"] = len(archive.wake["time_s"]) if archive is not None and archive.wake is not None else 0
    return metadata


def _classification(report):
    if report["status"] != "complete":
        return report["status"]
    if report["passed"]:
        return "passed"
    checks = report["checks"]
    health_checks = ("numerical_health", "physics_clock", "unit_attitude", "positive_effective_inertia",
                     "shaft_speed_in_map", "winding_current_in_range", "bus_converged", "body_residual",
                     "duty_in_range", "sample_count")
    if report.get("solver_healthy") is False or any(
        value is False and (key in health_checks or key.startswith("finite_"))
        for key, value in checks.items()
    ):
        return "numerical_health"
    if any(value is False for key, value in report["checks"].items() if key.endswith("_crossing")):
        return "crossing"
    if report["checks"].get("stable_final_second") is False:
        return "stability"
    return "task_checks"


def _run_case(case, inputs, output):
    scenario, patch = CASE_OVERRIDES.get(case, (case, {}))
    overrides = {**patch, "recording": {"level": "full", "plots": False}}
    _write(output / "overrides.json", overrides)
    destination = output / "archive"
    timing = {}
    start = perf_counter_ns()
    code, report = execute(SimpleNamespace(
        scenario=scenario, output_dir=str(destination), overrides=overrides, config_overrides=None,
        dt=None, duration=None, initial_yaw_deg=None, resume=None,
    ), resource_root=inputs, cancelled=lambda: False, timings=timing)
    elapsed = perf_counter_ns() - start
    simulation_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    evidence = _archive_evidence(destination, report)
    if report["status"] == "complete" and case in SPECTRUM_CLOCKS:
        wake_period, frames = SPECTRUM_CLOCKS[case]
        clock = evidence["clock"]
        if (clock["dt_s"], clock["duration_s"], evidence["wake_clock"]["period_s"]) != (.001, 10., wake_period):
            raise ValueError("full spectrum case differs from the specified physical or wake period")
        if (evidence["samples"], evidence["intervals"], evidence["wake_frames"], evidence["waves"]) != (
            10001, 10000, frames, {"seed": 15, "components": 48},
        ):
            raise ValueError("full spectrum case differs from the specified benchmark clocks or components")
    summary = {"case": case, "scenario": scenario, "classification": _classification(report), "exit_code": code,
               "status": report["status"], "passed": report["passed"], "checks": report["checks"],
               "first_failure": report.get("first_failure") or report.get("error"),
               "archive": "archive" if destination.exists() else None,
               "archive_failure": report.get("archive_failure"), "diagnostic_error": report.get("diagnostic_error"),
               "execute_ns": elapsed, "job_phase_ns": timing, "peak_rss_bytes": simulation_peak_rss *
               (1 if sys.platform == "darwin" else 1024),
               **evidence}
    _write(output / "case.json", summary)
    return summary


def run_baseline(source, output, *, case=None):
    """Snapshot the inputs once and run every selected case in its own process."""
    if case is not None and case not in (*STANDARD_CASES, BENCHMARK_CASE):
        raise ValueError(f"unknown standard case {case!r}")
    source, output = Path(source).resolve(), Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    digests = _freeze_inputs(source, inputs)
    cases = (case,) if case is not None else (*STANDARD_CASES, BENCHMARK_CASE)
    fingerprints = {p.relative_to(Path(__file__).resolve().parents[1]).as_posix(): _digest(p)
                    for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))}
    blas = StringIO()
    with redirect_stdout(blas):
        np.show_config()
    cpu = platform.processor() or platform.machine()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        cpu = next((line.partition(":")[2].strip() for line in cpu_info.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    threads = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                             "BLIS_NUM_THREADS"), "1")
    machine = {"platform": platform.platform(), "cpu": cpu, "worker_thread_environment": threads,
               "python": platform.python_version(), "numpy": np.__version__,
               "blas": blas.getvalue()}
    _write(output / "manifest.json", {"profile": "standard", "cases": cases, "machine": machine,
                                     "input_sha256": digests, "source_sha256": fingerprints})
    summaries = []
    for name in cases:
        directory = output / name
        directory.mkdir()
        start = perf_counter_ns()
        with (directory / "worker.log").open("x") as log:
            process = subprocess.run([sys.executable, "-m", __spec__.name, "--worker", "--case", name,
                                      "--inputs", str(inputs), "--output-dir", str(directory)],
                                     stdout=log, stderr=subprocess.STDOUT, check=False, env={**os.environ, **threads})
        elapsed = perf_counter_ns() - start
        report_path = directory / "case.json"
        if not report_path.is_file():
            _write(report_path, {"case": name, "status": "worker_failed", "classification": "worker_failed",
                                 "passed": False, "exit_code": process.returncode,
                                 "first_failure": "See worker.log and archive diagnostics"})
        report = json.loads(report_path.read_text())
        summaries.append({**report, "case_path": name, "process_wall_ns": elapsed})
        print(f"{name} {report['classification']} {elapsed / 1e9:.3f} s", flush=True)
    suite = {"passed": all(report["passed"] for report in summaries), "cases": summaries}
    _write(output / "baseline.json", suite)
    return suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case", choices=(*STANDARD_CASES, BENCHMARK_CASE))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if args.case is None:
                parser.error("--worker requires --case")
            return int(not _run_case(args.case, args.inputs, args.output_dir)["passed"])
        return int(not run_baseline(args.inputs, args.output_dir, case=args.case)["passed"])
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
