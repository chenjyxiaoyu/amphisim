"""Measure the task 09 frozen workloads in serial, isolated processes."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.simulation.job import execute
from amphisim.validation.benchmarks import _digest
from amphisim.validation.cases import BENCHMARK_CASE, SPECTRUM_CLOCKS
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import write
from amphisim.validation.profile_steps import ArchiveProfile
from amphisim.validation.speedup import verify

CASES = (BENCHMARK_CASE, "spectrum_coupled_exit")
THREADS = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
PROJECT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_case(case, model, runtime, sample_count, frames):
    """Check the effective clocks and workload rather than just requested overrides."""
    period, expected_frames = SPECTRUM_CLOCKS[case]
    checks = (
        model["scenario_id"] == "spectrum_coupled_exit",
        model["scenario"]["recording"] == {"level": "full", "plots": False},
        model["environment"]["water_surface"]["seed"] == 15,
        model["background_wave"]["seed"] == 15 and all(
            len(model["background_wave"][key]) == 48
            for key in ("omega_radps", "amplitude_m", "phase_rad", "wavevector_radpm")),
        model["control_clock"] == {"period_s": .001, "stride": 1},
        model["wake_clock"]["period_s"] == runtime["wake_period_s"] == period,
        model["wake_clock"]["active"] and model["wake_clock"]["stride"] == round(period / .001),
        runtime["duration_s"] == 10. and runtime["dt_s"] == runtime["control_period_s"] == .001,
        runtime["intervals"] == 10000 and runtime["first_sample_step"] == 0,
        sample_count == 10001 and frames == expected_frames,
    )
    if not all(checks):
        raise ValueError(f"{case}: frozen workload mismatch at checks {[i for i, ok in enumerate(checks) if not ok]}")


def validate_freeze(path):
    freeze = read_json(path)
    if freeze.get("schema_version") != 1:
        raise ValueError("unsupported task 09 freeze schema")
    inputs = Path(freeze["input_root"])
    verify_inputs(inputs, freeze["input_sha256"])
    verify_inputs(PROJECT / "amphisim", {name: digest for name, digest in freeze["source_sha256"].items()
                                        if not name.startswith("validation/")})
    for case in CASES:
        spec = freeze["cases"][case]
        baseline = Path(spec["archive"])
        verify_inputs(baseline, spec["archive_files"])
        config = read_json(baseline / "config.json")
        resolved = ScenarioResolver(inputs).resolve(spec["scenario"], overrides=spec["overrides"])
        prepared = json_ready(prepare(resolved, inputs).manifest())
        for current in (prepared, archived_model(config)):
            if current != spec["model"]:
                drift = sorted(k for k in current.keys() | spec["model"].keys()
                               if current.get(k) != spec["model"].get(k))
                raise ValueError(f"{case}: model drift in {drift}")
        validate_case(case, prepared, config["runtime"], spec["samples"], config["wake_grid"]["frames"])
        verify_metadata(case, spec, config)
    return freeze


def archived_model(config):
    return {key: value for key, value in config["resolved_config"].items() if key != "rotor_ids"}


def verify_metadata(case, spec, config):
    validate_case(case, config["resolved_config"], config["runtime"],
                  config["manifest"]["history"]["samples"], config["wake_grid"]["frames"])
    if (config["status"] != "complete" or archived_model(config) != spec["model"]
            or config["resolved_config"].get("rotor_ids") != config["rotor_ids"]
            or config["manifest"]["history"]["fields"] != spec["channels"]
            or sorted(config["wake_grid"]["fields"]) != spec["wake_channels"]):
        raise ValueError(f"{case}: published model, completion, or field inventory differs from freeze")


def worker(freeze_path, case, target, profile):
    freeze = read_json(freeze_path)
    spec = freeze["cases"][case]
    probe = ArchiveProfile(Path(spec["archive"])) if profile else None
    destination = target / "archive"
    options = SimpleNamespace(scenario=spec["scenario"], overrides=spec["overrides"], output_dir=str(destination),
                              config_overrides=None, dt=None, duration=None, initial_yaw_deg=None, resume=None)
    timing = {}
    start = perf_counter_ns()
    code, assessment = execute(options, resource_root=Path(freeze["input_root"]), cancelled=lambda: False,
                               progress=None if probe is None else probe.progress, timings=timing)
    elapsed = perf_counter_ns() - start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    write(target / "worker.json", {"execute_ns": elapsed, "peak_rss_bytes": peak_rss,
                                    "job_phase_ns": timing, "summary": assessment,
                                    "exit_code": code})
    if code:
        raise RuntimeError(f"{case}: run failed, see {target / 'worker.json'}")
    verify_metadata(case, spec, read_json(destination / "config.json"))
    if probe is not None:
        probe.publish(target)


def sample_process(directory, pid):
    """Sample staged storage and Linux process RSS using archive file milestones."""
    files = {}
    names = set()
    for path in directory.glob("*/*"):
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        names.add(path.name)
        files[info.st_dev, info.st_ino] = (info.st_blocks * 512, info.st_size)
    allocated, logical = (tuple(sum(column) for column in zip(*files.values())) if files else (0, 0))
    if "config.json" in names or "history.npz" in names:
        phase = "archive_publish"
    elif "lower_xy_m.npy" in names or "wake_grid.npz" in names:
        phase = "wake_finalize_compress"
    elif "height_m.npy" in names:
        phase = "simulate_and_record"
    else:
        phase = "startup_or_cleanup"
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except (FileNotFoundError, ProcessLookupError):
        lines = []
    status = {line.split()[0]: int(line.split()[1]) for line in lines
              if line.startswith(("VmRSS:", "RssAnon:", "RssFile:", "RssShmem:", "Threads:"))}
    resident = {name: status.get(key, 0) * 1024 for name, key in (
        ("total", "VmRSS:"), ("anonymous", "RssAnon:"), ("file", "RssFile:"), ("shared", "RssShmem:"),
    )}
    return phase, allocated, logical, resident, status.get("Threads:", 0)


def measure(freeze_path, spec, case, target, profile=False, *, project=PROJECT):
    target.mkdir()
    args = [sys.executable, "-B", "-m", "amphisim.validation.performance_baseline",
            str(freeze_path), str(target), "--worker", case]
    if profile:
        args.append("--profile")
    env = {**os.environ, **THREADS, "PYTHONPATH": str(project)}
    peak_disk = peak_logical = peak_threads = 0
    resident_by_stage = {}
    start = perf_counter_ns()
    with (target / "worker.log").open("wb") as log:
        with subprocess.Popen(args, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            while True:
                stage, allocated, logical, rss, threads = sample_process(target / "archive", child.pid)
                if rss["total"] > resident_by_stage.get(stage, {}).get("total", 0):
                    resident_by_stage[stage] = rss
                peak_threads = max(peak_threads, threads)
                peak_disk, peak_logical = max(peak_disk, allocated), max(peak_logical, logical)
                try:
                    child.wait(timeout=.02)
                    break
                except subprocess.TimeoutExpired:
                    pass
    wall = perf_counter_ns() - start
    archive = target / "archive"
    result = {"process_wall_ns": wall, "sampled_temporary_allocated_peak_bytes": peak_disk,
              "sampled_temporary_logical_peak_bytes": peak_logical, "return_code": child.returncode,
              "sampled_stage_rss_bytes": {stage: rss["total"] for stage, rss in resident_by_stage.items()},
              "sampled_stage_rss_breakdown_bytes": resident_by_stage, "sampled_peak_process_threads": peak_threads}
    metrics = target / "measurement.json"
    write(metrics, result)
    if child.returncode:
        raise RuntimeError(f"worker failed, see {target / 'worker.log'}")
    result.update(read_json(target / "worker.json"))
    config = read_json(archive / "config.json")
    result.update(simulation_phase_ns=config["runtime"]["phase_ns"],
                  simulation_peak_rss_bytes=config["runtime"]["peak_rss_bytes"],
                  output_bytes={p.name: p.stat().st_size for p in sorted(archive.iterdir()) if p.is_file()})
    write(metrics, result)
    verify(Path(spec["archive"]), archive, target)
    if _digest(archive / "initial_checkpoint.json") != spec["archive_files"]["initial_checkpoint.json"]:
        raise ValueError(f"{case}: initial checkpoint drift")
    result["verified"] = True
    write(metrics, result)
    return result


def environment():
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        np.show_config()
    cpu = Path("/proc/cpuinfo")
    cpu_info = [line.partition(":")[2].strip() for line in cpu.read_text().splitlines()
                if line.startswith("model name")] if cpu.exists() else []
    return dict(platform=platform.platform(), cpu=cpu_info[0] if cpu_info else platform.processor(),
                logical_cpu_count=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)),
                ram_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                python=sys.version, executable=sys.executable, numpy=np.__version__,
                numpy_config=stdout.getvalue(), worker_thread_environment=THREADS,
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
                source_sha256={str(p.relative_to(PROJECT)): _digest(p)
                               for p in sorted((PROJECT / "amphisim").rglob("*.py"))})


def run_baseline(freeze_path, output, *, repetitions=5):
    """Keep one warm-up and at least five unprofiled runs for each wake clock."""
    if repetitions < 5:
        raise ValueError("at least five formal runs per wake clock are required")
    freeze_path, output = Path(freeze_path).resolve(), Path(output).resolve()
    before = _digest(freeze_path)
    freeze = validate_freeze(freeze_path)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "freeze.json", freeze)
    identity = environment()
    write(output / "protocol.json", dict(environment=identity, freeze_path=str(freeze_path), freeze_sha256=before,
                                         repetitions=repetitions, disk_poll_interval_s=.02, cases=list(CASES)))
    rows = []
    for index in range(repetitions + 1):
        order = list(CASES)
        if index % 2:
            order.reverse()
        for case in order:
            target = output / f"{index:02d}-{case}"
            print(f"{target.name}: {'warm-up' if index == 0 else 'formal'}", flush=True)
            measured = measure(freeze_path, freeze["cases"][case], case, target)
            rows.append({**measured, "case": case, "round": index, "warmup": index == 0, "path": target.name})
            write(output / "measurements.json", rows)
    if _digest(freeze_path) != before:
        raise ValueError("task 09 freeze changed during measurement; rerun the baseline")
    verify_inputs(PROJECT, identity["source_sha256"])
    validate_freeze(freeze_path)
    summary = {}
    historical_root = Path(freeze["input_root"]).parent
    for case in CASES:
        selected = [r for r in rows if r["case"] == case and not r["warmup"]]
        history_path = historical_root / case / "case.json"
        historical = read_json(history_path)
        series = {key: [r[key] for r in selected] for key in (
            "execute_ns", "process_wall_ns", "peak_rss_bytes", "simulation_peak_rss_bytes",
            "sampled_temporary_allocated_peak_bytes", "sampled_temporary_logical_peak_bytes",
            "sampled_peak_process_threads",
        )}
        series["output_total_bytes"] = [sum(r["output_bytes"].values()) for r in selected]
        for field in ("job_phase_ns", "simulation_phase_ns", "sampled_stage_rss_bytes"):
            keys = sorted(set().union(*(row[field] for row in selected)))
            series.update({f"{field}.{key}": [r[field][key] for r in selected if key in r[field]] for key in keys})
        summary[case] = {"direct": {key: {"median": median(values), "min": min(values), "max": max(values)}
                                    for key, values in series.items()},
                         "historical_task_49": {"path": str(history_path), "sha256": _digest(history_path),
                                                "simulation_ns": historical["clock"]["phase_ns"]["total"],
                                                "execute_ns": historical["execute_ns"],
                                                "peak_rss_bytes": historical["peak_rss_bytes"]}}
    write(output / "timing-summary.json", summary)
    print("Profiling primary workload", flush=True)
    measure(freeze_path, freeze["cases"][BENCHMARK_CASE], BENCHMARK_CASE, output / "profile", profile=True)
    if _digest(freeze_path) != before:
        raise ValueError("task 09 freeze changed during profiling; rerun the baseline")
    verify_inputs(PROJECT, identity["source_sha256"])
    write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.freeze, args.worker, args.output, args.profile)
    else:
        run_baseline(args.freeze, args.output, repetitions=args.repetitions)


if __name__ == "__main__":
    main()
