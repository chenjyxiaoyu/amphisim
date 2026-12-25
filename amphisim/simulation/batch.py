"""Run independent seeded wave trials and rebuild statistics from committed results."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
from math import sqrt
from multiprocessing import get_context
import os
from pathlib import Path
import signal
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event, Lock
from time import monotonic
from types import SimpleNamespace

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.reader import open_archive
from amphisim.results.six_dof import json_ready, reserve_output_dir
from amphisim.results.trajectory import trajectory_statistics
from amphisim.simulation.build import prepare
from amphisim.simulation.job import execute

_SPAWN_ENVIRONMENT_LOCK = Lock()

OUTCOMES = ("success", "unstable", "diverged", "insufficient_observation", "incomplete",
            "program_error", "io_error")


def classify_trial(config, assessment):
    status = config["status"]
    failure = config.get("failure") or {}
    if status == "cancelled":
        return "incomplete"
    if status != "complete":
        kind, phase = failure.get("error_type"), failure.get("phase")
        if kind in {"OSError", "PermissionError", "FileNotFoundError", "FileExistsError"}:
            return "io_error"
        if phase == "step" and kind in {"StepError", "FloatingPointError", "LinAlgError", "OverflowError", "BusSolveError", "ShaftSolveError"}:
            return "diverged"
        return "program_error"
    if not assessment.get("solver_healthy", assessment["checks"].get("numerical_health", False)):
        return "diverged"
    stability = assessment.get("stability")
    if stability in {"insufficient_window", "unavailable", None}:
        return "insufficient_observation"
    return "success" if stability == "passed" and assessment["checks"]["numerical_health"] else "unstable"


def _wilson(success, total):
    if total == 0:
        return None
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z*z / total
    center = (p + z*z / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z*z / (4 * total**2)) / denominator
    return [0. if success == 0 else max(0., center - radius),
            1. if success == total else min(1., center + radius)]


def summarize(rows):
    counts = dict.fromkeys(OUTCOMES, 0)
    for row in rows:
        counts[row["outcome"]] += 1
    success = counts["success"]
    assessed = success + counts["unstable"]
    total = len(rows)
    evaluations = [row.get("evaluation") for row in rows]
    axes = {}
    for axis in ("integrity", "numerical", "physics", "convergence", "mission", "domains"):
        totals = {}
        for e in evaluations:
            status = "unknown"
            if e and axis == "domains":
                statuses = {d["status"] for d in e[axis].values()}
                if "outside" in statuses:
                    status = "outside"
                elif "known" in statuses:
                    status = "no_known_exceedance"
                elif statuses == {"not_applicable"}:
                    status = "not_applicable"
            elif e:
                status = e[axis]["status"]
            totals[status] = totals.get(status, 0) + 1
        axes[axis] = totals
    return {"evaluations": evaluations, "evaluation_counts": axes, "counts": counts, "total": total, "stability_denominator": assessed,
            "stable_rate": success / assessed if assessed else None,
            "stable_rate_ci95": _wilson(success, assessed),
            "all_trial_success_fraction": success / total if total else None,
            "all_trial_success_ci95": _wilson(success, total),
            "incomplete_fraction": counts["incomplete"] / total if total else None,
            "exception_fraction": (counts["program_error"] + counts["io_error"]) / total if total else None}


def _atomic(path, write, binary=False):
    with NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                            encoding=None if binary else "utf-8", delete=False) as stream:
        pending = Path(stream.name)
        try:
            write(stream)
            stream.close()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def _json(path, payload):
    _atomic(path, lambda stream: json.dump(json_ready(payload), stream, allow_nan=False, indent=2))


@dataclass(frozen=True, slots=True)
class Trial:
    number: int
    seed: int

    @property
    def name(self):
        return f"trial_{self.number:04d}"

    def row(self, outcome, **details):
        return {"number": self.number, "seed": self.seed, "outcome": outcome, **details}


def runtime_source_digest():
    """Fingerprint the implementation independently of the current Git checkout."""
    package = Path(__file__).resolve().parents[1]
    digest = sha256()
    for source in sorted(package.rglob("*.py")):
        relative = source.relative_to(package)
        if relative.parts[0] != "validation":
            digest.update(relative.as_posix().encode() + b"\0")
            digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def _controller_metadata(meta):
    snapshot = meta["resolved_config"]
    identity = snapshot.get("control_identity", {})
    return {
        "mode": snapshot["controller_id"], "protocol": snapshot.get("control_protocol", "historical"),
        "identity": identity, "clock": snapshot.get("control_clock"),
        "sensor_timing": snapshot["observations"].get("sensor_timing"),
        "recording_level": meta["recording_level"],
        "replay_inputs_declared": "replay_input" in meta,
    }


def _shared_controller_identity(snapshot):
    identity = dict(snapshot.get("control_identity", {}))
    # The combined identity is seed-specific. The nominal controller is common.
    identity.pop("physical_and_control_sha256", None)
    return identity


def _matches_trial(meta, trial, plan):
    snapshot = meta["resolved_config"]
    expected = plan["resolved"]
    environment = snapshot["environment"]
    actual_surface = {key: value for key, value in environment["water_surface"].items() if key != "seed"}
    expected_surface = {key: value for key, value in expected["environment"]["water_surface"].items() if key != "seed"}
    actual_scenario = {key: value for key, value in snapshot["scenario"].items() if key != "wave_seed"}
    return (
        meta["scenario_id"] == plan["scenario"]
        and snapshot["requested"]["overrides"] == {**plan["overrides"], "wave_seed": trial.seed}
        and environment["water_surface"].get("seed") == trial.seed
        and snapshot["background_wave"].get("seed") == trial.seed
        and actual_scenario == expected["scenario"]
        and _shared_controller_identity(snapshot) == _shared_controller_identity(expected)
        and snapshot.get("controller_id") == expected.get("controller_id")
        and snapshot.get("control_clock") == expected.get("control_clock")
        and snapshot["observations"] == expected["observations"]
        and {**environment, "water_surface": actual_surface} == {**expected["environment"], "water_surface": expected_surface}
        and all(snapshot[key] == expected[key] for key in ("vehicle", "propulsion", "controller", "effective_models", "static_table"))
    )


def _run_trial(trial, directory, root, plan, stop_file, cancelled=None):
    def stop():
        return stop_file.exists() or (cancelled is not None and cancelled())

    try:
        with TemporaryDirectory(prefix=".trial-", dir=directory) as tmp:
            staged = Path(tmp) / trial.name
            options = SimpleNamespace(scenario=plan["scenario"], overrides={**plan["overrides"], "wave_seed": trial.seed},
                                      dt=None, duration=None, initial_yaw_deg=None, config_overrides=None,
                                      output_dir=str(staged))
            _, outcome = execute(options, resource_root=root, cancelled=stop)
            if outcome["status"] == "cancelled" or (stop() and outcome["status"] != "complete"):
                return trial.row("incomplete")
            if outcome["status"] == "parameter_error":
                return trial.row("io_error" if outcome.get("io_error") else "program_error", error=outcome["error"])
            meta = json.loads((staged / "config.json").read_text())
            if (staged / "failure.json").exists():
                meta = json.loads((staged / "failure.json").read_text())["config"]
            if not _matches_trial(meta, trial, plan):
                return trial.row("program_error", error="resolved trial inputs differ from the batch plan")
            row = trial.row(classify_trial(meta, outcome), status=meta["status"],
                            evaluation=outcome.get("evaluation"), stability=outcome.get("stability"), checks=outcome.get("checks"),
                            failure=meta.get("failure"), peak_rss_bytes=meta["runtime"]["peak_rss_bytes"],
                            controller=_controller_metadata(meta))
            if row["outcome"] in {"io_error", "program_error"}:
                return row
            _json(staged / "trial.json", row)
            staged.rename(directory / trial.name)
            return row
    except OSError as error:
        return trial.row("io_error", error=str(error))
    except Exception as error:
        return trial.row("program_error", error=f"{type(error).__name__}: {error}")


def _committed(directory, trial, plan, root):
    path = directory / trial.name
    if path.is_symlink():
        raise ValueError(f"unsafe trial path: {path}")
    if not path.exists():
        return None
    row = json.loads((path / "trial.json").read_text())
    meta = json.loads((path / "config.json").read_text())
    if (path / "failure.json").exists():
        meta = json.loads((path / "failure.json").read_text())["config"]
    if (row["number"] != trial.number or row["seed"] != trial.seed or row["outcome"] not in OUTCOMES
        or row["status"] != meta["status"] or not _matches_trial(meta, trial, plan)):
        raise ValueError(f"trial metadata disagrees with plan: {trial.name}")
    if "control_identity" in plan["resolved"]:
        config = ScenarioResolver(root).resolve(plan["scenario"], overrides={
            **plan["overrides"], "wave_seed": trial.seed,
        })
        identity = prepare(config, root).manifest()["control_identity"]
        if meta["resolved_config"]["control_identity"] != json_ready(identity):
            raise ValueError(f"trial controller and physical identity changed: {trial.name}")
        if row.get("controller") != _controller_metadata(meta):
            raise ValueError(f"trial controller metadata disagrees with archive: {trial.name}")
    if meta["status"] == "complete":
        archive = open_archive(path)
        row["evaluation"] = archive.assessment["evaluation"]
        if row.get("controller", {}).get("replay_inputs_declared") and not {
            "control_replay", "plant_replay",
        } <= archive.capabilities:
            raise ValueError(f"trial replay capability degraded: {trial.name}")
        if classify_trial(archive.config, archive.assessment) != row["outcome"]:
            raise ValueError(f"trial outcome disagrees with archive: {trial.name}")
    if row["outcome"] in {"io_error", "program_error", "incomplete"}:
        raise ValueError(f"unexpected uncommitted trial directory: {trial.name}")
    return row


def _publish(directory, rows, performance):
    summary = {**summarize(rows), "performance": performance}
    _json(directory / "summary.json", summary)

    def write_csv(stream):
        keys = ("number", "seed", "outcome", "status", "stability", "peak_rss_bytes", "error", "failure")
        writer = csv.DictWriter(stream, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    _atomic(directory / "trials.csv", write_csv)
    return summary


def _statistics(directory, rows, snapshot):
    clock, reference, paths, numbers = None, None, [], []
    for row in rows:
        if row["outcome"] not in {"success", "unstable", "insufficient_observation"}:
            continue
        archive = open_archive(directory / f"trial_{row['number']:04d}")
        h = archive.history
        if not h:
            continue
        if clock is not None and not np.array_equal(clock, h["t"]):
            raise ValueError("committed trajectories disagree on the sample clock")
        clock = h["t"]
        if reference is None:
            reference = h.get("reference_position_world_m")
        paths.append(h["position_world_m"])
        numbers.append(row["number"])
    path = directory / "trajectory_statistics.npz"
    if paths:
        scenario = snapshot["scenario"]
        ref = scenario["reference"]
        xy = scenario["initial_position_xy_m"]
        start = [*xy, ref["initial_z_m"]]
        end = [*xy, ref["target_z_m"]]
        if reference is not None and snapshot["scenario"]["reference"]["reference_mode"] == "inclined":
            start, end = reference[0], reference[-1]
        data = trajectory_statistics(clock, paths, start, end)
        _atomic(path, lambda stream: np.savez(stream, trial_numbers=numbers, **data), binary=True)
    else:
        path.unlink(missing_ok=True)
    return len(paths)


def _resident_bytes(processes):
    total = 0
    for pid in processes:
        try:
            pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
            total += pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, IndexError, ValueError):
            pass
    return total


def _worker_limit(requested, model, level):
    if type(requested) is not int or requested < 1:
        raise ValueError("workers must be a positive integer")
    limit = min(requested, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    try:
        available_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))
        relative_cgroup = next((line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                                if line.startswith("0::")), "/")
        group = Path("/sys/fs/cgroup") / relative_cgroup.lstrip("/")
        available = available_kib * 1024
        try:
            maximum = (group / "memory.max").read_text().strip()
            if maximum != "max":
                available = min(available, int(maximum) - int((group / "memory.current").read_text()))
        except OSError:
            pass
        estimate = 128 * 1024**2 + (model.clock.intervals + 1) * 8192
        water = None if model.wet_step is None else model.wet_step.water
        if level == "full" and water is not None and water.grid is not None:
            frames = model.clock.intervals // model.clock.wake_stride + 1
            estimate += frames * water.grid.damping.size * 16
        limit = min(limit, max(1, (available - _resident_bytes([os.getpid()]) - 128 * 1024**2) // estimate))
    except (OSError, StopIteration, ValueError):
        pass
    return limit

def _initialize_worker():
    # The parent owns cancellation and signals each active run at a commit boundary.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def _parallel(pending, args, limit, cancelled, accept, performance):
    threads = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    old = {key: os.environ.get(key) for key in threads}
    os.environ.update(dict.fromkeys(threads, "1"))
    stop_file = args[-1]
    queue = iter(pending)
    try:
        with ProcessPoolExecutor(limit, mp_context=get_context("spawn"), initializer=_initialize_worker) as pool:
            futures = {}
            exhausted = False
            try:
                while futures or not exhausted:
                    stopping = cancelled()
                    if stopping:
                        stop_file.touch()
                        exhausted = True
                    while not exhausted and len(futures) < limit:
                        trial = next(queue, None)
                        if trial is None:
                            exhausted = True
                        else:
                            futures[pool.submit(_run_trial, trial, *args)] = trial
                    performance["peak_in_flight"] = max(performance["peak_in_flight"], len(futures))
                    performance["sampled_peak_concurrent_rss_bytes"] = max(
                        performance["sampled_peak_concurrent_rss_bytes"],
                        _resident_bytes([os.getpid(), *pool._processes]),
                    )
                    if not futures:
                        continue
                    done, _ = wait(futures, timeout=.05, return_when=FIRST_COMPLETED)
                    for future in done:
                        trial = futures.pop(future)
                        try:
                            row = future.result()
                        except KeyboardInterrupt:
                            if not cancelled():
                                raise
                            row = trial.row("incomplete")
                        except Exception as error:
                            row = trial.row("program_error", error=str(error))
                        accept(row)
            finally:
                stop_file.touch()
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_batch(scenario, seeds, output, *, resource_root, workers=1, resume=False,
              overrides=None, cancelled=lambda: False, progress=None):
    seeds = tuple(seeds)
    if any(type(seed) is not int or not 0 <= seed <= 2**32 - 1 for seed in seeds) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty, distinct uint32 integers")
    root = Path(resource_root).resolve()
    patch = {} if overrides is None else overrides.copy()
    patch["recording"] = {"level": "trajectory", **patch.get("recording", {}), "plots": False}
    if patch["recording"]["level"] == "summary" or "wave_seed" in patch:
        raise ValueError("batch requires full or trajectory recording and independent seed arguments")
    config = ScenarioResolver(root).resolve(scenario, overrides=patch)
    snapshot = config.snapshot()
    surface = snapshot["environment"]["water_surface"]
    height = surface.get("significant_height_m", surface.get("height_m", surface.get("amplitude_m", 0)))
    if (snapshot["scenario"]["crossing"] not in {"entry", "exit"} or surface["mode"] not in {"random", "spectrum"}
        or "components" in surface or height <= 0):
        raise ValueError("batch requires an entry or exit scenario with positive, generated random or spectrum waves")
    model = prepare(config, root)
    plan = {"schema_version": 1, "scenario": scenario, "seeds": list(seeds),
            "overrides": patch, "resolved": model.manifest()}
    if model.control is not None:
        plan["runtime_source_sha256"] = runtime_source_digest()
    limit = min(len(seeds), _worker_limit(workers, model, patch["recording"]["level"]))
    if resume:
        if not str(output).strip() or Path(output).is_symlink():
            raise ValueError("unsafe batch output directory")
        directory = Path(output).resolve(strict=True)
        if not (directory / "batch.json").is_file():
            raise ValueError("resume requires an existing batch plan")
    else:
        directory = reserve_output_dir(str(output), Path("runs/batch"))
    with (directory / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("batch output directory is already active") from error
        if resume:
            if json.loads((directory / "batch.json").read_text()) != json_ready(plan):
                raise ValueError("batch plan differs from saved configuration or seed mapping")
        else:
            _json(directory / "batch.json", plan)
        return _schedule(directory, plan, root, snapshot, limit, cancelled, progress)


def _schedule(directory, plan, root, snapshot, limit, cancelled, progress):
    started = monotonic()
    stop_file = directory / ".stop"
    stop_file.unlink(missing_ok=True)
    trials = [Trial(i, seed) for i, seed in enumerate(plan["seeds"], 1)]
    initial = [_committed(directory, trial, plan, root) for trial in trials]
    rows = [row if row is not None else trial.row("incomplete") for trial, row in zip(trials, initial, strict=True)]
    pending = [trial for trial, row in zip(trials, initial, strict=True) if row is None]
    if pending:
        (directory / ".incomplete").touch()
    performance = {"worker_limit": limit, "peak_in_flight": 0, "sampled_peak_concurrent_rss_bytes": _resident_bytes([os.getpid()]),
                   "trials_reused": len(trials) - len(pending), "completion_order": []}

    def accept(row):
        rows[row["number"] - 1] = row
        performance["completion_order"].append(row["number"])
        _publish(directory, rows, performance)
        if progress is not None:
            progress(row)

    _publish(directory, rows, performance)
    args = (directory, root, plan, stop_file)
    try:
        if limit == 1:
            for trial in pending:
                if cancelled():
                    break
                performance["peak_in_flight"] = 1
                row = _run_trial(trial, *args, cancelled=cancelled)
                performance["sampled_peak_concurrent_rss_bytes"] = max(
                    performance["sampled_peak_concurrent_rss_bytes"], _resident_bytes([os.getpid()]),
                    row.get("peak_rss_bytes", 0),
                )
                accept(row)
        elif pending:
            with _SPAWN_ENVIRONMENT_LOCK:
                _parallel(pending, args, limit, cancelled, accept, performance)
    finally:
        stop_file.unlink(missing_ok=True)
    performance["trajectory_reads"] = _statistics(directory, rows, snapshot)
    performance["wall_s"] = monotonic() - started
    completed = sum(rows[number - 1]["outcome"] != "incomplete" for number in performance["completion_order"])
    performance["trials_per_hour"] = completed * 3600 / performance["wall_s"]
    summary = _publish(directory, rows, performance)
    if not any(row["outcome"] in {"incomplete", "program_error", "io_error"} for row in rows):
        (directory / ".incomplete").unlink(missing_ok=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="spectrum_coupled_exit")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config-overrides", type=Path)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args(argv)
    stop = Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        overrides = None if options.config_overrides is None else json.loads(options.config_overrides.read_text())
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("config overrides must be a JSON object")
        summary = run_batch(options.scenario, options.seeds, options.output_dir,
                            resource_root=Path(__file__).resolve().parents[2], workers=options.workers,
                            resume=options.resume, overrides=overrides, cancelled=stop.is_set)
        print(json.dumps(summary, allow_nan=False))
        return int(any(summary["counts"][key] for key in ("incomplete", "program_error", "io_error")))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
