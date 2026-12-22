"""Alternate isolated frozen and candidate benchmark processes, verifying every output."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from amphisim.validation.cases import BENCHMARK_CASE
from amphisim.validation.comparison import compare_archives


def members(path):
    with ZipFile(path) as archive:
        result = {}
        for name in archive.namelist():
            with archive.open(name) as stream:
                result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return result


def benchmark(reference, frozen, output):
    candidate = Path(__file__).resolve().parents[2]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index in range(6):
        versions = [("reference", reference), ("candidate", candidate)]
        for label, cwd in versions if index % 2 == 0 else reversed(versions):
            target = output / f"{index}-{label}"
            start = perf_counter()
            subprocess.run([sys.executable, "-m", "amphisim.validation.benchmarks",
                            "--inputs", str(frozen / "inputs"), "--output-dir", str(target),
                            "--case", BENCHMARK_CASE], cwd=cwd, check=True,
                           env={**os.environ, "PYTHONPATH": str(cwd)})
            wall = perf_counter() - start
            case = json.loads((target / BENCHMARK_CASE / "case.json").read_text())
            archive = target / BENCHMARK_CASE / "archive"
            base = frozen / BENCHMARK_CASE / "archive"
            verify(base, archive, target)
            rows.append(dict(index=index, version=label, wall_s=wall, execute_s=case["execute_ns"]/1e9,
                             rss_bytes=case["peak_rss_bytes"], phase_ns=case["job_phase_ns"]))
            (output / "measurements.json").write_text(json.dumps(rows, indent=2))
    summarize(output)
    regressions(frozen, output)


def verify(base, archive, target):
    for file in ("history.npz", "wake_grid.npz"):
        if not (base / file).exists() and not (archive / file).exists():
            continue
        a, b = members(base / file), members(archive / file)
        if a != b:
            name = next(key for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key))
            mismatch = {"file": file, "member": name}
            if name in a and name in b:
                with np.load(base / file) as old, np.load(archive / file) as new:
                    x, y = old[name[:-4]], new[name[:-4]]
                    if x.shape == y.shape and np.any(x != y):
                        mismatch["index"] = np.unravel_index(np.argmax(x != y), x.shape)
            (target / "first_difference.json").write_text(json.dumps(mismatch, default=int))
            if file == "history.npz":
                compare_archives(base, archive, target / "step_window.json")
            raise ValueError(f"archive mismatch: {target}")
    if json.loads((archive / "assessment.json").read_text()) != json.loads((base / "assessment.json").read_text()):
        raise ValueError(f"assessment mismatch: {target}")


def regressions(frozen, output):
    for name in ("still_exit", "travel_exit", "dynamic_wake_exit", "sectional_exit"):
        target = output / ("regression-" + name)
        subprocess.run([sys.executable, "-m", "amphisim.validation.benchmarks", "--inputs",
                        str(frozen / "inputs"), "--case", name, "--output-dir", str(target)], check=True)
        verify(frozen / name / "archive", target / name / "archive", target)


def summarize(output):
    rows = json.loads((output / "measurements.json").read_text())
    for row in rows:
        target = output / f"{row['index']}-{row['version']}" / BENCHMARK_CASE
        case = json.loads((target / "case.json").read_text())
        clock = case["clock"]
        row["simulation_s"] = clock["phase_ns"]["total"] / 1e9
        row["step_s"] = clock["phase_ns"]["step"] / 1e9
        row["simulation_rss_bytes"] = clock["peak_rss_bytes"]
        row["realtime_factor"] = clock["duration_s"] / row["simulation_s"]
    metrics = ("wall_s", "execute_s", "simulation_s", "step_s", "rss_bytes",
               "simulation_rss_bytes", "realtime_factor")
    medians, ranges = {}, {}
    for label in ("reference", "candidate"):
        selected = [row for row in rows if row["version"] == label and row["index"]]
        if len(selected) < 5:
            raise ValueError(f"insufficient formal measurements for {label}")
        medians[label] = {key: median(row[key] for row in selected) for key in metrics}
        ranges[label] = {key: [min(row[key] for row in selected), max(row[key] for row in selected)]
                         for key in metrics}
    ratios = {key: medians["candidate"][key] / medians["reference"][key] for key in metrics}
    (output / "summary.json").write_text(json.dumps(dict(medians=medians, ranges=ranges, ratios=ratios,
        time_target=ratios["simulation_s"] <= .75, memory_target=ratios["rss_bytes"] <= .60,
        end_to_end_nonregression=ratios["wall_s"] <= 1), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "frozen", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    benchmark(args.reference.resolve(), args.frozen.resolve(), args.output.resolve())
