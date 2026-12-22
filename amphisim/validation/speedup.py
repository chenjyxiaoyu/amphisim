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
            equal = all(members(archive / file) == members(base / file)
                        for file in ("history.npz", "wake_grid.npz"))
            if not equal:
                compare_archives(base, archive, target / "first_difference.json")
                raise ValueError(f"archive mismatch: {target}")
            rows.append(dict(index=index, version=label, wall_s=wall, execute_s=case["execute_ns"]/1e9,
                             rss_bytes=case["peak_rss_bytes"], phase_ns=case["job_phase_ns"]))
            (output / "measurements.json").write_text(json.dumps(rows, indent=2))
    medians = {}
    for label in ("reference", "candidate"):
        selected = [row for row in rows if row["version"] == label and row["index"]]
        medians[label] = {key: median(row[key] for row in selected)
                          for key in ("wall_s", "execute_s", "rss_bytes")}
        medians[label]["realtime_factor"] = 10 / medians[label]["execute_s"]
    ratios = {key: medians["candidate"][key] / medians["reference"][key]
              for key in ("wall_s", "execute_s", "rss_bytes")}
    (output / "summary.json").write_text(json.dumps(dict(medians=medians, ratios=ratios,
        time_target=ratios["execute_s"] <= .75, memory_target=ratios["rss_bytes"] <= .60), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "frozen", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    benchmark(args.reference.resolve(), args.frozen.resolve(), args.output.resolve())
