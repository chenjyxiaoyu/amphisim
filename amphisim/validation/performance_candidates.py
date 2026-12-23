"""Measure cumulative speedup candidates from immutable Git source snapshots."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from amphisim.validation.benchmarks import _digest
from amphisim.validation.cases import BENCHMARK_CASE
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import write
from amphisim.validation.performance_baseline import PROJECT, environment, measure, read_json


def _snapshot(revision, destination):
    commit = subprocess.check_output(["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
                                     cwd=PROJECT, text=True).strip()
    destination.mkdir()
    source = destination / "source.tar"
    with source.open("wb") as stream:
        subprocess.run(["git", "archive", commit, "amphisim"], cwd=PROJECT, check=True, stdout=stream)
    shutil.unpack_archive(source, destination)
    source.unlink()
    return commit


def compare(freeze_path, output, revisions, *, repetitions=2):
    """Run baseline, calculation, publication and wake writer revisions in alternating order."""
    if len(revisions) < 2 or repetitions < 2:
        raise ValueError("at least two revisions and two rounds are required")
    freeze_path, output = Path(freeze_path).resolve(), Path(output).resolve()
    freeze_digest = _digest(freeze_path)
    freeze = read_json(freeze_path)
    inputs = Path(freeze["input_root"])

    def verify_reference():
        verify_inputs(inputs, freeze["input_sha256"])
        for case in (BENCHMARK_CASE, "spectrum_coupled_exit"):
            spec = freeze["cases"][case]
            verify_inputs(Path(spec["archive"]), spec["archive_files"])

    verify_reference()
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="amphisim-candidates-") as directory:
        snapshots = [Path(directory) / str(index) for index in range(len(revisions))]
        identities = [_snapshot(revision, path) for revision, path in zip(revisions, snapshots, strict=True)]
        write(output / "protocol.json", {"commits": identities, "freeze_sha256": freeze_digest,
                                         "freeze_path": str(freeze_path), "repetitions": repetitions,
                                         "environment": environment()})
        rows = []

        def run(round_number, index, case, profile=False):
            target = output / f"{round_number}-{index}-{identities[index][:7]}-{case}"
            print(target.name, flush=True)
            measured = measure(freeze_path, freeze["cases"][case], case, target, profile,
                               project=snapshots[index])
            rows.append({**measured, "round": round_number, "commit": identities[index],
                         "case": case, "profile": profile, "path": target.name})
            write(output / "measurements.json", rows)

        for index in range(len(revisions)):
            run("warmup", index, BENCHMARK_CASE)
        for round_number in range(1, repetitions + 1):
            order = range(len(revisions))
            for index in order if round_number % 2 else reversed(order):
                run(round_number, index, BENCHMARK_CASE)
        for index in (0, len(revisions) - 1):
            run("dense", index, "spectrum_coupled_exit")
        run("profile", len(revisions) - 1, BENCHMARK_CASE, True)
    if _digest(freeze_path) != freeze_digest:
        raise ValueError("freeze changed during the trial")
    verify_reference()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze")
    parser.add_argument("output")
    parser.add_argument("revisions", nargs="+")
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args(sys.argv[1:])
    compare(args.freeze, args.output, args.revisions, repetitions=args.repetitions)
