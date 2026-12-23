"""Summarize completed two-revision trials from performance_candidates."""

import argparse
from pathlib import Path
from statistics import median

from amphisim.validation.benchmarks import _digest
from amphisim.validation.cases import BENCHMARK_CASE
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import write
from amphisim.validation.performance_baseline import read_json


def _stats(rows):
    series = {
        "simulation_ns": [r["simulation_phase_ns"]["total"] for r in rows],
        "step_ns": [r["simulation_phase_ns"]["step"] for r in rows],
        "recording_ns": [r["simulation_phase_ns"]["record"] for r in rows],
        "wake_finalize_and_compress_ns": [r["job_phase_ns"]["wake_finish_and_compress"] for r in rows],
        "publication_ns": [r["job_phase_ns"]["publish_archive"] for r in rows],
        "wall_ns": [r["process_wall_ns"] for r in rows],
        "peak_rss_bytes": [r["peak_rss_bytes"] for r in rows],
        "temporary_allocated_bytes": [r["sampled_temporary_allocated_peak_bytes"] for r in rows],
        "temporary_logical_bytes": [r["sampled_temporary_logical_peak_bytes"] for r in rows],
        "output_bytes": [sum(r["output_bytes"].values()) for r in rows],
    }
    return {key: {"median": median(values), "min": min(values), "max": max(values)}
            for key, values in series.items()}


def summarize(protocol, rows):
    """Validate the trial sequence before evaluating independent performance targets."""
    baseline, candidate = protocol["commits"]
    repetitions = protocol["repetitions"]
    if repetitions < 5 or baseline == candidate:
        raise ValueError("formal comparison requires two distinct revisions and at least five rounds")
    order = (baseline, candidate)
    expected = [("warmup", commit) for commit in order]
    for round_number in range(1, repetitions + 1):
        expected.extend((round_number, commit) for commit in
                        (order if round_number % 2 else reversed(order)))
    primary = [row for row in rows if row["case"] == BENCHMARK_CASE and not row["profile"]]
    dense = [row for row in rows if row["case"] == "spectrum_coupled_exit" and not row["profile"]]
    if ([(row["round"], row["commit"]) for row in primary] != expected or
            [(row["round"], row["commit"]) for row in dense] != [("dense", commit) for commit in order]):
        raise ValueError("missing trial or invalid warm-up, alternation, or dense sequence")
    if (any(not row["verified"] or row["return_code"] or row["sampled_peak_process_threads"] != 1
            for row in primary + dense) or
            len({row["path"] for row in primary + dense}) != len(primary + dense)):
        raise ValueError("comparison requires verified single-thread runs in distinct directories")

    formal = {commit: _stats([row for row in primary
                              if row["commit"] == commit and row["round"] != "warmup"]) for commit in order}
    ratios = {metric: stat["median"] / formal[baseline][metric]["median"]
              for metric, stat in formal[candidate].items()}
    thresholds = {"simulation_ns": .75, "peak_rss_bytes": .60}
    return {
        "freeze_sha256": protocol["freeze_sha256"],
        "baseline": baseline,
        "candidate": candidate,
        "formal_rounds": repetitions,
        "formal": formal,
        "candidate_over_baseline": ratios,
        "simulation_ranges_separated": (
            formal[candidate]["simulation_ns"]["max"] < formal[baseline]["simulation_ns"]["min"]
        ),
        "targets": {metric: {"limit": limit, "passed": ratios[metric] <= limit}
                    for metric, limit in thresholds.items()},
        "dense_single_run": {row["commit"]: _stats([row]) for row in dense},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    protocol = read_json(directory / "protocol.json")
    rows = read_json(directory / "measurements.json")
    result = summarize(protocol, rows)
    profiles = [row for row in rows if row["profile"]]
    if (len(profiles) != 1 or rows[-1] != profiles[0] or not profiles[0]["verified"] or
            profiles[0]["case"] != BENCHMARK_CASE or profiles[0]["commit"] != result["candidate"]):
        raise ValueError("missing verified post-benchmark profile")
    freeze_path = Path(protocol["freeze_path"])
    if _digest(freeze_path) != result["freeze_sha256"]:
        raise ValueError("freeze changed since measurement")
    freeze = read_json(freeze_path)
    verify_inputs(Path(freeze["input_root"]), freeze["input_sha256"])
    for case in (BENCHMARK_CASE, "spectrum_coupled_exit"):
        spec = freeze["cases"][case]
        verify_inputs(Path(spec["archive"]), spec["archive_files"])
    write(directory / "summary.json", result)


if __name__ == "__main__":
    main()
