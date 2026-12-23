"""Freeze the optimization inputs and audit the nominal spectrum archive."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.reader import open_archive
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.validation.benchmarks import _digest, _freeze_inputs, _run_case, _write

SPECTRUM = "spectrum_coupled_exit"


def differences(expected, actual, prefix=""):
    """Report missing or changed required fields, tolerating extra metadata."""
    changes = {}
    for key, value in expected.items():
        name = prefix + key
        other = actual.get(key)
        if isinstance(value, dict) and isinstance(other, dict):
            changes.update(differences(value, other, name + "."))
        elif key not in actual or value != other:
            changes[name] = {"expected": value, "actual": other}
    return changes


def provenance(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--short", "-uall"),
            "diff": git("diff", "--stat", "HEAD"),
            "source_sha256": {str(p.relative_to(root)): _digest(p)
                              for p in sorted((root / "amphisim").rglob("*.py"))},
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "blas": np.show_config(mode="dicts"),
            "threads": {k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}}


def audit(inputs, historical, digests):
    model = prepare(ScenarioResolver(inputs).resolve(SPECTRUM, {}, {
        "recording": {"level": "full", "plots": False}}), inputs)
    manifest = model.manifest()
    expected = json_ready({
        "scenario_id": SPECTRUM, "status": "complete", "recording_level": "full",
        "runtime": {"dt_s": .001, "duration_s": 10., "control_period_s": .001,
                    "wake_period_s": .001, "intervals": 10000, "first_sample_step": 0},
        "resolved_config": {key: manifest[key] for key in (
            "model_digest", "controller", "static_table", "propulsion_sides")},
        "wave_components": model.wet_step.water.spectrum_snapshot(),
        "inputs": digests, "samples": 10001, "control_ticks": 10001, "wake_frames": 10001})
    path = historical / SPECTRUM / "archive"
    try:
        actual = json.loads((path / "config.json").read_text())
        archive = open_archive(path)
        manifest_path = historical / "manifest.json"
        if not manifest_path.exists():
            manifest_path = historical / "identity.json"
        frozen = json.loads(manifest_path.read_text())
        actual.update(inputs=frozen.get("input_sha256", frozen.get("inputs")),
                      samples=len(archive.history["t"]),
                      control_ticks=int(archive.history["control_updated"].sum()),
                      wake_frames=len(archive.wake["time_s"]) if archive.wake else 0)
        changes = differences(expected, actual)
        for name, clock in (("physical", archive.history["t"]),
                            ("control", archive.history["t"][archive.history["control_updated"]]),
                            ("wake", () if archive.wake is None else archive.wake["time_s"])):
            if not np.array_equal(clock, np.arange(10001)*.001):
                changes[name + "_clock"] = "expected 10001 samples spaced 1 ms from t=0"
        for key, digest in digests.items():
            path = historical / "inputs" / key
            if not path.is_file() or _digest(path) != digest:
                changes["inputs." + key] = "missing or different historical input"
    except (OSError, KeyError, ValueError) as error:
        changes = {"archive": str(error)}
    return {"archive": str(path.resolve()), "required": expected, "differences": changes,
            "eligible": not changes}


def freeze(root, historical, output):
    output.mkdir(parents=True)
    inputs = output / "inputs"
    digests = _freeze_inputs(root, inputs)
    if len(digests) != 29:
        raise ValueError("expected 29 frozen inputs")
    _write(output / "identity.json", {**provenance(root), "inputs": digests,
                                     "convergence_control_period_s": .002})
    audit_result = audit(inputs, historical, digests)
    _write(output / "audit.json", audit_result)
    index = {}
    cases = ["hover", "still_exit"]
    if not audit_result["eligible"]:
        cases.append(SPECTRUM)
    for case in cases:
        directory = output / case
        directory.mkdir()
        report = _run_case(case, inputs, directory)
        old = historical / case / "case.json"
        reference = json.loads(old.read_text()) if old.exists() else {}
        observed = {key: report.get(key) for key in ("trim", "checks", "rotors")}
        changes = differences(json_ready(observed), reference)
        index[case] = {"status": report["status"], "passed": report["passed"],
                       "differences": changes, "report": f"{case}/case.json",
                       "parameters": f"{case}/archive/config.json"}
        print(case, report["status"], report["passed"], list(changes)[:5], flush=True)
        _write(directory / "comparison.json", index[case])
    _write(output / "index.json", index)
    return all(item["passed"] for item in index.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical", type=Path, default=Path("runs/standard-49-baseline"))
    args = parser.parse_args()
    raise SystemExit(int(not freeze(Path(__file__).resolve().parents[2], args.historical, args.output)))
