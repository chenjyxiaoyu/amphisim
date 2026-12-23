"""Verify and freeze the original 1 ms spectrum exit archive for T01."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from amphisim.results.reader import read_history


MODEL_DIGEST = "a5f8852302bd0125a45faade4c8a41248aa9b75a45378414c0c39fd208c283af"
SCENARIO = "spectrum_coupled_exit"
TABLE = Path("configs/calibrations/static_reference_v1.json")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_identity(config):
    if (config["scenario_id"] != SCENARIO
            or config["resolved_config"]["model_digest"] != MODEL_DIGEST):
        raise ValueError("new baseline required: scenario/model identity differs")


def check_load(history, table, rotor_ids, channel, name, unit, index, corrections):
    rpm = history["rpm"]
    air, water = (np.interp(rpm, table["rpm_grid"], table[f"{name}_{medium}_{unit}"])
                  for medium in ("air", "water"))
    mixed = history["weight_used"][..., index] * (water - air)
    expected = air + mixed
    for field in corrections:
        expected += history[field]
    actual = history[channel]
    mismatch = np.argwhere(~np.isclose(expected, actual, atol=1e-12, rtol=1e-12))
    if mismatch.size:
        step, rotor = mismatch[0]
        raise ValueError(
            f"{channel} mismatch at sample {step}, t={history['t'][step]:g} s, "
            f"{rotor_ids[rotor]}: expected {expected[step, rotor]!r}, "
            f"archived {actual[step, rotor]!r} {unit}"
        )
    return {"max_abs_error": float(np.max(np.abs(expected - actual))),
            "unit": unit, "samples_checked": actual.size, "corrections": list(corrections)}


def freeze(root, archive):
    config = json.loads((archive / "config.json").read_text())
    verify_identity(config)
    resolved = config["resolved_config"]
    runtime = config["runtime"]
    if config["status"] != "complete" or (archive / ".incomplete").exists():
        raise ValueError("expected a complete original run")
    history = read_history(archive / "history.npz", config)
    steps = np.arange(10001)
    time = steps * .001
    np.testing.assert_allclose(history["t"], time, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(history["control_updated"], np.ones(steps.size, dtype=bool))
    np.testing.assert_array_equal(history["wake_frame_step"], steps)
    # Check frame adoption without loading the large spatial fields.
    with np.load(archive / "wake_grid.npz", allow_pickle=False) as wake:
        np.testing.assert_array_equal(wake["sample_frame"], steps)
        np.testing.assert_allclose(wake["time_s"], time, rtol=0, atol=1e-12)
    for field, value in {"dt_s": .001, "control_period_s": .001, "wake_period_s": .001,
                         "intervals": 10000, "duration_s": 10., "first_sample_step": 0}.items():
        if runtime[field] != value:
            raise ValueError(f"runtime {field} differs from expected {value}")
    if (resolved["wake_clock"]["period_s"], resolved["control_clock"]["period_s"]) != (.001, .001):
        raise ValueError("resolved clocks disagree with the actual trace")
    table_path = root / TABLE
    if sha256(table_path) != resolved["static_table"]["sha256"]:
        raise ValueError("static table digest differs")
    table = json.loads(table_path.read_text())
    rpm = history["rpm"]
    rotor_ids = config["rotor_ids"]
    if len(rotor_ids) != 4 or rotor_ids != resolved["rotor_ids"]:
        raise ValueError("rotor order differs")
    if (history["rpm_clipped"].any() or np.any(rpm < table["rpm_grid"][0])
            or np.any(rpm > table["rpm_grid"][-1])):
        raise ValueError("archived shaft speed outside reference coverage")

    def git(*args):
        return subprocess.check_output(("git", "-C", str(root), *args), text=True).strip()

    paths = {"simulation.json", TABLE.as_posix()}
    paths.update(source.split(" (")[0] for source in resolved["sources"].values()
                 if source.startswith("configs/"))
    paths.update(f"configs/calibrations/{resolved[key]['id']}.json"
                 for key in ("exit_curve_source", "near_water_source"))
    return {
        "schema_version": 1, "scenario": SCENARIO, "archive": str(archive),
        "audit_commit": git("rev-parse", "HEAD"), "audit_worktree": git("status", "--short"),
        "archive_sha256": {path.name: sha256(path) for path in sorted(archive.iterdir()) if path.is_file()},
        "current_input_sha256": {path: sha256(root / path) for path in sorted(paths)},
        "resolved_config": resolved, "rotor_ids": rotor_ids, "wave_components": config["wave_components"],
        "runtime": runtime, "samples": steps.size,
        "top_level_wake_period_s": config["effective_models"]["wake_period_s"],
        "clock_basis": "runtime, resolved clocks, native control flags, wake frame indices and frame times",
        "load_checks": {
            "T": check_load(history, table, rotor_ids, "T", "thrust", "N", 0, ("near_thrust_N",)),
            "Q": check_load(history, table, rotor_ids, "Q", "torque", "Nm", 1,
                            ("near_torque_Nm", "blade_film_torque_Nm")),
        },
        "simulation_command": "python -B -m amphisim.six_dof",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    report = freeze(Path.cwd(), options.archive)
    report["audit_command"] = ["python", "-B", "-m", "amphisim.validation.contact_baseline",
                               str(options.archive), str(options.output)]
    with options.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write("\n")


if __name__ == "__main__":
    main()
