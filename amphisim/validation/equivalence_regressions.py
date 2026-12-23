"""Check frozen whole-archive regressions and the main workload interval ledger."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from amphisim.configuration.resolve import ScenarioResolver
from amphisim.propeller.static_map import blended_inverse
from amphisim.results.domains import static_contribution_domains
from amphisim.results.reader import open_archive
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.validation.benchmarks import _digest, _run_case
from amphisim.validation.cases import BENCHMARK_CASE
from amphisim.validation.drive_energy import audit_energy
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import write
from amphisim.validation.performance_baseline import PROJECT, archived_model, read_json
from amphisim.validation.performance_candidates import _snapshot
from amphisim.validation.speedup import members, verify


REGRESSIONS = ("still_exit", "travel_exit", "dynamic_wake_exit", "sectional_exit")


def run(freeze_path, performance, output):
    """Compare newly executed cases with immutable references after formal timing."""
    freeze_path, performance, output = (Path(path).resolve() for path in (freeze_path, performance, output))
    freeze_digest = _digest(freeze_path)
    summary = read_json(performance / "summary.json")
    if freeze_digest != summary["freeze_sha256"]:
        raise ValueError("regression and performance runs require the same freeze")
    with TemporaryDirectory(prefix="amphisim-regression-source-") as directory:
        snapshot = Path(directory) / "candidate"
        _snapshot(summary["candidate"], snapshot)
        source = {str(path.relative_to(snapshot)): _digest(path)
                  for path in (snapshot / "amphisim").rglob("*.py")}
    verify_inputs(PROJECT, source)
    freeze = read_json(freeze_path)
    inputs = Path(freeze["input_root"])
    verify_inputs(inputs, freeze["input_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", {"candidate": summary["candidate"], "freeze_sha256": freeze_digest})
    records = []
    for case in REGRESSIONS:
        spec = freeze["cases"][case]
        base = Path(spec["archive"])
        verify_inputs(base, spec["archive_files"])
        target = output / case
        target.mkdir()
        result = _run_case(case, inputs, target)
        archive = target / "archive"
        config = read_json(archive / "config.json")
        if (not result["passed"] or config["status"] != "complete" or
                archived_model(config) != spec["model"] or
                _digest(archive / "initial_checkpoint.json") != spec["archive_files"]["initial_checkpoint.json"]):
            raise ValueError(f"{case}: task, model, or checkpoint drift")
        verify(base, archive, target)
        records.append({"case": case, "archive": str(archive),
                        "model_digest": spec["model"]["model_digest"],
                        "history_members": len(spec["channels"]),
                        "wake_members": len(spec["wake_channels"] or []), "exact": True})
        write(output / "regressions.json", records)

    spec = freeze["cases"][BENCHMARK_CASE]
    row = next(row for row in read_json(performance / "measurements.json")
               if row["round"] == 1 and row["commit"] == summary["candidate"] and row["case"] == BENCHMARK_CASE)
    candidate = performance / row["path"] / "archive"
    reference = Path(spec["archive"])
    verify_inputs(reference, spec["archive_files"])
    verify(reference, candidate, output)
    config = ScenarioResolver(inputs).resolve(spec["scenario"], overrides=spec["overrides"])
    model = prepare(config, inputs)
    if json_ready(model.manifest()) != spec["model"]:
        raise ValueError("energy audit assembled a different model")
    rpm = np.array([2550., 5550., 9050., 12050.])
    air = model.propeller_map.lookup(rpm, "air")
    water = model.propeller_map.lookup(rpm, "water")
    weights = np.array([[0., 0.], [.25, .75], [.75, .25], [1., 1.]])
    thrust = air.T_N + weights[:, 0] * (water.T_N - air.T_N)
    torque = air.Q_Nm + weights[:, 1] * (water.Q_Nm - air.Q_Nm)
    inverse_rpm, inverse_torque = blended_inverse(model.controller_map.table, thrust, weights)
    np.testing.assert_allclose(inverse_rpm, rpm, atol=1e-9, rtol=0)
    np.testing.assert_allclose(inverse_torque, torque, atol=1e-12, rtol=0)
    archive = open_archive(candidate)
    history = archive.history
    pure = [model.propeller_map.lookup(history["rpm"], medium) for medium in ("air", "water")]
    loads = np.stack([np.stack((load.T_N, load.Q_Nm), axis=-1) for load in pure], axis=-2)
    domains = static_contribution_domains(
        history["t"], model.geometry.rotor_ids, history["rpm"], loads, history["weight_used"],
        model.propeller_map.table.rpm_grid[[0, -1]],
    )
    write(output / "lookup-and-domains.json", json_ready({
        "table_sha256": model.propeller_map.source_sha256,
        "interpolation": model.propeller_map.table.interpolation,
        "rpm": rpm, "weights_T_Q": weights, "thrust_N": thrust, "torque_Nm": torque,
        "inverse_rpm": inverse_rpm, "inverse_torque_Nm": inverse_torque,
        "domains": archive.assessment["domains"],
        "calculated_grid_contributions": {
            channel: {key: value for key, value in report.items() if key in ("requests", "effective")}
            for channel, report in domains.items()
        },
    }))
    audit = audit_energy(archive.history, model.powertrain)
    ledger = {name: audit[name] for name in ("status", "intervals", "channels", "missing") if name in audit}
    if audit["status"] != "unknown":
        ledger["interval_totals"] = {
            name: np.sum(values, axis=0)
            for name, values in audit.items() if name.endswith("_J") or name == "unresolved_film_momentum"
        }
    write(output / "energy.json", json_ready(ledger))
    if audit["status"] != "passed":
        raise ValueError("candidate failed the independent interval energy audit")
    historical_root = inputs.parent
    historical_rows = {}
    for case in (BENCHMARK_CASE, "spectrum_coupled_exit"):
        old = historical_root / case / "archive"
        current = Path(freeze["cases"][case]["archive"])
        old_assessment = read_json(old / "assessment.json")
        current_assessment = read_json(current / "assessment.json")
        differences = {}
        for filename in ("history.npz", "wake_grid.npz"):
            before, after = members(old / filename), members(current / filename)
            differences[filename] = {
                "added": sorted(after.keys() - before.keys()),
                "removed": sorted(before.keys() - after.keys()),
                "changed_common": sorted(name for name in before.keys() & after.keys()
                                         if before[name] != after[name]),
            }
        historical_rows[case] = {
            "historical_archive": str(old),
            "freeze_archive": str(current),
            "members": differences,
            "assessment_keys_changed": sorted(
                key for key in old_assessment.keys() | current_assessment.keys()
                if old_assessment.get(key) != current_assessment.get(key)
            ),
            "performance": read_json(historical_root / case / "case.json"),
        }
    write(output / "historical_task49.json", historical_rows)
    verify_inputs(inputs, freeze["input_sha256"])
    verify_inputs(PROJECT, source)
    if _digest(freeze_path) != freeze_digest:
        raise ValueError("freeze changed during regression")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("freeze", "performance", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    run(args.freeze, args.performance, args.output)
