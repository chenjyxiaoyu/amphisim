"""Refine screened model comparisons and pin the direct performance baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.reader import open_archive
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot, load_checkpoint, restore
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step
from amphisim.validation.benchmarks import _digest
from amphisim.validation.cases import BENCHMARK_CASE, CASE_OVERRIDES, STANDARD_CASES
from amphisim.validation.closed_pairs import resolution
from amphisim.validation.divergence import analyze as analyze_m2
from amphisim.validation.divergence import first_divergence, rotor_results
from amphisim.validation.model_uncertainty import WAVE, pair, prepare_trial, run_arm
from amphisim.validation.native import run as run_m2
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import write


def verify_initial(model, path, history):
    checkpoint = load_checkpoint(path)
    initial = restore(model, checkpoint)
    if initial.step != 0:
        raise ValueError("expected an initial checkpoint")
    initialized, _ = initialize(model)
    for field, value in (("position_world_m", initial.body.position_W),
                         ("quaternion_wxyz", initial.body.quaternion_wxyz),
                         ("rpm", initial.shaft_speed_radps * (60/(2*np.pi)))):
        np.testing.assert_allclose(value, history[field][0], rtol=0, atol=1e-10)
    snapshot = checkpoint_snapshot(checkpoint)
    _, restarted = step(model, initial, None, Workspace(), advance=True)
    _, independent = step(model, initialized, None, Workspace(), advance=True)
    for updated in (restarted, independent):
        if updated.step != 1:
            raise ValueError("initial step did not advance")
    np.testing.assert_array_equal(restarted.shaft_speed_radps, independent.shaft_speed_radps)
    np.testing.assert_array_equal(restarted.body.position_W, independent.body.position_W)
    if checkpoint_snapshot(checkpoint) != snapshot:
        raise ValueError("checkpoint state mutated during stepping")
    return {"step": initial.step, "resume_step": restarted.step, "independent_step_matches": True}


def inventory(historical, output, current=None):
    """Resolve the original model on the historical inputs and check archived payloads."""
    baseline = json.loads((historical / "manifest.json").read_text())
    inputs = historical / "inputs"
    verify_inputs(inputs, baseline["input_sha256"])
    if current is not None:
        verify_inputs(current / "inputs", baseline["input_sha256"])
    cases = {}
    for case in (*STANDARD_CASES, BENCHMARK_CASE):
        scenario, patch = CASE_OVERRIDES.get(case, (case, {}))
        patch = {**patch, "recording": {"level": "full", "plots": False}}
        cfg = ScenarioResolver(inputs).resolve(scenario, overrides=patch)
        model = prepare(cfg, inputs)
        resolved = model.manifest()
        path = historical / case / "archive"
        archive = open_archive(path)
        old = archive.config["resolved_config"]
        for key in ("scenario", "vehicle", "propulsion", "controller", "static_table", "observations",
                    "effective_models", "active_capabilities", "model_digest", "background_wave", "wake_clock"):
            if old.get(key) != resolved.get(key):
                raise ValueError(f"{case}: historical model drift in {key}")
        if len(archive.history["t"]) != model.clock.intervals+1 or archive.history["t"][-1] != model.clock.time_s(model.clock.intervals):
            raise ValueError(f"{case}: inconsistent historical terminal sample")
        checkpoint = path / "initial_checkpoint.json"
        verification = None if model.model_digest is None else verify_initial(model, checkpoint, archive.history)
        added_checks = []
        if current is not None:
            path = current / case / "archive"
            current_archive = open_archive(path)
            old_checks = archive.assessment["checks"]
            new_checks = current_archive.assessment["checks"]
            added_checks = sorted(new_checks.keys() - old_checks.keys())
            if any(new_checks.get(key) != value for key, value in old_checks.items()) or any(
                    not new_checks[key] for key in added_checks):
                raise ValueError(f"{case}: historical checks drift")
            for key in ("status", "passed", "crossings"):
                if archive.assessment.get(key) != current_archive.assessment.get(key):
                    raise ValueError(f"{case}: historical result drift in {key}")
            for key in ("t", "position_world_m", "quaternion_wxyz", "rpm", "T", "Q", "I"):
                np.testing.assert_allclose(archive.history[key], current_archive.history[key], rtol=0, atol=1e-12)
            archive = current_archive
            if model.model_digest is not None:
                verification = verify_initial(model, path / "initial_checkpoint.json", archive.history)
        cases[case] = dict(scenario=scenario, overrides=patch, model=resolved,
                           archive=str(path.resolve()),
                           archive_files={f.name: _digest(f) for f in sorted(path.iterdir()) if f.is_file()},
                           historical_passed=archive.assessment["passed"],
                           samples=len(archive.history["t"]), final_time_s=archive.history["t"][-1],
                           initial_checkpoint=verification, added_passing_checks=added_checks,
                           channels=archive.config["manifest"]["history"]["fields"],
                           wake_channels=None if archive.wake is None else sorted(archive.wake))
    package = Path(__file__).resolve().parents[1]
    manifest = dict(schema_version=1, selection="historical_reproducible",
                    reason="No replacement has established equivalent observations, domain support and convergence across the standard inventory",
                    input_root=str(inputs.resolve()), input_sha256=baseline["input_sha256"],
                    source_sha256={str(p.relative_to(package)): _digest(p) for p in sorted(package.rglob("*.py"))},
                    protocol="Both performance arms use the listed scenarios and overrides, no plant trial or model options. "
                             "Full archive without plots; compare recorded values and diagnostics before timing.",
                    cases=cases)
    write(output / "freeze.json", manifest)
    return manifest


def rank_effects(coarse_base, coarse_trial, fine_base, fine_trial):
    inputs = (coarse_base, coarse_trial, fine_base, fine_trial)
    comparable = all(pair(base, trial)["valid"] for base, trial in (
        (coarse_base, coarse_trial), (fine_base, fine_trial)))
    metrics = set().union(*(row.get("metrics", {}) for row in inputs))
    result = {}
    for key in sorted(metrics):
        item = resolution(*(row.get("metrics", {}).get(key) for row in inputs))
        rotor, _, field = key.partition(".")
        surface = field.split(".")[0]
        if item["rank"] == "unresolved" and "reason" not in item:
            item["reason"] = "effect changes sign, equals zero or does not exceed within-arm refinement"
        if not comparable:
            item.update(rank="unresolved", reason="incomplete or mismatched pair")
        elif field.endswith(("event_impulse", "rewets", "final_exit_s", "final_exit")):
            if surface not in ("background", "local"):
                surface = "local"
            signatures = [{(event["direction"], event["occurrence"]) for event in
                          row.get("sampling", {}).get(surface, {}).get(mode, []) if event["rotor_id"] == rotor}
                          for row in inputs for mode in ("native", "even", "odd")]
            grazing = [any(event["rotor"] == rotor and event["surface"] == surface
                           for event in row.get("native", {}).get("near_tangencies", ())) for row in inputs]
            if any(signature != signatures[0] for signature in signatures) or any(grazing):
                item.update(rank="unresolved", reason="critical or unmatched events")
        if field.endswith(("event_impulse", "_common")):
            for row in inputs:
                if any((rule["rotors"].get(rotor, {}).get("outside_load_fraction", {}).get(channel) or 0) > .5
                       for name, rule in row.get("domains", {}).items() if name in ("entry_depth", "exit_fr", "near_water")
                       for channel in ("T", "Q")):
                    item.update(rank="unresolved", reason="domain evidence limited: majority load outside an active fit")
                    break
            item["evidence_scope"] = "simulation only; measured domain unknown"
        result[key] = item
    return result


def native_comparison(coarse, fine, ids, root, refine_root):
    if not all(item["status"] == "complete" for item in (coarse,fine)):
        return {"status": "incomplete"}
    directory = refine_root / coarse["archive"]
    directory.mkdir(exist_ok=True)
    with np.load(root / coarse["archive"] / "native.npz", allow_pickle=False) as a, np.load(
            refine_root / fine["archive"] / "native.npz", allow_pickle=False) as b:
        histories = [dict(a), dict(b)]
        for h, row in zip(histories, (coarse, fine), strict=True):
            if "eta_detection_m" not in h and row["manifest"].get("model_version") == "still_water_v1":
                h["eta_detection_m"] = h["eta_background_m"]
        reports = [dict(metrics=row["native"], checks=row["checks"]) for row in (coarse, fine)]
        sampling = [{"surfaces": {name: {"events": modes} for name, modes in row["sampling"].items()}}
                    for row in (coarse, fine)]
        diagnostics = rotor_results(histories, reports, ids, sampling)
        first = first_divergence(histories, ids, directory)
    result = dict(rotors=diagnostics, first=first, peaks=[row["native"]["peaks"] for row in (coarse, fine)],
                  peak_times=[row["native"]["peak_times_s"] for row in (coarse, fine)],
                  domains=[row["domains"] for row in (coarse, fine)])
    write(directory / "events.json", result)
    return {"status": "complete", "file": f"{directory.name}/events.json"}


def refine(study, output, workers):
    plan = study / "design.json"
    registration = json.loads(plan.read_text())
    verify_inputs(study / "inputs", registration["inputs"])
    package = Path(__file__).resolve().parents[1]
    verify_inputs(package, {key: value for key, value in registration["source"].items()
                            if not key.startswith("validation/")})
    summary_path = study / "uncertainty.json"
    summary = json.loads(summary_path.read_text())
    coarse = {key: json.loads((study / path / "trial.json").read_text())
              for key, path in summary["trials"].items()}
    selected = {key for key in coarse if key.rsplit("/", 1)[1] in ("nominal", "historical", "basic")}
    for key, row in summary["pairs"].items():
        if any(row.get(k) for k in ("flip", "run_pass_flip", "stability_flip")) or not row["valid"]:
            selected.add(key)
    selected.update(key for key in coarse if key.startswith(WAVE+"/"))
    selected = sorted(selected)
    output.mkdir(parents=True, exist_ok=True)
    write(output / "refinement-plan.json", dict(study_sha256=_digest(summary_path), dt_s=[.001, .0005],
                control_s=.001, wake_s=.001, selected=selected, planned=len(selected),
                rule="nominal, original/freeze, basic, all changed or unpaired verdicts, and every screened wave arm"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for key in selected:
            signature = coarse[key]["signature"]
            scene, name = key.split("/")
            jobs[key] = pool.submit(run_arm, study / "inputs", output, scene, name+"-fine",
                                    signature["item"], .0005, signature["environment"], _digest(plan))
        fine = {key: job.result() for key, job in jobs.items()}
    results = {}
    for key in selected:
        scene, name = key.split("/")
        row = coarse[key]
        base = scene+"/nominal"
        if row["signature"]["environment"]:
            base = scene+"/"+row["signature"]["environment"].removeprefix("uncertainty_")+"-nominal"
        coarse_pair = pair(coarse[base], row)
        fine_pair = pair(fine[base], fine[key])
        flips = [item.get("flip") for item in (coarse_pair, fine_pair)]
        results[key] = dict(tracking_flips=flips, stable_tracking_flip=flips == [True, True], effects=rank_effects(coarse[base], row, fine[base], fine[key]),
                            coarse_status=row["status"], fine_status=fine[key]["status"],
                            pass_flags=[coarse[base]["passed"], row["passed"], fine[base]["passed"], fine[key]["passed"]])
        if scene != "hover" and "manifest" in row:
            ids = tuple(rotor["id"] for rotor in row["manifest"]["vehicle"]["rotors"])
            results[key]["native"] = native_comparison(row, fine[key], ids, study, output)
    checkpoints = {}
    for key in selected:
        scene, name = key.split("/")
        row = fine[key]
        if scene == "hover" or name not in ("nominal", "historical", "basic") or row["status"] != "complete":
            continue
        signature = row["signature"]
        model = prepare_trial(study / "inputs", scene, signature["item"], .0005, signature["environment"])
        state, _ = initialize(model)
        path = output / row["archive"] / "initial_checkpoint.json"
        write(path, checkpoint_snapshot(Checkpoint(model.model_digest, state)))
        with np.load(path.with_name("native.npz"), allow_pickle=False) as history:
            checkpoints[key] = verify_initial(model, path, history)
    write(output / "checkpoint-readback.json", checkpoints)
    write(output / "refinement.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--current-archives", type=Path)
    parser.add_argument("--m2-baseline", type=Path)
    parser.add_argument("--historical-m2", type=Path, default=Path("runs/validation-50"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.m2_baseline is not None:
        native_output = args.output / "m2-native"
        if not run_m2(args.m2_baseline.resolve(), native_output, args.historical_m2.resolve()):
            raise ValueError("incomplete native M2 capture")
        analyze_m2(native_output, args.output / "m2-analysis")
    if args.study is None:
        inventory(args.historical.resolve(), args.output.resolve(), args.current_archives)
    else:
        refine(args.study.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
