"""C06 historical regression and matched restricted-controller trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.crossing import detect_crossings
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare, prepare_replay_plant, runtime_source_digest
from amphisim.simulation.initialize import freeze_plant_start
from amphisim.simulation.checkpoint import checkpoint_snapshot
from amphisim.simulation.run import simulate
from amphisim.validation.contact_control import integrate
from amphisim.validation.control_baseline import digest

WAVE = "spectrum_coupled_exit"
SCENARIOS = ("still_entry", "still_exit", "attitude_priority_inclined_exit", WAVE)
CONTACTS = ("hub_curve", "disk_shallow")
ALGORITHMS = ("pid", "load_aware")


def research_patch(scenario, contact, algorithm, level="summary"):
    return {
        "control_protocol": "research_v1", "control_mode": algorithm, "contact_model": contact,
        "limited_sensor": {"period_s": .001, "delay_s": 0., "max_age_s": .008,
                           "bias": 0., "noise_std": 0., "seed": 17},
        "timing": {"dt_s": .001, "control_period_s": .001},
        "recording": {"level": level, "plots": False},
        **({"wave_seed": 17} if scenario == WAVE else {}),
    }


def _dump(path, value):
    path.write_text(json.dumps(json_ready(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def _regression(reference, scenario, result):
    directory = reference / scenario
    old = json.loads((directory / "trial.json").read_text())
    current = result.history.arrays
    first = None
    with np.load(directory / "history.npz", allow_pickle=False) as original:
        for name in original.files:
            if name not in current or original[name].shape != current[name].shape:
                return {"matched": False, "reason": f"history field unavailable or reshaped: {name}"}
            before, after = original[name], current[name]
            if name == "quaternion_wxyz":
                after = np.where(np.sum(before * after, axis=1, keepdims=True) < 0., -after, after)
            equal = (before == after if before.dtype.kind in "biu" else
                     np.isclose(before, after, rtol=1e-12, atol=1e-12))
            bad = np.argwhere(~equal)
            if len(bad):
                location = tuple(bad[0])
                if first is None or location[0] < first["step"]:
                    first = {"field": name, "step": int(location[0]), "time_s": current["t"][location[0]],
                             "component": location[1:], "expected": before[location], "actual": after[location]}
        fields = len(original.files)
    prior, current_report = old["acceptance"], result.report.acceptance
    old_mission = prior["passed"]
    new_mission = current_report["passed"]
    events_equal = prior["crossings"] == current_report["crossings"]
    common_checks = prior["checks"].keys() & current_report["checks"].keys()
    changed_checks = sorted(key for key in common_checks if prior["checks"][key] != current_report["checks"][key])
    return {"matched": first is None and events_equal and not changed_checks and
            old["status"] == result.status and old_mission == new_mission,
            "first_difference": first, "historical_mission": old_mission, "fields": fields,
            "events_equal": events_equal, "changed_checks": changed_checks,
            "added_checks": sorted(current_report["checks"].keys() - prior["checks"].keys()),
            "retired_checks": sorted(prior["checks"].keys() - current_report["checks"].keys())}


def _loads(history, rotor_ids):
    t = history["t"]
    output = {}
    for surface in ("background", "local"):
        events = detect_crossings(t, history[f"height_{surface}_m"], rotor_ids)
        by_rotor = {}
        for rotor, rotor_id in enumerate(rotor_ids):
            crossings = [event for event in events if event.rotor_id == rotor_id]
            windows = []
            for event in crossings:
                instant = event.time_s
                lower, upper = max(t[0], instant - .1), min(t[-1], instant + .1)
                windows.append((lower, upper))
            rows = []
            for event, (lower, upper) in zip(crossings, windows, strict=True):
                indices = np.flatnonzero((t >= lower) & (t <= upper))
                if not indices.size:
                    continue
                channels = {}
                for name in ("rpm", "T", "Q"):
                    values = history[name][:, rotor]
                    peak = indices[np.argmax(np.abs(values[indices]))]
                    channels[name] = {"peak": values[peak], "peak_time_s": t[peak],
                                      "before": np.interp(lower, t, values), "after": np.interp(upper, t, values)}
                    if name != "rpm":
                        channels[name]["impulse"] = integrate(t, values, [(lower, upper)])
                for name in ("rpm", "T", "Q"):
                    values = history[name][:, rotor]
                    for side, left, right in (("pre_100ms", lower, event.time_s),
                                               ("post_100ms", event.time_s, upper)):
                        points = np.r_[left, t[(t > left) & (t < right)], right]
                        samples = np.interp(points, t, values)
                        peak = int(np.argmax(np.abs(samples)))
                        segment = {"duration_s": right - left, "peak": samples[peak], "peak_time_s": points[peak],
                                   "start": samples[0], "end": samples[-1]}
                        if name != "rpm":
                            segment["impulse"] = integrate(t, values, [(left, right)])
                        channels[name][side] = segment
                rows.append({"crossing": asdict(event), "window_s": [lower, upper],
                             "coverage": "full" if lower <= event.time_s - .1 and upper >= event.time_s + .1 else "truncated",
                             "channels": channels})
            by_rotor[rotor_id] = {
                "status": "crossed" if crossings else "no_crossing",
                "events": rows,
                "union_impulse": {name: integrate(t, history[name][:, rotor], windows) for name in ("T", "Q")}
                if windows else None,
            }
        output[surface] = by_rotor
    return output


def _run_case(job, plant_start=None, prepared=None):
    root, reference, output, kind, scenario, contact, algorithm = job
    patch = {} if kind == "historical" else research_patch(scenario, contact, algorithm)
    name = scenario if kind == "historical" else f"{scenario}-{contact}-{algorithm}"
    started = perf_counter()
    model = prepared or prepare(ScenarioResolver(root).resolve(scenario, overrides=patch), root)
    result = simulate(model, plant_start=plant_start)
    elapsed = perf_counter() - started
    history = {} if result.history is None else result.history.arrays
    assessment = result.report.acceptance or {}
    report = {"id": name, "scenario": scenario, "contact": contact, "algorithm": algorithm,
              "status": result.status, "samples": len(history.get("t", ())), "failure": result.report.failure,
              "mission": assessment.get("passed"), "assessment": assessment,
              "execution_controller": result.manifest["execution_controller"],
              "performance": {"wall_s": elapsed, "peak_rss_bytes": result.report.peak_rss_bytes,
                              "phase_ns": dict(result.report.phase_ns)}}
    if kind == "historical":
        report["regression"] = (_regression(reference, scenario, result) if history else
                                {"matched": False, "reason": "no recorded history"})
    else:
        manifest = result.manifest
        snapshot = {} if result.initial_checkpoint is None else checkpoint_snapshot(result.initial_checkpoint)
        report["pairing"] = {
            "physical_identity": model.physical_digest, "physical_initial": snapshot.get("physical"),
            "nominal": model.control.nominal.sha256, "clock": asdict(model.clock),
            "sensor": manifest["observations"]["sensor_timing"], "rotors": list(model.geometry.rotor_ids),
            "channels": manifest["control_identity"]["observation_channels"],
            "trim": asdict(plant_start.trim) if plant_start is not None else None,
            "reference": manifest["scenario"]["reference"], "wave": manifest.get("background_wave"),
        }
        report["identity"] = manifest["control_identity"]
        report["overrides"] = patch
        report["recording_level"] = "summary"
        required = {"t", "T", "Q", "rpm", "height_local_m", "height_background_m",
                    "position_world_m", "quaternion_wxyz", "current_limited"}
        missing = sorted(required - history.keys())
        if missing or not len(history["t"]):
            report["diagnostic_status"] = "missing_or_empty"
            report["missing_fields"] = missing
            _dump(output / f"{kind}-{name}.json", report)
            return report
        report["diagnostic_status"] = "complete" if result.status == "complete" else "committed_prefix"
        report["crossings"] = _loads(history, model.geometry.rotor_ids)
        dt = np.diff(history["t"])
        tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * np.sum(history["quaternion_wxyz"][:, 1:3] ** 2, axis=1), -1, 1)))
        z = history["position_world_m"][:, 2]
        allocated = (history["control_updated"] & (history["allocation_stage"] >= 0)
                     if "allocation_stage" in history and "allocated_wrench" in history else None)
        report["diagnostics"] = {
            "height_drawdown_m": np.max(np.maximum.accumulate(z) - z), "peak_tilt_deg": np.max(tilt),
            "recovery_s": float(dt @ history["recovering"][:-1]) if "recovering" in history else None,
            "current_limit_s_by_rotor": dt @ history["current_limited"][:-1],
            "allocated_thrust_gap_peak_N": np.max(np.abs(
                history["requested_wrench"][allocated, 0] - history["allocated_wrench"][allocated, 0]
            )) if allocated is not None and np.any(allocated) else None,
            "allocation_limited_s_by_rotor": dt @ history["command_limited"][:-1]
            if algorithm == "load_aware" and "command_limited" in history else None,
        }
    _dump(output / f"{kind}-{name}.json", report)
    print(kind, name, result.status, report["mission"], f"{elapsed:.2f}s", flush=True)
    return report


def _failure_row(job, error):
    _, _, output, kind, scenario, contact, algorithm = job
    name = scenario if kind == "historical" else f"{scenario}-{contact}-{algorithm}"
    result = {"id": name, "scenario": scenario, "contact": contact, "algorithm": algorithm,
              "status": "error", "mission": None, "failure": f"{type(error).__name__}: {error}"}
    _dump(output / f"{kind}-{name}.json", result)
    return result


def _run(job, plant_start=None, prepared=None):
    try:
        return _run_case(job, plant_start, prepared)
    except (ValueError, KeyError, RuntimeError) as error:
        return _failure_row(job, error)


def _run_pair(job):
    root, reference, output, scenario, contact = job
    cases = [(root, reference, output, "research", scenario, contact, algorithm) for algorithm in ALGORITHMS]
    try:
        resolver = ScenarioResolver(root)
        models = [prepare(resolver.resolve(scenario, overrides=research_patch(scenario, contact, algorithm)), root)
                  for algorithm in ALGORITHMS]
        start = freeze_plant_start(prepare_replay_plant(models[0]))
    except (ValueError, KeyError, RuntimeError) as error:
        return [_failure_row(case, error) for case in cases]
    return [_run(case, start, model) for case, model in zip(cases, models, strict=True)]


def export_tables(output, historical, research):
    """Summarize the two distinct populations without suppressing failed trials."""
    common = ("id", "scenario", "status", "samples", "solver_healthy", "mission")
    for group, rows, fields in (
        ("historical", historical, (*common, "c01_matched", "historical_mission")),
        ("research", research, (*common, "contact", "algorithm", "outside_domains", "unknown_domains",
                                "local_crossings", "peak_tilt_deg", "control_compute_s")),
    ):
        with (output / f"{group}.csv").open("w", newline="", encoding="utf-8") as stream:
            table = csv.DictWriter(stream, fieldnames=fields)
            table.writeheader()
            for row in rows:
                assessment = row.get("assessment", {})
                values = {name: row.get(name) for name in common}
                values["solver_healthy"] = assessment.get("solver_healthy")
                if group == "historical":
                    regression = row.get("regression", {})
                    values.update(c01_matched=regression.get("matched"),
                                  historical_mission=regression.get("historical_mission"))
                else:
                    domains = {key: domain["all_rotors"] for key, domain in assessment.get("domains", {}).items()}
                    events = row.get("crossings", {}).get("local")
                    phases = row.get("performance", {}).get("phase_ns", {})
                    values.update(
                        contact=row["contact"], algorithm=row["algorithm"],
                        outside_domains=" | ".join(key for key, value in domains.items() if value.get("outside_s")),
                        unknown_domains=" | ".join(key for key, value in domains.items() if value["status"] == "unknown"),
                        local_crossings=None if events is None else sum(len(rotor["events"]) for rotor in events.values()),
                        peak_tilt_deg=row.get("diagnostics", {}).get("peak_tilt_deg"),
                        control_compute_s=phases["control_compute"] / 1e9 if "control_compute" in phases else None,
                    )
                table.writerow(values)


def _historical_supplements(root, reference, output, seal):
    rows = []
    for entry in seal["trials"]:
        if entry["mission"] is not False:
            continue
        name = entry["id"]
        directory = reference / name
        for field in ("trial.json", "history.npz"):
            if digest(directory / field) != entry["sha256"][field]:
                raise ValueError(f"historical fingerprint mismatch: {name}/{field}")
        metadata = json.loads((directory / "trial.json").read_text())
        model = prepare(ScenarioResolver(root).resolve(metadata["scenario"], overrides=metadata["overrides"]), root)
        run = simulate(model)
        rows.append({"id": name, "status": run.status, "mission": run.report.acceptance["passed"],
                     "first_failure": run.report.acceptance.get("first_failure"),
                     "regression": _regression(reference, name, run)})
    _dump(output / "historical-mission-failures.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--supplements-only", action="store_true")
    args = parser.parse_args()
    reference = args.baseline.resolve()
    seal = json.loads((reference / "baseline.json").read_text())
    root = args.root.resolve()
    historical = sorted(path.stem for path in (root / "configs/scenarios").glob("*.json"))
    for row in seal["trials"]:
        if row["id"] in historical:
            for name in ("trial.json", "history.npz"):
                if digest(reference / row["id"] / name) != row["sha256"][name]:
                    raise ValueError(f"historical fingerprint mismatch: {row['id']}/{name}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.supplements_only)
    if args.supplements_only:
        _historical_supplements(root, reference, output, seal)
        return
    historical_jobs = [(root, reference, output, "historical", scenario, None, None) for scenario in historical]
    research_jobs = [(root, reference, output, *factors) for factors in product(SCENARIOS, CONTACTS)]
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        historical_rows = list(pool.map(_run, historical_jobs))
        research_rows = [row for pair in pool.map(_run_pair, research_jobs) for row in pair]
    pairs = []
    for first, second in zip(research_rows[::2], research_rows[1::2], strict=True):
        a, b = first.get("pairing"), second.get("pairing")
        differences = (["missing_pairing"] if a is None or b is None else
                       [key for key in a if json_ready(a[key]) != json_ready(b[key])])
        pairs.append({"scenario": first["scenario"], "contact": first["contact"],
                      "runs": [first["id"], second["id"]], "comparable": not differences and a["physical_initial"] is not None,
                      "identity_mismatches": differences})
    _historical_supplements(root, reference, output, seal)
    export_tables(output, historical_rows, research_rows)
    _dump(output / "comparison.json", {"source_sha256": runtime_source_digest(), "historical": historical_rows, "research": research_rows, "pairs": pairs})


if __name__ == "__main__":
    main()
