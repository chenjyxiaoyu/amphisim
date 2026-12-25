"""C06 historical regression and matched restricted-controller trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.crossing import detect_crossings
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare, prepare_replay_plant
from amphisim.simulation.initialize import freeze_plant_start
from amphisim.simulation.checkpoint import checkpoint_snapshot
from amphisim.simulation.run import simulate
from amphisim.validation.contact_control import integrate
from amphisim.validation.control_baseline import digest

SCENARIOS = ("still_entry", "still_exit", "attitude_priority_inclined_exit", "spectrum_coupled_exit")
CONTACTS = ("hub_curve", "disk_shallow")
ALGORITHMS = ("pid", "load_aware")


def research_patch(scenario, contact, algorithm, level="summary"):
    return {
        "control_protocol": "research_v1", "control_mode": algorithm, "contact_model": contact,
        "limited_sensor": {"period_s": .001, "delay_s": 0., "max_age_s": .008,
                           "bias": 0., "noise_std": 0., "seed": 17},
        "timing": {"dt_s": .001, "control_period_s": .001},
        "recording": {"level": level, "plots": False},
        **({"wave_seed": 17} if scenario == SCENARIOS[-1] else {}),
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
                raise ValueError(f"{scenario}: changed history availability or shape for {name}")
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
    old_mission = old["acceptance"]["passed"]
    new_mission = result.report.acceptance["passed"]
    return {"matched": first is None and old["status"] == result.status and old_mission == new_mission,
            "first_difference": first, "historical_mission": old_mission, "fields": fields}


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
                rows.append({"crossing": asdict(event), "window_s": [lower, upper], "channels": channels})
            by_rotor[rotor_id] = {
                "status": "crossed" if crossings else "no_crossing",
                "events": rows,
                "union_impulse": {name: integrate(t, history[name][:, rotor], windows) for name in ("T", "Q")}
                if windows else None,
            }
        output[surface] = by_rotor
    return output


def _run(job, plant_start=None, prepared=None):
    root, reference, output, kind, scenario, contact, algorithm = job
    patch = {} if kind == "historical" else research_patch(scenario, contact, algorithm)
    name = scenario if kind == "historical" else f"{scenario}-{contact}-{algorithm}"
    started = perf_counter()
    model = prepared or prepare(ScenarioResolver(root).resolve(scenario, overrides=patch), root)
    result = simulate(model, plant_start=plant_start)
    elapsed = perf_counter() - started
    history = result.history.arrays
    assessment = result.report.acceptance
    report = {"id": name, "scenario": scenario, "contact": contact, "algorithm": algorithm,
              "status": result.status, "samples": len(history["t"]), "failure": result.report.failure,
              "mission": assessment["passed"], "assessment": assessment,
              "performance": {"wall_s": elapsed, "peak_rss_bytes": result.report.peak_rss_bytes,
                              "phase_ns": dict(result.report.phase_ns)}}
    if kind == "historical":
        report["regression"] = _regression(reference, scenario, result)
    else:
        manifest = result.manifest
        snapshot = checkpoint_snapshot(result.initial_checkpoint)
        report["pairing"] = {
            "physical_identity": model.physical_digest, "physical_initial": snapshot["physical"],
            "nominal": model.control.nominal.sha256, "clock": asdict(model.clock),
            "sensor": manifest["observations"]["sensor_timing"], "rotors": list(model.geometry.rotor_ids),
            "channels": manifest["control_identity"]["observation_channels"],
            "trim": asdict(plant_start.trim) if plant_start is not None else None,
            "reference": manifest["scenario"]["reference"], "wave": manifest.get("background_wave"),
        }
        report["identity"] = manifest["control_identity"]
        report["overrides"] = patch
        report["recording_level"] = "summary"
        report["crossings"] = _loads(history, model.geometry.rotor_ids)
        dt = np.diff(history["t"])
        tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * np.sum(history["quaternion_wxyz"][:, 1:3] ** 2, axis=1), -1, 1)))
        z = history["position_world_m"][:, 2]
        report["diagnostics"] = {
            "height_drawdown_m": np.max(np.maximum.accumulate(z) - z), "peak_tilt_deg": np.max(tilt),
            "recovery_s": float(dt @ history["recovering"][:-1]) if "recovering" in history else None,
            "current_limit_s_by_rotor": dt @ history["current_limited"][:-1],
            "allocated_thrust_gap_peak_N": np.max(np.abs(
                history["requested_wrench"][history["control_updated"], 0] -
                history["allocated_wrench"][history["control_updated"], 0]
            ), initial=0.) if algorithm == "load_aware" and "allocated_wrench" in history else None,
            "allocation_limited_s_by_rotor": dt @ history["command_limited"][:-1]
            if algorithm == "load_aware" and "command_limited" in history else None,
        }
    _dump(output / f"{kind}-{name}.json", report)
    print(kind, name, result.status, report["mission"], f"{elapsed:.2f}s", flush=True)
    return report


def _run_pair(job):
    root, reference, output, scenario, contact = job
    resolver = ScenarioResolver(root)
    models = [prepare(resolver.resolve(scenario, overrides=research_patch(scenario, contact, algorithm)), root)
              for algorithm in ALGORITHMS]
    start = freeze_plant_start(prepare_replay_plant(models[0]))
    return [_run((root, reference, output, "research", scenario, contact, algorithm), start, model)
            for algorithm, model in zip(ALGORITHMS, models, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--historical-evidence", type=Path, help="Reuse existing C01 regression reports")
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
    output.mkdir(parents=True, exist_ok=False)
    historical_jobs = [(root, reference, output, "historical", scenario, None, None) for scenario in historical]
    research_jobs = [(root, reference, output, *factors) for factors in product(SCENARIOS, CONTACTS)]
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        if args.historical_evidence is None:
            historical_rows = list(pool.map(_run, historical_jobs))
        else:
            historical_rows = [
                json.loads((args.historical_evidence / f"historical-{scenario}.json").read_text())
                for scenario in historical
            ]
        research_rows = [row for pair in pool.map(_run_pair, research_jobs) for row in pair]
    pairs = []
    for first, second in zip(research_rows[::2], research_rows[1::2], strict=True):
        differences = [key for key in first["pairing"]
                       if json_ready(first["pairing"][key]) != json_ready(second["pairing"][key])]
        pairs.append({"scenario": first["scenario"], "contact": first["contact"],
                      "runs": [first["id"], second["id"]], "comparable": not differences,
                      "identity_mismatches": differences})
    _dump(output / "comparison.json", {"historical": historical_rows, "research": research_rows, "pairs": pairs})


if __name__ == "__main__":
    main()
