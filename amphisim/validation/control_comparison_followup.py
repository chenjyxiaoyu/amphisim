"""Select full replay evidence and independently refine flagged C06 trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.interactive import RunOptions
from amphisim.replay_inputs import verify
from amphisim.results.replay_inputs import read_json
from amphisim.simulation.build import prepare
from amphisim.simulation.job import execute
from amphisim.simulation.run import simulate
from amphisim.validation.control_comparison import _dump, _loads, research_patch
from amphisim.validation.contact_control import integrate


LEVELS = {"dt_half": (.0005, (4, 12)), "grid_192": (.001, (8, 24))}


def _full(root, output, parent):
    destination = output / parent["id"]
    patch = research_patch(parent["scenario"], parent["contact"], parent["algorithm"], "full")
    elapsed = perf_counter()
    code, outcome = execute(RunOptions(parent["scenario"], str(destination), patch),
                            resource_root=root, cancelled=lambda: False)
    elapsed = perf_counter() - elapsed
    meta = read_json(destination, "config.json")
    manifest = meta["manifest"]
    # Publication level changes the comprehensive digest. The plant, controller
    # version/settings, clock and first committed object must match separately.
    def control_identity(data):
        return {key: value for key, value in data.items() if key != "physical_and_control_sha256"}

    physical = read_json(destination, "initial_checkpoint.json")["physical"]
    pairing = parent["pairing"]
    matched = (
        control_identity(manifest["control_identity"]) == control_identity(parent["identity"])
        and manifest["physical_replay_sha256"] == pairing["physical_identity"]
        and physical == pairing["physical_initial"]
        and manifest["observations"]["sensor_timing"] == pairing["sensor"]
        and outcome["status"] == parent["status"] and outcome["passed"] == parent["mission"]
    )
    with np.load(destination / "history.npz", allow_pickle=False) as h:
        events = _loads(h, meta["rotor_ids"])
    matched &= events == parent["crossings"]
    return {
        "source_trial": parent["id"], "status": outcome["status"], "mission": outcome["passed"],
        "execution_code": code, "same_physical_and_control_inputs": matched,
        "control": verify(destination, "control"), "plant": verify(destination, "plant", resources=root),
        "wall_s": elapsed, "peak_rss_bytes": meta["runtime"]["peak_rss_bytes"],
        "storage": meta["replay_input"], "total_archive_bytes": sum(p.stat().st_size for p in destination.iterdir()),
    }


def _resolution_series(history, ids, native_events):
    t = history["t"]
    crossings = _loads(history, ids)
    windows = {}
    for surface, rotors in native_events.items():
        for rotor, rotor_id in enumerate(ids):
            for number, event in enumerate(rotors[rotor_id]["events"]):
                lower, upper = event["window_s"]
                inside = (t >= lower) & (t <= upper)
                windows[f"{surface}/{rotor_id}/{number}"] = {
                    name: {"peak": float(np.max(np.abs(history[name][inside, rotor]), initial=0.)),
                           "impulse": integrate(t, history[name][:, rotor], [(lower, upper)])["left"]}
                    for name in ("T", "Q")
                }
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * np.sum(history["quaternion_wxyz"][:, 1:3] ** 2, axis=1), -1, 1)))
    return {"crossings": crossings, "windows": windows, "final_position_m": history["position_world_m"][-1],
            "peak_tilt_deg": float(np.max(tilt))}


def _resolution_compare(native, refined):
    event_differences = []
    for surface, rotors in native["crossings"].items():
        for rotor, values in rotors.items():
            before = [item["crossing"] for item in values["events"]]
            after = [item["crossing"] for item in refined["crossings"][surface][rotor]["events"]]
            if [e["direction"] for e in before] != [e["direction"] for e in after]:
                event_differences.append({"surface": surface, "rotor": rotor, "reason": "event_sequence",
                                          "expected": before, "actual": after})
            else:
                for a, b in zip(before, after, strict=True):
                    shift = b["time_s"] - a["time_s"]
                    if abs(shift) > .002:
                        event_differences.append({"surface": surface, "rotor": rotor, "shift_s": shift,
                                                  "native_time_s": a["time_s"], "direction": a["direction"]})
    exceeded = []
    for window, baseline in native["windows"].items():
        for name, floor in (("T", 1e-4), ("Q", 1e-6)):
            for metric, relative in (("peak", .05), ("impulse", .02)):
                a, b = baseline[name][metric], refined["windows"][window][name][metric]
                threshold = max(abs(a) * relative, floor * (.2 if metric == "impulse" else 1.))
                if abs(a - b) > threshold:
                    exceeded.append({"window": window, "quantity": name, "metric": metric,
                                     "native": a, "refined": b, "threshold": threshold})
    endpoint = float(np.linalg.norm(native["final_position_m"] - refined["final_position_m"]))
    tilt = abs(native["peak_tilt_deg"] - refined["peak_tilt_deg"])
    return {"event_differences": event_differences, "window_exceedances": exceeded,
            "final_position_delta_m": endpoint, "peak_tilt_delta_deg": tilt,
            "final_position_passed": endpoint <= .005, "peak_tilt_passed": tilt <= .5}


def _refine(root, parent):
    patch = research_patch(parent["scenario"], parent["contact"], parent["algorithm"])
    wave = parent["scenario"] == "spectrum_coupled_exit"
    if wave:
        patch["model_versions"] = {"wake_period_s": .001}
    resolver = ScenarioResolver(root)
    results = {}
    native = None
    for level, (dt, disk) in {"native": (.001, (4, 12)), **LEVELS}.items():
        overrides = patch | {"timing": patch["timing"] | {"dt_s": dt}}
        model = prepare(resolver.resolve(parent["scenario"], overrides=overrides), root, disk_resolution=disk)
        run = simulate(model)
        metrics = _resolution_series(run.history.arrays, model.geometry.rotor_ids, parent["crossings"])
        if native is None:
            native = metrics
            if metrics["crossings"] != parent["crossings"] or run.report.acceptance["passed"] != parent["mission"]:
                raise ValueError(f"refinement origin does not reproduce screened trial {parent['id']}")
        results[level] = {
            "dt_s": dt, "disk": disk, "clock": asdict(model.clock),
            "mission": run.report.acceptance["passed"], "status": run.status,
            "failure": run.report.failure, "metrics": metrics,
            "comparison": None if level == "native" else _resolution_compare(native, metrics),
        }
    return {"source_trial": parent["id"], "levels": results}


def _job(item):
    mode, root, output, row = item
    result = _full(root, output, row) if mode == "full" else _refine(root, row)
    _dump(output / f"{mode}-{row['id']}.json", result)
    print(mode, row["id"], flush=True)
    return mode, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="C06 comparison.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    comparison = read_json(args.results.parent, args.results.name)
    rows = comparison["research"]
    pairs = {tuple(pair["runs"]): pair for pair in comparison["pairs"]}
    flagged = {name for (a, b), pair in pairs.items()
               if pair["comparable"] and next(row["mission"] for row in rows if row["id"] == a) !=
               next(row["mission"] for row in rows if row["id"] == b) for name in (a, b)}
    wave = [row for row in rows if row["scenario"] == "spectrum_coupled_exit"]
    peak = max(wave, key=lambda row: max(abs(event["channels"]["T"]["peak"])
                                        for rotor in row["crossings"]["local"].values()
                                        for event in rotor["events"]))
    flagged.add(peak["id"])
    full = [row for row in rows if not row["mission"] or row is peak
            or (row["scenario"] == "still_exit" and row["contact"] == "hub_curve")]
    jobs = [("full", row) for row in full]
    jobs.extend(("refine", row) for row in rows if row["id"] in flagged)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        completed = list(pool.map(_job, [(mode, args.root.resolve(), output, row) for mode, row in jobs]))
    _dump(output / "followup.json", {phase: [row for name, row in completed if name == phase]
                                    for phase in ("full", "refine")})


if __name__ == "__main__":
    main()
