"""Replay and audit native contact histories for S01 and S02."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.crossing import detect_crossings
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.validation.contact_baseline import TABLE, freeze, sha256
from amphisim.validation.contact_closed import WAVE, make_model
from amphisim.validation.contact_permissions import models
from amphisim.validation.optimization import provenance
from amphisim.validation.paired_trials import write

INCLINED = "attitude_priority_inclined_exit"
HISTORY = Path("runs/json/spectrum_coupled_exit_n91xjpi3")
JOBS = {
    "H15": (WAVE, "H", 15), "CW15": (WAVE, "W", 15),
    "joint17": (WAVE, "joint", 17),
    "inclined-quasi-H": (INCLINED, "H", 15),
    "inclined-W-H": (INCLINED, "H", 15),
    "inclined-quasi-C0": (INCLINED, "N", 15),
    "inclined-W-C0": (INCLINED, "W", 15),
}
BASE_FIELDS = "t position_world_m quaternion_wxyz T Q duty rpm control_updated wake_frame_step".split()
ANCHORS = {"H15": (3.820, 3.934), "CW15": (4.689, 4.889), "joint17": (5.265, 5.465)}


def read_json(path):
    return json.loads(path.read_text())


def compare(expected, actual, fields, ids):
    """Report the first mismatch in native sample order across channels."""
    failures = []
    for key in fields:
        if key not in expected or key not in actual:
            return {"status": "missing", "channel": key}
        left, right = expected[key], actual[key]
        if left.shape != right.shape:
            return {"status": "shape_mismatch", "channel": key,
                    "expected": left.shape, "actual": right.shape}
        same = (np.isclose(left, right, rtol=1e-12, atol=1e-12)
                if left.dtype.kind == "f" and key != "t" else left == right)
        indexes = np.argwhere(~same)
        if indexes.size:
            index = tuple(indexes[0])
            rotor = ids[index[1]] if left.ndim == 2 and key in {"T", "Q", "rpm", "duty"} else None
            failures.append((index[0], key, rotor, left[index].item(), right[index].item()))
    if failures:
        i, key, rotor, left, right = min(failures)
        return dict(status="mismatch", sample=int(i), time_s=float(expected["t"][i]),
                    channel=key, rotor=rotor, expected=left, actual=right)
    return {"status": "match", "fields": list(fields)}


def capture(root, output, name, archived_ids):
    scene, arm, seed = JOBS[name]
    model = make_model(root, scene, arm, .001, 1., seed)
    if name == "H15":
        model, _ = models(root)
    if name in {"inclined-W-H", "inclined-quasi-C0"}:
        resolver = ScenarioResolver(root)
        overrides = {"recording": {"level": "full", "plots": False},
                     "rotor_transition_model": "coupled" if arm == "H" else "quasisteady"}
        if arm == "N":
            overrides.update(observation_mode="limited", timing={"dt_s": .001, "control_period_s": .001},
                             limited_sensor={"period_s": .001, "delay_s": 0., "max_age_s": .008,
                                             "noise_std": 0., "bias": 0., "seed": 0})
        model = prepare(resolver.resolve(scene, overrides=overrides), root)
    ids = tuple(model.geometry.rotor_ids)
    if ids != tuple(archived_ids):
        raise ValueError(f"{name}: rotor identity differs: {ids} vs {archived_ids}")
    resume = None
    if name == "joint17":
        shared, shared_trim = initialize(make_model(root, scene, "W", .001, 1., seed))
        candidate, _ = initialize(model)
        resume = Checkpoint(model.model_digest, replace(
            candidate, body=shared.body, shaft_speed_radps=shared.shaft_speed_radps,
            duty=shared.duty, previous_bus_V=shared.previous_bus_V))
        write(output / "common_trim.json", asdict(shared_trim))
    disk_points = []

    def collect(view):
        water = view.wet_diagnostics.water
        points = (view.kinematics.hub_W[:, None, :] +
                  model.wet_step.grid.offset_B @ view.kinematics.R_WB.T)
        clearance = points[..., 2] if water is None else water.disk_point_clearance_m
        disk_points.append(clearance.copy())

    result = simulate(model, resume=resume, on_sample=collect)
    record = dict(moment_term_ids=result.history.term_ids if result.history else (), status=result.status, rotor_ids=ids, manifest=result.manifest,
                  last_valid_step=result.last_valid_step, passed=(result.report.acceptance or {}).get("passed"),
                  failure=asdict(result.report.failure) if result.report.failure else None,
                  trim=asdict(result.trim) if result.trim else None)
    if result.history is None:
        return record
    fields = result.history.describe()["fields"]
    arrays = {key: result.history[key] for key in fields}
    arrays["disk_point_clearance_m"] = np.asarray(disk_points[:len(arrays["t"])])
    if model.sensor is not None and "observation_time_s" in arrays:
        stamps = arrays["observation_time_s"]
        valid = stamps >= 0
        indexes = np.rint(stamps[valid] / model.clock.dt_s).astype(int)
        if not np.allclose(arrays["t"][indexes], stamps[valid], rtol=0, atol=1e-12):
            raise ValueError("sensor timestamps do not align with native samples")
        switches = np.zeros((len(stamps), len(ids)), dtype=bool)
        clearance = arrays.get("height_detection_m", arrays["height_local_m"])
        switches[valid] = clearance[indexes] < 0
        arrays.update(observed_wet_switch=switches, observed_wet_switch_valid=valid)
    arrays["sample_index"] = np.arange(len(arrays["t"]))
    write(output / "initial.json", checkpoint_snapshot(result.initial_checkpoint))
    historical = root / (HISTORY / "history.npz" if name == "H15" else
                         Path("runs/contact-study") / f"{scene}-{arm}-0.001-1-{seed}/native.npz")
    if name in {"inclined-W-H", "inclined-quasi-C0"}:
        historical = None
    compared = {"status": "missing"}
    old_fields = set()
    if historical and historical.is_file():
        if name != "H15":
            metadata = read_json(historical.with_name("trial.json"))
            if metadata["native_sha256"] != sha256(historical):
                raise ValueError(f"{name}: historical history digest differs")
        with np.load(historical, allow_pickle=False) as old:
            old_fields = set(old.files)
            compared = compare(old, arrays, BASE_FIELDS if name == "H15" else
                               [key for key in BASE_FIELDS if key != "wake_frame_step" or scene == WAVE], ids)
    np.savez_compressed(output / "native.npz", **arrays)
    return dict(record, historical=str(historical) if historical else None, comparison=compared,
                native_sha256=sha256(output / "native.npz"), fields=fields,
                sources={key: ("historical_and_replayed" if key in compared.get("fields", [])
                               else "replayed_historical_channel" if key in old_fields
                               else "same_model_supplement") for key in arrays})


def replay(root, output):
    historical = freeze(root, root / HISTORY)
    command = [sys.executable, "-B", "-m", __name__ if __name__ != "__main__"
               else "amphisim.validation.contact_control", "replay", str(output)]
    output.mkdir(parents=True)
    inputs = dict(provenance(root), historical=historical, command=command,
                  patch=subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=root, text=True),
                  input_sha256={str(p.relative_to(root)): sha256(p) for p in
                                [root / "simulation.json", *sorted((root / "configs").rglob("*.json")),
                                 *sorted((root / "data").rglob("*.json"))]},
                  plan={name: dict(scene=scene, arm=arm, seed=seed, status="complete",
                                   expected_stagnation=name.endswith("C0"))
                        for name, (scene, arm, seed) in JOBS.items()})
    write(output / "inputs.json", inputs)
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending = {}
        for name in JOBS:
            dest = output / name
            dest.mkdir()
            pending[name] = pool.submit(capture, root, dest, name, historical["rotor_ids"])
        rows = {}
        for name, future in pending.items():
            try:
                rows[name] = future.result()
            except (ValueError, RuntimeError, KeyError, OSError) as error:
                rows[name] = dict(status="unavailable", failure=str(error))
            write(output / name / "trial.json", rows[name])
            print(name, rows[name]["status"], rows[name].get("comparison"), flush=True)
    write(output / "replay.json", dict(trials=rows, inputs_sha256=sha256(output / "inputs.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("replay").add_argument("output", type=Path)
    audit_cmd = commands.add_parser("audit")
    audit_cmd.add_argument("source", type=Path)
    audit_cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "replay":
        replay(Path.cwd(), args.output)
    else:
        audit(args.source, args.output)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def merge_windows(windows):
    merged = []
    for lower, upper in sorted(windows):
        if merged and lower <= merged[-1][1]:
            merged[-1][1] = max(upper, merged[-1][1])
        else:
            merged.append([lower, upper])
    return merged


def integrate(t, values, windows):
    left = linear = 0.
    for lower, upper in merge_windows(windows):
        lower, upper = max(lower, t[0]), min(upper, t[-1])
        if lower >= upper:
            continue
        width = np.maximum(0., np.minimum(t[1:], upper) - np.maximum(t[:-1], lower))
        left += float(width @ values[:-1])
        knots = np.r_[lower, t[(t > lower) & (t < upper)], upper]
        linear += float(np.trapz(np.interp(knots, t, values), knots))
    return {"left": left, "linear": linear}


def scan(name, h, ids, expected_time, table):
    required = {"t", "T", "Q", "rpm", "weight_used", "weight_target", "disk_wet_fraction",
                "disk_min_clearance_m", "disk_point_clearance_m", "height_background_m", "height_local_m",
                "torque_body_Nm", "omega_body_radps", "sample_index", "wet_detection"}
    missing = sorted(required - h.keys())
    if missing:
        raise ValueError(f"missing channels: {missing}")
    t = h["t"]
    if not np.array_equal(h["sample_index"], np.arange(len(expected_time))) or not np.allclose(
            t, expected_time, rtol=0, atol=1e-12):
        raise ValueError("missing or misaligned native samples")
    rpm = h["rpm"]
    contrast = [np.interp(rpm, table["rpm_grid"], table[f"{kind}_water_{unit}"]) -
                np.interp(rpm, table["rpm_grid"], table[f"{kind}_air_{unit}"])
                for kind, unit in (("thrust", "N"), ("torque", "Nm"))]
    mixed_t, mixed_q = (contrast[i] * h["weight_used"][..., i] for i in range(2))
    channels = dict(T=h["T"], Q=h["Q"], rpm=rpm, mixed_T=mixed_t, mixed_Q=mixed_q)
    events = {surface: [asdict(event) for event in detect_crossings(
        t, h[f"height_{surface}_m"], ids)] for surface in ("background", "local")}
    stats = dict(events=events, rotors={}, extrema={})
    windows = []
    for channel in ("torque_body_Nm", "omega_body_radps"):
        stats["extrema"][channel] = []
        for axis, series in enumerate(h[channel].T):
            for index in (np.argmin(series), np.argmax(series)):
                stats["extrema"][channel].append(dict(axis=axis, time_s=t[index], value=series[index]))
    for j, rotor in enumerate(ids):
        def retain(kind, lower, upper):
            windows.append(dict(trial=name, rotor=rotor, kind=kind, start_s=lower, end_s=upper,
                                truncated=bool(lower < t[0] or upper > t[-1])))

        for kind, bounds in [("common", (3.7, 5.0)), ("anchor", ANCHORS.get(name))]:
            if bounds:
                retain(kind, *bounds)
        for event in events["local"]:
            if event["rotor_id"] == rotor:
                stamp = event["time_s"]
                retain(event["direction"], stamp - .1, stamp + .1)

        wet = h["disk_wet_fraction"][:, j]
        dry = h["disk_point_clearance_m"][:, j].min(axis=1) >= .005
        tail = dry & ((mixed_t[:, j] != 0) | (mixed_q[:, j] != 0))
        segments = {}
        for kind, mask in (("partial", (wet > 0) & (wet < 1)), ("dry_tail", tail)):
            segments[kind] = []
            for start, stop in runs(mask):
                end = t[min(stop, len(t) - 1)]
                retain(kind, t[start], end)
                section = slice(start, stop)
                segments[kind].append(dict(start_s=t[start], end_s=end,
                    samples=int(stop-start),
                    extrema={key: [float(values[section, j].min()), float(values[section, j].max())]
                             for key, values in channels.items()}))
        extrema = {}
        for key, values in channels.items():
            series = values[:, j]
            extrema[key] = []
            for index in (np.argmin(series), np.argmax(series)):
                extrema[key].append(dict(time_s=t[index], value=series[index]))
                retain(key + "_extreme", t[index] - .1, t[index] + .1)
        for kind, mask in (("above_1N_dry", tail & (mixed_t[:, j] > 1)),
                           ("above_20N", h["T"][:, j] > 20)):
            first = np.flatnonzero(mask)
            if first.size:
                k = first[0]
                retain(kind, t[max(0, k-5)], t[min(len(t)-1, k+5)])
        tails = segments["dry_tail"]
        lengths = [entry["end_s"] - entry["start_s"] for entry in tails]
        intervals = [(entry["start_s"], entry["end_s"]) for entry in tails]
        selected = [(w["start_s"], w["end_s"]) for w in windows if w["rotor"] == rotor]
        stats["rotors"][rotor] = dict(
            extrema=extrema, segments=segments, tail_duration_s=sum(lengths),
            tail_longest_s=max(lengths, default=0.), tail_above_1N_s=float(
                np.diff(t) @ (tail & (mixed_t[:, j] > 1))[:-1]),
            tail_impulse=integrate(t, mixed_t[:, j], intervals),
            wet_switch_always=bool(h["wet_detection"][:, j].all()),
            window_impulses={key: integrate(t, channels[key][:, j], selected)
                             for key in ("T", "Q", "mixed_T", "mixed_Q")})
    if name in ANCHORS:
        lower, upper = ANCHORS[name]
        mask = (t >= lower) & (t < upper)
        j = {"H15": 0, "CW15": 1, "joint17": 2}[name]
        selector = mask.copy()
        if name == "CW15":
            selector &= h["disk_point_clearance_m"][:, j].min(axis=1) >= .005
        if not selector.any():
            raise ValueError(f"{name}: historical anchor has no eligible samples")
        channel = h["T"] if name == "joint17" else mixed_t
        stamps = np.flatnonzero(selector)
        index = stamps[np.argmax(channel[selector, j])]
        stats["anchor"] = dict(time_s=t[index], thrust_N=h["T"][index, j], mixed_N=mixed_t[index, j],
            min_clearance_m=h["disk_min_clearance_m"][index, j],
            partial_samples=int(np.count_nonzero((h["disk_wet_fraction"][mask, j] > 0)
                                                & (h["disk_wet_fraction"][mask, j] < 1))),
            zero_target_samples=int(np.count_nonzero(np.all(h["weight_target"][mask, j] == 0, axis=1))),
            nonzero_used_samples=int(np.count_nonzero(np.any(h["weight_used"][mask, j] != 0, axis=1))))
    if name.endswith("C0"):
        allocated = h.get("command_target_thrust_N")
        integral = h.get("priority_integrals_m_s")
        if integral is not None:
            integral = integral[:, 2]
        stats["stall"] = dict(wet_switch_always=bool(h["observed_wet_switch"].all())
            if "observed_wet_switch" in h and h["observed_wet_switch_valid"].all() else None,
            final_height_m=h["position_world_m"][-1, 2],
            assigned_thrust_N=None if allocated is None else allocated[-1].sum(),
            actual_thrust_N=h["T"][-1].sum(),
            thrust_gap_N=None if allocated is None else (allocated[-1]-h["T"][-1]).sum(),
            integral_at_limit_s=None if integral is None else np.diff(t) @ (integral[:-1] >= 1.))
    return stats, windows, dict(h, mixed_T=mixed_t, mixed_Q=mixed_q)


def audit(source, output):
    replay_report = read_json(source / "replay.json")
    if replay_report["inputs_sha256"] != sha256(source / "inputs.json"):
        raise ValueError("replay inputs changed")
    inputs = read_json(source / "inputs.json")
    ids = tuple(inputs["historical"]["rotor_ids"])
    if sha256(TABLE) != inputs["input_sha256"][str(TABLE)]:
        raise ValueError("static table changed")
    table = read_json(TABLE)
    output.mkdir(parents=True)
    windows, samples, peaks = [], {}, {}
    for name in inputs["plan"]:
        trial = replay_report["trials"].get(name, {})
        path = source / name / "native.npz"
        if trial.get("status") != "complete" or not path.is_file():
            peaks[name] = {"status": "missing", "replay_status": trial.get("status")}
            continue
        if tuple(trial["rotor_ids"]) != ids or sha256(path) != trial["native_sha256"]:
            peaks[name] = {"status": "identity_mismatch"}
            continue
        if trial["comparison"]["status"] not in {"match", "missing"}:
            peaks[name] = {"status": "replay_mismatch", "comparison": trial["comparison"]}
            continue
        with np.load(path, allow_pickle=False) as data:
            try:
                stats, rows, series = scan(name, dict(data), ids,
                    np.arange(trial["last_valid_step"] + 1) * inputs["historical"]["runtime"]["dt_s"], table)
            except ValueError as error:
                peaks[name] = {"status": "missing_or_invalid", "reason": str(error)}
                continue
        peaks[name] = dict(status="complete", **stats)
        windows.extend(rows)
        samples.update({f"{name}/{key}": values for key, values in series.items()})
    with (output / "windows.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "rotor", "kind", "start_s", "end_s", "truncated"])
        writer.writeheader()
        writer.writerows(windows)
    np.savez_compressed(output / "samples.npz", **samples)
    write(output / "peaks.json", dict(rotor_ids=ids, trials=peaks, command=sys.argv,
                                    replay_sha256=sha256(source / "replay.json"),
                                    samples_sha256=sha256(output / "samples.npz")))


if __name__ == "__main__":
    main()
