"""Audit previously recorded native inputs without reconstructing a retired controller."""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from amphisim.results.crossing import detect_crossings
from amphisim.validation.contact_baseline import TABLE, sha256
from amphisim.validation.paired_trials import write

INCLINED = "attitude_priority_inclined_exit"
ANCHORS = {"H15": (3.820, 3.934), "CW15": (4.689, 4.889), "joint17": (5.265, 5.465)}


def read_json(path):
    return json.loads(path.read_text())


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
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
