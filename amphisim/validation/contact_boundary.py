"""Fixed-input contact release and Froude exposure reports for S03 and S04."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from amphisim.propeller.contact_release import contact_weights, release_limit
from amphisim.propeller.exit import FR_STRATEGY_RANGE
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_control import integrate, read_json
from amphisim.validation.contact_permissions import models
from amphisim.validation.contact_closed import WAVE, make_model
from amphisim.validation.paired_trials import write


def trajectory(target, hub, radius, gravity, dt, scale, limits):
    used, candidate = np.empty_like(target), np.empty_like(target)
    state = None
    for i, (a, h, bound) in enumerate(zip(target, hub, limits, strict=True)):
        used[i], candidate[i] = contact_weights(a, state, h, radius, gravity, dt, scale, bound)
        if i + 1 < len(target):
            state = candidate[i]
    return used, candidate


def summarize(t, signal, mask):
    if not mask.any():
        return {"samples": 0}
    indexes = np.flatnonzero(mask)
    peak = indexes[np.argmax(np.abs(signal[mask]))]
    width = np.diff(t)
    return dict(samples=len(indexes), peak=signal[peak], peak_s=t[peak],
                signed_impulse=width @ (signal[:-1] * mask[:-1]),
                absolute_impulse=width @ (np.abs(signal[:-1]) * mask[:-1]))


def load(source, replay, name):
    evidence = read_json(source / "peaks.json")
    record = read_json(replay / "replay.json")
    trial = record["trials"][name]
    path = replay / name / "native.npz"
    if (evidence["replay_sha256"] != sha256(replay / "replay.json")
            or evidence["samples_sha256"] != sha256(source / "samples.npz")
            or trial["native_sha256"] != sha256(path)
            or evidence["trials"][name]["status"] != "complete"
            or trial["comparison"]["status"] != "match"
            or trial["rotor_ids"] != evidence["rotor_ids"]):
        raise ValueError(f"{name}: S01/S02 evidence identity mismatch")
    with np.load(path, allow_pickle=False) as native:
        return dict(native), trial


def protocol(h, trial, model):
    if model.model_digest != trial["manifest"]["model_digest"]:
        raise ValueError("prepared model differs from frozen history")
    t, hub = h["t"], h["height_local_m"]
    dt = model.clock.dt_s
    radius = model.propeller_map.params.D / 2.
    gravity = model.dry_body.gravity_mps2
    band = model.propeller_map.params.band_m
    scale = model.wet_step.water.memory_scale
    air = model.propeller_map.lookup(h["rpm"], "air")
    water = model.propeller_map.lookup(h["rpm"], "water")
    base = np.stack((air.T_N, air.Q_Nm), axis=-1)
    contrast = np.stack((water.T_N, water.Q_Nm), axis=-1) - base
    return t, hub, radius, gravity, band, dt, scale, base, contrast


def confirm(actual, recorded, name, t, ids):
    different = np.argwhere(~np.isclose(actual, recorded, atol=1e-12, rtol=1e-12))
    if different.size:
        i, j, k = different[0]
        raise ValueError(f"{name}: {ids[j]} at {t[i]} s, channel {k}: "
                         f"{actual[i,j,k]} vs {recorded[i,j,k]}")


def release(output, source, replay):
    report = {}
    with (output / "component.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("trial", "step", "time_s", "rotor", "policy", "channel",
                         "hmin_m", "limit", "rpm", "air", "contact", "near", "film",
                         "total", "target_original", "target", "used", "next"))
        for name, chosen, bounds in (("H15", "M1", (3.820, 3.934)), ("CW15", "M2", (4.689, 4.889))):
            h, trial = load(source, replay, name)
            model = models(Path.cwd())[0] if name == "H15" else make_model(Path.cwd(), WAVE, "W", .001, 1., 15)
            t, hub, r, g, band, dt, scale, base, contrast = protocol(h, trial, model)
            hmin = h["disk_point_clearance_m"].min(axis=2)
            gate = release_limit(hmin, band)
            target = h["weight_target"]
            ids = trial["rotor_ids"]
            j = ids.index(chosen)
            corrections = np.stack((h["near_thrust_N"], h["near_torque_Nm"]), axis=-1)
            film = np.stack((np.zeros_like(hub), h["blade_film_torque_Nm"]), axis=-1)
            plain = np.ones_like(hub)
            original, nxt = trajectory(target, hub, r, g, dt, scale, plain)
            confirm(original, h["weight_used"], "W adopted", t, ids)
            confirm(nxt, h["weight_next"], "W candidate", t, ids)
            dry = hmin >= band
            report[name] = {}
            for label, memory, limit in (("W", scale, plain), ("N", 0., plain), ("bounded_W", scale, gate)):
                used, candidate = trajectory(target, hub, r, g, dt, memory, limit)
                contact = used * contrast
                adopted_target = np.minimum(target, limit[..., None])
                if label == "bounded_W":
                    for rotor in range(len(ids)):
                        changes = np.flatnonzero(gate[:, rotor] < 1.)
                        end = changes[0] if changes.size else len(t)
                        np.testing.assert_array_equal(used[:end, rotor], original[:end, rotor])
                        np.testing.assert_array_equal(candidate[:end, rotor], nxt[:end, rotor])
                    assert not (used[dry].any() or candidate[dry].any() or contact[dry].any())
                total = base + contact + corrections + film
                if label == "W":
                    confirm(total, np.stack((h["T"], h["Q"]), axis=-1), "load accounting", t, ids)
                window = (t >= bounds[0]) & (t < bounds[1])
                report[name][label] = {
                    scope: {channel: summarize(t, contact[:, j, k], mask) for k, channel in enumerate(("T", "Q"))}
                    for scope, mask in (("window", window), ("dry_tail", dry[:, j]),
                                        ("dry_tail_in_window", dry[:, j] & window))}
                for i, stamp in enumerate(t):
                    for rotor, ident in enumerate(ids):
                        for k, channel in enumerate(("T", "Q")):
                            idx = (i, rotor, k)
                            writer.writerow((name, i, stamp, ident, label, channel, hmin[i, rotor],
                                limit[i, rotor], h["rpm"][i, rotor], base[idx], contact[idx],
                                corrections[idx], film[idx], total[idx], target[idx],
                                adopted_target[idx], used[idx], candidate[idx]))
    return report


def exposure(output, source, replay):
    h, trial = load(source, replay, "H15")
    model, _ = models(Path.cwd())
    t, hub, r, g, band, dt, scale, _, contrast = protocol(h, trial, model)
    curve = model.wet_step.curve
    clearance = hub - h["vortex_reference_depth_m"]
    ref = h["wet_reference_rpm"]
    valid = h["ref_valid"].astype(bool)
    exiting = h["regime"] == 3
    intervals = np.arange(len(t))[:, None] < len(t) - 1
    targets, fr, outside = curve.target(clearance, ref, radius_m=r, gravity_mps2=g, band_m=band, strategy="linear")
    edge, _, _ = curve.target(clearance, ref, radius_m=r, gravity_mps2=g, band_m=band, strategy="edge")
    low, high = FR_STRATEGY_RANGE
    effective = np.where(ref == 0., low, fr)
    edge_fr = np.clip(effective, low, high)
    x = clearance / r * curve.fr_train / effective
    edge_x = clearance / r * curve.fr_train / edge_fr
    coordinate = (x < curve.x[0]) | (x > curve.x[-1])
    zero = clearance > band
    changed = np.any(np.abs(edge - targets) > 1e-12, axis=-1)
    active = exiting & intervals
    ids = trial["rotor_ids"]
    linear = np.where(exiting[..., None], targets, h["weight_target"])
    edge_target = np.where(exiting[..., None], edge, h["weight_target"])
    confirm(linear, h["weight_target"], "linear target", t, ids)
    report = {"counts": {key: int(np.count_nonzero(active & mask)) for key, mask in {
        "exiting": True, "valid_below": valid & (fr < low), "missing_reference": ~valid,
        "target_changed": changed, "coordinate_outside": coordinate,
        "forced_zero": zero, "coordinate_and_forced_zero": coordinate & zero}.items()}}
    tail = h["disk_point_clearance_m"].min(axis=2) >= band
    weights = {}
    for label, memory in (("N", 0.), ("W", scale)):
        a, _ = trajectory(linear, hub, r, g, dt, memory, np.ones_like(hub))
        b, _ = trajectory(edge_target, hub, r, g, dt, memory, np.ones_like(hub))
        weights[label] = (a, b)
        if label == "W":
            confirm(a, h["weight_used"], "linear W adopted", t, ids)
        diff = (b - a) * contrast
        report[label] = {ident: {channel: {
            region: summarize(t, diff[:, j, k], mask[:, j]) for region, mask in (
                ("exiting", active), ("non_exiting", ~exiting & intervals),
                ("dry_tail", tail & intervals), ("exiting_and_dry_tail", active & tail))}
            for k, channel in enumerate(("T", "Q"))} for j, ident in enumerate(ids)}
    a, b = weights["W"]
    j = ids.index("M1")
    stamp = int(np.argmin(abs(t - 3.907)))
    report["M1"] = {"common_window": {name: integrate(t, array[:, j, 0] * contrast[:, j, 0], [(3.7, 5.)])
                                       for name, array in (("linear", a), ("edge", b))},
                    "sample_3_907": dict(regime=int(h["regime"][stamp,j]),
                        linear=a[stamp,j,0]*contrast[stamp,j,0], edge=b[stamp,j,0]*contrast[stamp,j,0])}
    with (output / "fr.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "time_s", "rotor", "interval", "exiting", "dry_tail",
            "reference_rpm", "reference_valid", "clearance_m", "Fr_raw", "Fr_linear", "Fr_edge",
            "outside", "x_linear", "x_edge", "x_linear_lookup", "x_edge_lookup", "coordinate_outside",
            "forced_zero", "target_changed", "T_linear", "Q_linear", "T_edge", "Q_edge",
            "T_W_linear", "Q_W_linear", "T_W_edge", "Q_W_edge"))
        for i, stamp in enumerate(t):
            for j, ident in enumerate(ids):
                p = (i, j)
                writer.writerow((i, stamp, ident, intervals[i,0], exiting[p], tail[p], ref[p], valid[p],
                    clearance[p], fr[p], effective[p], edge_fr[p], outside[p], x[p], edge_x[p],
                    np.clip(x[p], curve.x[0], curve.x[-1]), np.clip(edge_x[p], curve.x[0], curve.x[-1]),
                    coordinate[p], zero[p], changed[p] and exiting[p],
                    *linear[p], *edge_target[p], *a[p], *b[p]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("release", "fr"))
    parser.add_argument("source", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run = release if args.study == "release" else exposure
    result = run(args.output, args.source, args.replay)
    write(args.output / ("release.json" if args.study == "release" else "fr-effect.json"),
          dict(command=[sys.executable, "-B", "-m", "amphisim.validation.contact_boundary", *sys.argv[1:]],
               audit_sha256=sha256(args.source / "peaks.json"), result=result))


if __name__ == "__main__":
    main()
