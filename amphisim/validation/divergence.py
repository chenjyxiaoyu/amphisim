"""Compare native peaks, common samples and per-event signed impulses."""

import argparse
from pathlib import Path

import numpy as np

from amphisim.validation.benchmarks import _write
from amphisim.validation.convergence import compare, event_rows, impulse
from amphisim.validation.resampling import read_run

SIDES = ("coarse", "fine")
COMMON = (3.7, 4.8)


def investigate(a, b, key, fraction):
    if a is None or b is None:
        return None
    threshold = max(1e-6 if key == "Q" else 1e-4, fraction * abs(b))
    return dict(coarse=a, fine=b, delta=a-b, threshold=threshold, stable=abs(a-b) <= threshold)


def event_windows(histories, ids, group, sequences):
    j = ids.index(group[0])
    rows = []
    for key in sorted(set().union(*sequences), key=lambda k: min(s.get(k, np.inf) for s in sequences)):
        row = dict(rotor=group[0], surface=group[1], direction=key[0], occurrence=key[1],
                   comparison=None, time_difference_s=None, time_stable=None)
        for side, h, sequence in zip(SIDES, histories, sequences, strict=True):
            row[side] = None
            if key in sequence:
                center = sequence[key]
                row[side] = {"time_s": center, "bounds_s": [center-.1, center+.1],
                             "overlaps": [k for k, t in sequence.items() if k != key and abs(t-center) < .2],
                             **{c: impulse(h["t"], h[c][:, j], center) for c in ("T", "Q")}}
        a, b = row["coarse"], row["fine"]
        if a and b:
            row["time_difference_s"] = a["time_s"] - b["time_s"]
            row["time_stable"] = abs(row["time_difference_s"]) <= .002
            row["comparison"] = {c: investigate(a[c], b[c], c, .02) for c in ("T", "Q")}
        rows.append(row)
    return rows


def rotor_results(histories, reports, ids, sampling):
    results = []
    events = [event_rows(report["metrics"]) for report in reports]
    lo, hi = COMMON
    for j, rotor in enumerate(ids):
        common = {}
        for c in ("T", "Q"):
            values = [impulse(h["t"], h[c][:, j], (lo+hi)/2, (hi-lo)/2) for h in histories]
            common[c] = investigate(*values, c, .02)
        for surface in ("background", "local"):
            sequences = [{(d, n): time for (r, s, d, n), time in side.items()
                          if (r, s) == (rotor, surface)} for side in events]
            rows = event_windows(histories, ids, (rotor, surface), sequences)
            counts = [sum(d == "entry" for d, n in seq) for seq in sequences]
            counts_by_mode = []
            for sample in sampling:
                modes = sample["surfaces"][surface]["events"]
                counts_by_mode.append({mode: sum(event["rotor_id"] == rotor for event in events)
                                       for mode, events in modes.items()})
            sampling_stable = all(len(set(count.values())) == 1 for count in counts_by_mode)
            mismatch = sequences[0].keys() != sequences[1].keys()
            grazing = [[item for item in report["metrics"]["near_tangencies"]
                        if item["rotor"] == rotor and item["surface"] == surface] for report in reports]
            critical = mismatch or not sampling_stable or bool(grazing[0]) != bool(grazing[1])
            for row in rows:
                row["pairing"] = ("unpaired" if row["comparison"] is None else
                                  "ordinal_only" if mismatch else "matched")
            if mismatch and sampling_stable:
                explanation = "Counts differ between closed loops and persist across both sampling phases."
            elif not sampling_stable:
                explanation = "Counts change with sampling on a fixed trajectory."
            else:
                explanation = "Counts agree at all tested resolutions and phases."
            final = [report["checks"].get("stable_final_second", True) and
                     bool(np.all(h[f"height_{surface}_m"][h["t"] >= 9, j] > 0))
                     for report, h in zip(reports, histories)]
            stable = all(row["comparison"] and all(v and v["stable"] for v in row["comparison"].values())
                         for row in rows)
            times = [value for sequence in sequences for value in sequence.values()]
            coverage = all(lo <= value - .1 and value + .1 <= hi for value in times)
            expanded = None
            if not coverage:
                bounds = (min(lo, min(times)-.1), max(hi, max(times)+.1))
                center = sum(bounds)/2
                half = (bounds[1]-bounds[0])/2
                expanded = dict(bounds_s=bounds, impulses={
                    field: investigate(*(impulse(h["t"], h[field][:, j], center, half) for h in histories),
                                       field, .02) for field in ("T", "Q")})
            results.append(dict(rotor=rotor, surface=surface, entries=counts, critical=critical,
                                sampling_counts=counts_by_mode, interpretation=explanation,
                                grazing=grazing, final_exit=final, final_exit_stable=all(final) and any(
                                    key[0] == "exit" for key in sequences[0]) and any(
                                    key[0] == "exit" for key in sequences[1]),
                                event_impulses="undetermined" if critical or not rows else
                                "stable" if stable else "investigate", events=rows,
                                common_window_s=COMMON, common_impulses=common,
                                common_covers_event_windows=coverage, expanded_window=expanded))
    return results


def aligned(history, t):
    # Both physical clocks share exact samples. Hold duty from the last control tick.
    indices = np.searchsorted(history["t"], t)
    if not np.array_equal(history["t"][indices], t):
        raise ValueError("expected nested physical clocks")
    fields = """position_world_m quaternion_wxyz rpm T Q I effective_duty rotor_position_world_m
                eta_background_m eta_detection_m eta_local_m height_background_m height_local_m""".split()
    values = {key: history[key][indices] for key in fields}
    ticks = np.flatnonzero(history["control_updated"])
    if not len(ticks) or ticks[0] != 0:
        raise ValueError("missing initial control tick")
    values["duty"] = history["duty"][ticks[np.searchsorted(ticks, indices, side="right")-1]]
    if not np.array_equal(values["duty"], history["duty"][indices]):
        raise ValueError("command not held between updates")
    return values


def first_divergence(histories, ids, output):
    t = histories[0]["t"]
    a, b = [aligned(h, t) for h in histories]
    delta = {k: a[k]-b[k] for k in a}
    q, p = a["quaternion_wxyz"], b["quaternion_wxyz"]
    angle = 4*np.arcsin(np.clip(np.minimum(np.linalg.norm(q-p, axis=1),
                                           np.linalg.norm(q+p, axis=1))/2, 0, 1))
    channels = {"position_m": (np.linalg.norm(delta["position_world_m"], axis=1), 1e-5),
                "rotation_rad": (angle, 1e-4)}
    for key in ("rpm", "T", "Q", "I", "duty", "effective_duty"):
        for j, rotor in enumerate(ids):
            limit = .1 if key == "rpm" else 1e-6 if key == "Q" else 1e-4
            channels[f"{rotor}.{key}"] = (delta[key][:, j], limit)
    summary = {}
    hits = []
    for key, (values, limit) in channels.items():
        over = np.flatnonzero(abs(values) > limit)
        if len(over):
            hits.append((int(over[0]), key))
        summary[key] = dict(max_abs=abs(values).max(), rms=np.sqrt(np.mean(values**2)),
                            threshold=limit, first_s=t[over[0]] if len(over) else None)
    contributions = dict(hub=delta["rotor_position_world_m"][:, :, 2],
                         background=-delta["eta_background_m"],
                         wake=delta["eta_background_m"]-delta["eta_detection_m"],
                         vortex=delta["eta_detection_m"]-delta["eta_local_m"])
    if not np.allclose(sum(contributions.values()), delta["height_local_m"], atol=1e-12, rtol=0):
        raise ValueError("clearance decomposition failed")
    np.savez_compressed(output / "aligned.npz", t=t, **contributions,
                        **{key: values for key, (values, limit) in channels.items()})
    first = None
    if hits:
        index, name = min(hits)
        window = slice(max(0, index-5), index+6)
        if t[index] < 4:
            for side, h in zip(SIDES, histories):
                mask = (h["t"] >= t[window][0]) & (h["t"] <= 4.8)
                np.savez_compressed(output / f"{side}-extended.npz",
                                    **{k: v[mask] for k, v in h.items()})
        first = dict(index=index, time_s=t[index], channel=name, times_s=t[window],
                     coarse={k: v[window] for k, v in a.items()},
                     fine={k: v[window] for k, v in b.items()},
                     contributions_m={k: v[window] for k, v in contributions.items()})
    return dict(first=first, channels=summary,
                thresholds="Position/rotation/rpm: compatibility section 19. Other channels: "
                           "absolute diagnostic triggers only, independent of peak and impulse tests.")


def analyze(source, output):
    output.mkdir(parents=True)
    histories, reports, samples = zip(*(read_run(source / side) for side in SIDES))
    ids = tuple(reports[0]["rotor_ids"])
    if reports[0]["rotor_ids"] != reports[1]["rotor_ids"]:
        raise ValueError("different rotor order")
    if [r["settings"]["dt_s"] for r in reports] != [.0005, .00025]:
        raise ValueError("expected 0.5 and 0.25 ms runs in that order")
    for key in ("tables", "waves", "control_period_s", "wake_period_s", "grid_dx_m",
                "grid_cells", "rings", "sectors"):
        if reports[0]["settings"][key] != reports[1]["settings"][key]:
            raise ValueError(f"different {key}")
    for side, sample in zip(SIDES, samples):
        _write(output / f"{side}-sampling.json", sample)
    _write(output / "first.json", first_divergence(histories, ids, output))
    comparison = compare(*reports)
    comparison["peak_checks"] = {
        key: {rotor: investigate(*(r["metrics"]["peaks"][key][rotor] for r in reports), key, .05)
              for rotor in ids} for key in ("T", "Q", "I")}
    comparison.update(position_stable=comparison["position_distance_m"] <= .005,
                      tilt_stable=abs(comparison["tilt_difference_deg"]) <= .5,
                      rotors=rotor_results(histories, reports, ids, samples),
                      native=[{key: r["metrics"][key] for key in
                               ("peaks", "peak_times_s", "near_tangencies")} for r in reports])
    _write(output / "comparison.json", comparison)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.output)
