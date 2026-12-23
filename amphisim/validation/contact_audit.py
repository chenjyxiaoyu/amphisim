"""Audit native contact windows in the frozen spectrum exit archive."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from amphisim.results.crossing import detect_crossings
from amphisim.results.reader import read_history
from amphisim.validation.contact_baseline import TABLE, check_load, sha256, verify_identity


FIELDS = (
    "t", "rpm", "T", "Q", "height_background_m", "height_detection_m", "height_local_m",
    "disk_min_clearance_m", "disk_max_clearance_m", "disk_wet_fraction", "regime",
    "weight_target", "weight_used", "weight_next", "near_thrust_N", "near_torque_Nm",
    "blade_film_torque_Nm", "step_load_torque_Nm",
)


def audit(root, frozen_path, output):
    frozen = json.loads(frozen_path.read_text())
    archive = root / frozen["archive"]
    for name in ("config.json", "history.npz"):
        if sha256(archive / name) != frozen["archive_sha256"][name]:
            raise ValueError(f"frozen archive mismatch: {name}")
    config = json.loads((archive / "config.json").read_text())
    verify_identity(config)
    table_path = root / TABLE
    if sha256(table_path) != config["resolved_config"]["static_table"]["sha256"]:
        raise ValueError("static table digest differs")
    table = json.loads(table_path.read_text())
    history = read_history(archive / "history.npz", config)
    ids = tuple(config["rotor_ids"])
    data = {key: history[key] for key in FIELDS}
    time = data["t"]
    low, high = data["disk_min_clearance_m"], data["disk_max_clearance_m"]
    data["contact"] = np.select(
        [high < 0, (low < 0) & (high > 0), low > .005, low > 0],
        ["submerged", "partial", "above_band", "above_in_band"], default="touch"
    )
    weights = data["weight_used"]
    for index, (channel, name, unit, corrections) in enumerate((
        ("T", "thrust", "N", ("near_thrust_N",)),
        ("Q", "torque", "Nm", ("near_torque_Nm", "blade_film_torque_Nm")),
    )):
        check_load(history, table, ids, channel, name, unit, index, corrections)
        air, water = (np.interp(data["rpm"], table["rpm_grid"], table[f"{name}_{medium}_{unit}"])
                      for medium in ("air", "water"))
        contrast = water - air
        weight = weights[..., index]
        increment = weight * contrast
        speed_term = (weight[1:] + weight[:-1]) * .5 * np.diff(contrast, axis=0)
        weight_term = (contrast[1:] + contrast[:-1]) * .5 * np.diff(weight, axis=0)
        np.testing.assert_allclose(speed_term + weight_term, np.diff(increment, axis=0),
                                   atol=1e-12, rtol=1e-12)
        data.update({f"{channel}_air": air, f"{channel}_water": water,
                     f"{channel}_mix_delta": increment, f"{channel}_speed_change": speed_term,
                     f"{channel}_weight_change": weight_term})
    rows = []

    def window(kind, rotor, start, end, surface="", direction="", event_time=None, mask=True):
        j = ids.index(rotor)
        duration = np.maximum(0., np.minimum(time[1:], end) - np.maximum(time[:-1], start))
        duration *= mask
        active = duration > 1e-14
        if not active.any():
            return
        row = dict(kind=kind, rotor=rotor, surface=surface, direction=direction,
                   event_time_s=event_time, start_s=start, end_s=end,
                   samples=int(active.sum()), duration_s=float(duration.sum()))
        for key, unit in (("T", "Ns"), ("Q", "Nms")):
            for field in (key, f"{key}_mix_delta"):
                values = data[field][:-1, j]
                row[f"{field}_impulse_{unit}"] = float(values @ duration)
                row[f"{field}_absolute_impulse_{unit}"] = float(np.abs(values) @ duration)
                row[f"{field}_peak"] = float(values[active].max())
        rows.append(row)

    window("mechanism", "M1", 3.820, 3.934)
    start, end = np.rint(np.array([3.820, 3.934]) / .001).astype(int)
    m1 = ids.index("M1")
    if (not np.all(data["weight_target"][start:end, m1] == 0)
            or not np.all(data["contact"][start:end, m1] == "partial")
            or rows[0]["samples"] != 114):
        raise ValueError("M1 mechanism window does not match reference")
    np.testing.assert_allclose(rows[0]["T_mix_delta_impulse_Ns"], .1278957362726, atol=1e-12)
    snapshots = []
    for rotor, instant in (("M1", 3.820), ("M1", 3.907), ("M1", 3.976),
                           ("M2", 4.785), ("M4", 4.328)):
        i, j = int(round(instant / .001)), ids.index(rotor)
        snapshots.append(dict(rotor=rotor, sample=i, time_s=float(time[i]),
                              **{key: data[key][i, j].tolist() for key in (
                                  "rpm", "contact", "disk_min_clearance_m", "disk_max_clearance_m",
                                  "disk_wet_fraction", "height_local_m", "weight_target",
                                  "weight_used", "T_mix_delta", "Q_mix_delta")}))
    np.testing.assert_allclose(snapshots[2]["T_mix_delta"], 6.73361555835, atol=1e-10)
    for j, rotor in enumerate(ids):
        window("common", rotor, 3.7, 5.0)
        zero = data["weight_target"][:-1, j] == 0
        positive = weights[:-1, j] > 0
        for label in np.unique(data["contact"][:-1, j]):
            contact = data["contact"][:-1, j] == label
            window(str(label), rotor, 3.7, 5.0, mask=contact)
            for index, channel in enumerate(("T", "Q")):
                window(f"{label}_zero_{channel}_target_positive_weight", rotor, 3.7, 5.0,
                       mask=contact & zero[:, index] & positive[:, index])
    for surface in ("background", "local"):
        for event in detect_crossings(time, data[f"height_{surface}_m"], ids):
            window("crossing", event.rotor_id, max(float(time[0]), event.time_s - .1),
                   min(float(time[-1]), event.time_s + .1), surface, event.direction, event.time_s)
    output.mkdir(parents=True)
    np.savez_compressed(output / "samples.npz", rotor_ids=np.asarray(ids), **data)
    with (output / "windows.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "audit.json").write_text(json.dumps({
        "source": frozen["archive"], "frozen_manifest_sha256": sha256(frozen_path),
        "window_integration": "native left hold clipped to interval overlap; windows may overlap",
        "step_differences": "row k spans sample k to k+1",
        "contact_source": "local disk quadrature extrema; archived soft fraction with 5 mm half-band",
        "snapshots": snapshots, "mechanism": rows[0],
    }, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(Path.cwd(), args.frozen_manifest, args.output)


if __name__ == "__main__":
    main()
