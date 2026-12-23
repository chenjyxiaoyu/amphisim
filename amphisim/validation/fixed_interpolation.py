"""Compare interpolation on the immutable theoretical static table."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from amphisim.validation.paired_trials import write


HASH = "fc9a5a57792db085c43bb0f4e90623863776e69a89e90dd8e8171579ca053d1e"
METHODS = ("linear_rpm_v1", "linear_rpm_squared_v1", "pchip_offline")
COLUMNS = ("thrust_air_N", "torque_air_Nm", "thrust_water_N", "torque_water_Nm")


def curve(method, rpm, values):
    if method == METHODS[2]:
        return PchipInterpolator(rpm, values, extrapolate=False)
    if method == METHODS[1]:
        return lambda n: np.interp(np.square(n), np.square(rpm), values)
    return lambda n: np.interp(n, rpm, values)


def run(root, output):
    data = (root / "configs/calibrations/static_reference_v1.json").read_bytes()
    if sha256(data).hexdigest() != HASH:
        raise ValueError("fixed table digest mismatch")
    source = json.loads(data)
    rpm = np.array(source["rpm_grid"])
    np.testing.assert_array_equal(rpm, np.arange(401) * 100)
    report = dict(source_sha256=HASH, evidence="BEMT theory; leave-one-out is internal validation",
                  workpoint={}, errors={})
    rows = []
    probes = (rpm[:-1, None] + np.diff(rpm)[:, None] * [.25, .5, .75]).ravel()
    for method in METHODS:
        report["errors"][method] = {}
        for col in COLUMNS:
            vals = np.array(source[col])
            assert np.isfinite(vals).all() and vals[0] == 0 and (np.diff(vals) >= 0).all()
            fn = curve(method, rpm, vals)
            np.testing.assert_allclose(fn(rpm), vals, atol=1e-10, rtol=0)
            if method == METHODS[2]:
                roots = fn.derivative().roots(extrapolate=False)
                query = np.r_[probes, roots[np.isfinite(roots)]]
            else:
                query = probes
            lower = np.clip(np.searchsorted(rpm, query, side="right") - 1, 0, len(rpm)-2)
            assert np.all(fn(query) >= vals[lower] - 1e-10)
            assert np.all(fn(query) <= vals[lower+1] + 1e-10)
            if col.startswith("thrust"):
                assert np.all(np.diff(vals) > 0)
                for n, target, i in zip(probes, fn(probes), np.repeat(np.arange(len(rpm)-1), 3), strict=True):
                    inverse = brentq(lambda x: fn(x) - target, rpm[i], rpm[i+1])
                    assert abs(inverse-n) <= 1e-6 and abs(fn(inverse)-target) <= 1e-9
            errors = []
            for i in range(1, len(rpm)-1):
                take = np.arange(len(rpm)) != i
                prediction = float(curve(method, rpm[take], vals[take])(rpm[i]))
                errors.append(prediction - vals[i])
                rows.append((method, col, rpm[i], vals[i], prediction, errors[-1],
                             None if vals[i] <= 1e-12 else errors[-1]/vals[i]))
            report["errors"][method][col] = groups(rpm[1:-1], errors)
        thrust, torque = (curve(method, rpm, source[col]) for col in COLUMNS[2:])
        n = 119.88777823023764
        inverse = brentq(lambda x: thrust(x)-.514849125, 100, 200)
        report["workpoint"][method] = dict(rpm=n, T_N=float(thrust(n)), Q_Nm=float(torque(n)),
                                           inverse_rpm=inverse, inverse_Q_Nm=float(torque(inverse)))
    errors = report["errors"]
    first, second = (errors[method] for method in METHODS[:2])
    low_improves = all(second[col]["low"][stat] < first[col]["low"][stat]
                       for col in COLUMNS[2:] for stat in ("median_abs", "max_abs"))
    report["recommendation"] = METHODS[1] if low_improves else METHODS[0]
    report["regressions"] = [
        dict(column=col, region=region, metric=metric, peak_rpm=second[col][region]["max_rpm"],
             degraded_holdout_intervals_rpm=degraded_intervals(rows,col,region))
        for col in COLUMNS for region in ("low", "rest") for metric in ("p95_abs", "max_abs")
        if second[col][region][metric] > first[col][region][metric]
    ]
    output.mkdir(parents=True)
    with (output / "leave_one_out.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("method", "column", "rpm", "reference", "prediction", "error", "relative_error"))
        writer.writerows(rows)
    write(output / "report.json", report)


def degraded_intervals(rows, column, region):
    selected = {
        method: {row[2]: abs(row[5]) for row in rows
                 if row[0] == method and row[1] == column and (row[2] <= 500) == (region == "low")}
        for method in METHODS[:2]
    }
    return [[n-100,n+100] for n,error in selected[METHODS[1]].items()
            if error > selected[METHODS[0]][n]]


def groups(rpm, errors):
    values = np.asarray(errors)
    result = {}
    for key, mask in (("low", rpm <= 500), ("rest", rpm > 500), ("all", rpm >= 0)):
        signed = values[mask]
        absolute = abs(signed)
        result[key] = dict(median_signed=np.median(signed), median_abs=np.median(absolute),
                           p95_abs=np.quantile(absolute, .95), max_abs=absolute.max(),
                           max_rpm=rpm[mask][np.argmax(absolute)])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
