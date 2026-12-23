"""Offline bounded station diagnosis. No blade, loss or polar changes."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from amphisim.calibration.build_tables import MEDIA, TABLE_ID, fingerprint, specification
from amphisim.calibration.rebuild import solve_nodes
from amphisim.calibration.station_audit import balances, geometry


def scan(spec, medium, rpm, station):
    blade = geometry(spec)
    if not (0 <= station < len(blade.r) and rpm > 0 and np.isfinite(rpm)):
        raise ValueError("expected positive rpm and valid zero-based station")
    speed = rpm*np.pi/30*blade.r[station]
    lo = 1e-4*blade.radius/blade.r[station]
    x, y = np.linspace(lo, 1., 1025), np.linspace(0., .5, 513)

    def residual(z):
        return np.array(balances(spec, blade, medium, rpm, station, *z))

    rt, rq = residual((x[None, :], y[:, None]))
    defect = abs(rt)+abs(rq)
    j, i = np.unravel_index(defect.argmin(), defect.shape)
    rows, cols = np.nonzero(rt[:, :-1]*rt[:, 1:] <= 0)
    start, end = rt[rows, cols], rt[rows, cols+1]
    fraction = np.divide(start, start-end, out=np.zeros_like(start), where=start!=end)
    roots = x[cols]+fraction*np.diff(x)[cols]
    torque = rq[rows, cols]+fraction*(rq[rows, cols+1]-rq[rows, cols])
    missing = np.setdiff1d(np.arange(len(y)), rows)
    local = least_squares(residual, [x[i], y[j]], bounds=([lo, 0.], [1., .5]),
                          xtol=1e-13, ftol=1e-13, gtol=1e-13)
    _, original, induced = solve_nodes(spec, [rpm], audit=False)
    idx = (MEDIA.index(medium), 0, station)
    z = induced[idx]/speed
    check = residual(z)
    delta = float(np.max(abs(check-original[idx])))
    # Re-evaluate clipped differences with the true distance on each axis.
    def jacobian(step):
        columns = []
        for direction in np.eye(2):
            left = np.maximum(z-step*direction, [lo, 0.])
            right = np.minimum(z+step*direction, [1., .5])
            columns.append((residual(right)-residual(left))/np.linalg.norm(right-left))
        return np.column_stack(columns)

    step = max(.001, 1e-9/speed)
    tolerance = spec["tolerance"]
    converged = sum(abs(check)) < tolerance
    if delta > 1e-12:
        classification = "undetermined"
    elif converged:
        classification = "converged"
    elif sum(abs(local.fun)) < tolerance or defect[j,i] < tolerance:
        classification = "solver_miss"
    elif np.isclose(z[1], .5) and np.isclose(local.x[1], .5):
        classification = "constraint_suspected"
    else:
        classification = "undetermined"
    report = dict(id=TABLE_ID, medium=medium, rpm=rpm, station_zero_based=station,
                  r_m=blade.r[station], local_speed_mps=speed,
                  bounds_mps=[[lo*speed,speed],[0.,.5*speed]], induced_mps=induced[idx].tolist(),
                  stop="tolerance" if converged else "iteration_limit",
                  solver_residual=original[idx].tolist(), independent=check.tolist(),
                  max_recheck_delta=delta, classification=classification,
                  grid_min_l1=defect[j,i], grid_min_xy=[x[i], y[j]],
                  local_min_l2=float(np.linalg.norm(local.fun)), local_xy=local.x.tolist(),
                  local_residual=local.fun.tolist(), local_success=bool(local.success),
                  no_thrust_root_rows=missing.tolist(),
                  min_abs_rq_on_rt_zero=float(abs(torque).min()) if rows.size else None,
                  jacobian_xy=jacobian(step).tolist(), half_step_xy=jacobian(step/2).tolist())
    return report, dict(x=x, y=y, rt=rt, rq=rq, thrust_root_x=roots, root_rows=rows,
                        torque_on_root=torque, missing=missing)


def diagnose(inputs, output, cases):
    prop = json.loads((inputs/"configs/propulsion/drive_7in.json").read_text())["propeller"]
    env = json.loads((inputs/"configs/environments/still_water.json").read_text())
    spec = specification(prop, env)
    output.mkdir(parents=True)
    blade = asdict(geometry(spec))
    np.savez(output/"geometry.npz", **blade)
    report = dict(spec=spec, spec_sha256=fingerprint(spec), cases=[])
    for medium, rpm, station in cases:
        row, field = scan(spec, medium, rpm, station)
        row["field"] = f"{medium}-{rpm:g}-{station}.npz"
        np.savez_compressed(output/row["field"], **field)
        report["cases"].append(row)
        print(row["field"], row["classification"], row["local_residual"], flush=True)
    (output/"scan.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--medium", choices=MEDIA)
    parser.add_argument("--rpm", type=float)
    parser.add_argument("--station", type=int)
    args = parser.parse_args()
    cases = product([args.medium] if args.medium else MEDIA,
                    [args.rpm] if args.rpm is not None else [100.,120.,200.],
                    [args.station] if args.station is not None else [0,1])
    diagnose(args.inputs, args.output, cases)
