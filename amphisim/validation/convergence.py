"""One-factor time and space refinements of the frozen full-spectrum crossing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.environment.wake_grid import WakeGrid
from amphisim.propeller.disk import DiskGrid
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.simulation.run import simulate


def impulse(t, values, center, half_width=.1):
    lo, hi = center - half_width, center + half_width
    if lo < t[0] or hi > t[-1]:
        return None
    inside = (lo < t) & (t < hi)
    times = np.r_[lo, t[inside], hi]
    return float(np.trapz(np.interp(times, t, values), times))


def event_rows(report):
    return {(rotor, surface, event["direction"], event["occurrence"]): event["time_s"]
            for surface, rotors in report["crossings"].items()
            for rotor, events in rotors.items() for event in events}


def metrics(history, acceptance, ids, direction):
    t = history["t"]
    pos = history["position_world_m"]
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2*np.sum(history["quaternion_wxyz"][:, 1:3]**2, axis=1), -1, 1)))
    events = event_rows(acceptance)
    impulses = {}
    for i, rotor in enumerate(ids):
        center = events.get((rotor, "local", direction, 1))
        for key in ("T", "Q"):
            impulses[f"{rotor}.{key}"] = None if center is None else impulse(t, history[key][:, i], center)
    near_tangencies = []
    for surface in ("local","background"):
        height = history[f"height_{surface}_m"]
        for i, rotor in enumerate(ids):
            h = height[:, i]
            hairpin = ((h[:-2]*h[2:] > 0) & (h[1:-1]*h[:-2] >= 0)
                       & (abs(h[1:-1]) < .001) & (abs(h[1:-1]) <= abs(h[:-2]))
                       & (abs(h[1:-1]) < abs(h[2:])))
            for k in np.flatnonzero(hairpin) + 1:
                near_tangencies.append(dict(rotor=rotor,surface=surface,time_s=t[k],clearance_m=h[k]))
    for (rotor,surface,sign,n), center in events.items():
        for channel in ("T","Q"):
            impulses[f"{rotor}.{surface}.{sign}.{n}.{channel}"] = impulse(
                t,history[channel][:,ids.index(rotor)],center)
    v = history["velocity_world_mps"][:, 2]
    interval_velocity = v[:-1] - v[:-1].mean()
    spectral_power = abs(np.fft.rfft(interval_velocity) / len(interval_velocity))**2
    spectral_power[1:len(spectral_power)-(len(interval_velocity)%2 == 0)] *= 2
    frequency = np.fft.rfftfreq(len(interval_velocity),t[1]-t[0])
    bands = {name: float(spectral_power[mask].sum()) for name, mask in
             (("below_1Hz",frequency<1),("1_to_5Hz",(frequency>=1)&(frequency<5)),("above_5Hz",frequency>=5))}
    ticks = np.flatnonzero(history["control_updated"])
    saturation = np.any(history["command_limited"][ticks],axis=1)
    held_s = np.diff(np.r_[t[ticks],t[-1]])
    return {"position_m": pos[-1], "quaternion_wxyz": history["quaternion_wxyz"][-1],
            "minimum_vertical_velocity_mps": float(v.min()), "peak_tilt_deg": float(tilt.max()),
            "near_tangencies": near_tangencies, "peak_tilt_time_s": t[tilt.argmax()], "crossings": acceptance["crossings"], "impulses": impulses,
            "peaks": {key: dict(zip(ids, np.max(np.abs(history[key]), axis=0))) for key in ("T", "Q", "I")},
            "peak_times_s": {key: dict(zip(ids, t[np.argmax(np.abs(history[key]), axis=0)])) for key in ("T","Q","I")},
            "saturated_s": float(held_s[saturation].sum()),
            "vertical_velocity_spectral_power_m2ps2":bands,
            "bus_residual_V": float(np.max(abs(history["bus_residual_V"]))),
            "solve_residual": float(np.max(abs(history["solve_residual"])))}


def compare(coarse, fine):
    if "metrics" not in coarse or "metrics" not in fine:
        return {"status":"incomplete", "investigate":["incomplete_run"]}
    a, b = coarse["metrics"], fine["metrics"]
    ea, eb = event_rows(a), event_rows(b)
    investigate = []
    def check(name, delta, threshold):
        if abs(delta) > threshold:
            investigate.append(name)
        return delta
    pos = check("position", np.linalg.norm(np.subtract(a["position_m"], b["position_m"])), .005)
    tilt = check("tilt", a["peak_tilt_deg"] - b["peak_tilt_deg"], .5)
    events = [{"key":key, "difference_s":check(str(key),ea[key]-eb[key],.002)} for key in sorted(ea.keys() & eb.keys())]
    unmatched = [{"key":key, "side":"coarse" if key in ea else "fine"} for key in sorted(ea.keys() ^ eb.keys())]
    if unmatched:
        investigate.append("unpaired_events")
    differences = {}
    for field, fraction in (("impulses",.02), ("peaks",.05)):
        def flatten(mapping):
            for key, value in mapping.items():
                if isinstance(value, dict):
                    for rotor, measurement in value.items():
                        yield key+"."+rotor, measurement
                else:
                    yield key, value
        left, right = dict(flatten(a[field])), dict(flatten(b[field]))
        differences[field] = {}
        for key in sorted(left.keys() | right.keys()):
            val, ref = left.get(key), right.get(key)
            if val is None or ref is None:
                differences[field][key] = None
                investigate.append(field+"."+key+".missing")
            else:
                absolute_floor = 1e-6 if "Q" in key.split(".") else 1e-4
                differences[field][key] = check(field+"."+key, val-ref,max(absolute_floor, fraction*abs(ref)))
    qa, qb = (np.asarray(x["quaternion_wxyz"]) for x in (a,b))
    rotation_difference = np.rad2deg(2*np.arccos(np.clip(abs(qa@qb)/(np.linalg.norm(qa)*np.linalg.norm(qb)),0,1)))
    return {"terminal_rotation_distance_deg":rotation_difference, "position_distance_m":pos, "tilt_difference_deg":tilt, "paired":events, "unpaired":unmatched,
            **differences, "investigate":investigate}


def prepare_case(inputs, dt, wake, grid_scale=1, disk_scale=1):
    config = ScenarioResolver(inputs).resolve("spectrum_coupled_exit", {"dt":dt},
        {"timing":{"control_period_s":.002}, "model_versions":{"wake_period_s":wake}})
    model = prepare(config, inputs)
    wet = model.wet_step
    water = wet.water
    prop = model.propeller_map.params
    radius = prop.D/2
    grid = water.grid
    if grid_scale != 1:
        half_cells = round(grid.half_cells * grid_scale)
        spacing = grid.dx * grid.half_cells / half_cells
        grid = WakeGrid.from_spacing(spacing, half_cells, grid.speed)
    rings, sectors = round(wet.grid.rings*disk_scale), round(wet.grid.sectors*disk_scale)
    disk = wet.grid if disk_scale == 1 else DiskGrid.build(model.shaft_layout.axis_B, radius, prop.hubR,
                                                           rings=rings, sectors=sectors)
    if grid_scale != 1 or disk_scale != 1:
        digest = sha256(f"{model.model_digest}:{grid.dx}:{rings}:{sectors}".encode()).hexdigest()
        model = replace(model, wet_step=replace(wet, grid=disk, water=replace(water, grid=grid)),
                        model_digest=digest)
    settings = {"dt_s":dt, "wake_period_s":model.clock.wake_stride*dt,
                "control_period_s":model.clock.control_period_s, "grid_dx_m":grid.dx,
                "grid_cells":len(grid.axis), "grid_half_width_m":grid.dx*grid.half_cells, "rings":rings, "sectors":sectors, "model_digest":model.model_digest,
                "tables":model.manifest()["propulsion_sides"], "waves":water.spectrum_snapshot()}
    return model, settings


def run_case(inputs, dt, wake, grid_scale, disk_scale):
    model, settings = prepare_case(inputs, dt, wake, grid_scale, disk_scale)
    start = perf_counter()
    result = simulate(model)
    report = {"settings":settings,"status":result.status,"elapsed_s":perf_counter()-start,
              "rss_bytes":result.report.peak_rss_bytes,"failure":None if result.report.failure is None else asdict(result.report.failure)}
    if result.status == "complete":
        report["metrics"] = metrics(result.history.arrays, result.report.acceptance, model.geometry.rotor_ids, "exit")
        report["checks"] = result.report.acceptance["checks"]
    return json_ready(report)


def study(inputs, output, workers=1):
    output.mkdir(parents=True, exist_ok=False)
    cache = {}
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
        def submit(dt=.001, wake=.01, grid_scale=1, disk_scale=1):
            key = (dt,wake,grid_scale,disk_scale)
            if key not in cache:
                cache[key] = pool.submit(run_case,inputs,*key)
            return key

        def case(**options):
            key = submit(**options)
            report = cache[key].result()
            path = output / ("case-"+"-".join(map(str,key))+".json")
            if not path.exists():
                path.write_text(json.dumps(report,allow_nan=False))
                print(path.name,report["status"],flush=True)
            return report
        return _compare_levels(submit, case, output)


def _compare_levels(submit, case, output):
    results = {}
    studies = (("dt",[.002,.001,.0005],.00025), ("wake",[.01,.005,.001],None),
               ("grid_scale",[1,1.5,2],2.5), ("disk_scale",[1,1.5,2],2.5))
    for key, levels, _ in studies:
        for level in levels:
            submit(**{key:level})
    for key, levels, finer in studies:
        cases = [case(**{key:x}) for x in levels]
        trend = [compare(a,b) for a,b in zip(cases,cases[1:])]
        if trend[-1]["investigate"] and finer is not None:
            trend.append(compare(cases[-1],case(**{key:finer})))
            levels = levels+[finer]
        results[key] = {"levels":levels,"comparisons":trend,
                        "unresolved":trend[-1]["investigate"],
                        "refinement_limit":"physical step fixes minimum wake period" if key=="wake" else None}
        (output/"convergence.json").write_text(json.dumps(json_ready(results),indent=2,allow_nan=False))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    study(args.inputs,args.output_dir,args.workers)
