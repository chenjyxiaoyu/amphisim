"""Reproduce prescribed wake and rotor comparisons and compare completed wave archives."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import tau
from pathlib import Path
import platform

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.types import BodyState
from amphisim.environment.wake_grid import WakeGrid
from amphisim.hydrodynamics.hull_film import RetainedWater
from amphisim.results.reader import open_archive
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step


DT = .001
PAIRS = (
    ("still_exit", "spectrum_exit"), ("spectrum_exit", "dynamic_wake_exit"),
    ("dynamic_wake_exit", "dynamic_wake_5ms"), ("dynamic_wake_exit", "dynamic_wake_10ms"),
    ("dynamic_wake_exit", "distributed_wave_exit"), ("distributed_wave_exit", "sectional_exit"),
    ("distributed_wave_exit", "hull_film_exit"), ("dynamic_wake_exit", "coupled_exit"),
    ("coupled_exit", "blade_film_exit"),
)


def wake_fixture(output):
    """Sample fixed and moving world paths through a forced grid translation."""
    results = {}
    frames = {}
    arm, radius, gravity = .19, .0889, 9.80665
    film = RetainedWater(np.array([.1, .1]), .001, .25, 998., gravity)
    for stride in (1, 5, 10):
        grid = WakeGrid.build(radius, arm, gravity)
        frame = grid.initialize([0., 0.])
        shifts = np.array([[-.09, -.09], [.09, -.09], [-.09, .09], [.09, .09]])
        last_fraction, mass = None, None
        rows = []
        saved = {name: [] for name in ("step", "center_m", "eta_m", "rate_mps")}
        for k in range(601):
            t = k*DT
            center = np.array([.5*t, 0.])
            positions = np.array([[.08, .015, -.035 + .15*t], [.04 + .12*t, -.013, -.035 + .15*t]])
            v_xy = np.array([[0., 0.], [.12, 0.]])
            eta, slope, rate = grid.sample(frame, positions, (k-frame.step)*DT)
            path_rate = .15 - rate - (slope*v_xy).sum(axis=1)
            u = np.clip((eta - positions[:, 2])/.04, -1, 1)
            f = (1+u)**2*(2-u)/4
            mass, pickup, _ = film.evaluate(f, last_fraction, mass, path_rate, DT, ("fixed_xy", "moving_xy"),
                                             np.zeros((2, 3)), np.eye(3))
            impulse = pickup * np.maximum(0, path_rate)
            rows.append(np.column_stack((eta, slope, path_rate, impulse)))
            last_fraction = f
            if k % 50 == 0:
                for name in saved:
                    saved[name].append(getattr(frame, name))
            if k < 600:
                head = (.018 + .004*np.sin(32*t)) * np.array([1., .8, 1.1, .9])
                frame = grid.advance(frame, next_step=k+1, stride=stride, dt_s=DT, center=center,
                                     hubs=center + shifts, width=np.full(4, .093), head=head)
        rows = np.asarray(rows)
        frames.update({f"stride_{stride}_{name}": values for name, values in saved.items()})
        frames[f"stride_{stride}_probes"] = rows
        if stride == 1:
            reference = rows
        result = {"world_paths": ["fixed_xy", "moving_xy"], "columns": ["eta", "slope_x", "slope_y",
                  "clearance_rate", "pickup_impulse"], "max_abs_vs_1ms": abs(rows-reference).max(axis=0).tolist(),
                  "pickup_impulse_Ns": rows[:, :, 4].sum(axis=0).tolist(),
                  "peak_pickup_force_N": (rows[:, :, 4].max(axis=0)/DT).tolist(),
                  "peak_clearance_rate_mps": abs(rows[:, :, 3]).max(axis=0).tolist(),
                  "peak_surface_elevation_m": abs(rows[:, :, 0]).max(axis=0).tolist(),
                  "dx_m": grid.dx, "sampling": "causal_world_linear_extrapolation_v1"}
        results[stride] = result
    np.savez_compressed(output / "wake-frames.npz", **frames)
    for stride in (5, 10):
        for signal in ("pickup_impulse_Ns", "peak_pickup_force_N"):
            baseline = np.asarray(results[1][signal])
            results[stride][signal + "_relative_difference"] = (
                abs(np.asarray(results[stride][signal]) - baseline) / baseline).tolist()
    return results


def _prescribed(root, overrides, *, scenario="coupled_exit", rpm=1900.):
    provenance = ScenarioResolver(root).resolve(scenario, overrides=overrides)
    model = prepare(provenance, root, fixed_duty=True)
    state, _ = initialize(model)
    heights = np.r_[np.full(55, -.19), np.linspace(-.19, .035, 150), np.linspace(.035, -.09, 50)]
    ws, rows = Workspace(), []
    for i, z in enumerate(heights):
        velocity_z = 0 if i == 0 else (z-heights[i-1])/DT
        speed = np.full(4, rpm*tau/60)
        state = replace(state, body=BodyState([.00013*i, 0., z], [.13, 0., velocity_z],
                                              [1., 0., 0., 0.], [0., 0., 0.]), shaft_speed_radps=speed)
        view, state = step(model, state, None, ws, advance=True)
        data = view.wet_diagnostics.water
        rows.append(dict(
            thrust=view.propeller.T_N, torque=view.propeller.Q_Nm,
            shaft_acceleration=(view.electrical.shaft.omega_next_radps-speed)/DT,
            film_mass=data.film.mass_kg, used=view.propeller.used, target=view.propeller.target,
            next_weight=view.propeller.next_weight, detection=data.detection, local=data.local,
            vortex=view.current.medium.vortex_depth, next_vortex=state.medium.vortex_depth,
            head=data.head, wake_frame=-1 if state.medium.frame is None else state.medium.frame.step,
            carried_mass=data.next_medium.carried, pickup_mass=data.pickup,
        ))
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}, model.manifest()


def rotor_fixture(root, output):
    arrays, plans, traces = {}, {}, {}
    for bits in product((0, 1), repeat=3):
        name = "".join(map(str, bits))
        near, inertia, torque = bits
        trace, manifest = _prescribed(root, {
            "near_water_model": "bai025" if near else "off",
            "blade_film_inertia": bool(inertia), "blade_film_torque": bool(torque),
        })
        plans[name], traces[name] = manifest, trace
        arrays.update({f"blade_{name}_{k}": v for k, v in trace.items()})
    interactions = {}
    for channel in ("thrust", "torque", "shaft_acceleration", "film_mass"):
        base, n, i, q = (traces[key][channel] for key in ("000", "100", "010", "001"))
        nq = traces["101"][channel] - n - q + base
        ni = traces["110"][channel] - n - i + base
        iq = traces["011"][channel] - i - q + base
        interactions[channel] = {"near_x_torque": abs(nq).max(axis=0).tolist(),
                                 "near_x_inertia": abs(ni).max(axis=0).tolist(),
                                 "inertia_x_torque": abs(iq).max(axis=0).tolist()}
    coupled, coupled_plans = {}, {}
    for wake, vortex, memory in product((0, 1), repeat=3):
        name = f"{wake}{vortex}{memory}"
        trace, manifest = _prescribed(root, {"wake_model": "dynamic" if wake else "off",
                                            "rotor_vortex": bool(vortex), "rotor_memory_scale": float(memory)},
                                      rpm=450.)
        coupled[name], coupled_plans[name] = trace, manifest
        arrays.update({f"coupled_{name}_{k}": v for k, v in trace.items()})
    effect = coupled["111"]["thrust"] - coupled["101"]["thrust"] - coupled["011"]["thrust"] + coupled["001"]["thrust"]
    change = np.max(abs(np.diff(coupled["111"]["thrust"], axis=0)), axis=1)
    peaks = np.flatnonzero((change[1:-1] > change[:-2]) & (change[1:-1] >= change[2:])
                           & (change[1:-1] >= .1*change.max()))
    index = int(peaks[0] + 2) if len(peaks) else int(change.argmax() + 1)
    trace = coupled["111"]
    window = {channel: values[index-1:index+2].tolist() for channel, values in trace.items()}
    np.savez_compressed(output / "prescribed-loads.npz", **arrays)
    return {"blade_switches": plans, "coupled_switches": coupled_plans, "blade_interactions_per_rotor": interactions,
            "wake_x_vortex_thrust_N": abs(effect).max(axis=0).tolist(),
            "first_coupled_spike_step": index, "coupled_spike_window": window}


def compare(base, root):
    entries = {}
    for name in sorted({n for pair in PAIRS for n in pair}):
        path = base / name if name != "still_exit" else root / "runs/static-baseline-21-24/still_exit"
        if path.is_dir():
            entries[name] = open_archive(path)
    pairs = {}
    for a, b in PAIRS:
        if a not in entries or b not in entries:
            continue
        left, right = entries[a].history, entries[b].history
        result = {}
        for field in ("position_world_m", "force_world_N", "torque_body_Nm", "T", "Q", "height_local_m"):
            difference = right[field] - left[field]
            axes = tuple(range(1, difference.ndim))
            first = np.flatnonzero(np.any(abs(difference)>1e-12, axis=axes))
            result[field] = {"first_step_above_1e-12": int(first[0]) if len(first) else None,
                             "max_abs": float(abs(difference).max()), "terminal_abs": float(abs(difference[-1]).max())}
        pairs[f"{a} -> {b}"] = result
    return {"first_differences": pairs, "assessments": {name: item.assessment for name, item in entries.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive-root", type=Path)
    opts = parser.parse_args()
    opts.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    report = {"dt_s": DT, "python": platform.python_version(), "numpy": np.__version__,
              "wake": wake_fixture(opts.output), "rotor": rotor_fixture(root, opts.output)}
    if opts.archive_root is not None:
        report.update(compare(opts.archive_root, root))
    (opts.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
