"""Pre-register and execute fixed-controller trials on the existing BEMT table."""

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.types import BodyState
from amphisim.motor import advance
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.prescribed import evaluate_prescribed
from amphisim.simulation.run import simulate
from amphisim.validation.benchmarks import _freeze_inputs, _digest
from amphisim.validation.convergence import impulse, metrics
from amphisim.validation.native import FIELDS, verify_inputs
from amphisim.validation.load_matrix import trajectory
from amphisim.validation.paired_trials import FACTORS, differences, write
from amphisim.validation.resampling import replay

WAVE = "spectrum_coupled_exit"
SCENES = ("hover", "still_exit", "still_entry")
PROFILES = ("historical", "basic", "nominal", "uncertainty")
WAVE_CASES = ("direction", "height", "phase")
JOINTS = {
    "low_supply": ("open_circuit_voltage_V-0.9", "esc_gain-0.9"),
    "heavy_shaft": ("shaft_inertia_kg_m2-1.3", "torque_water_Nm-1.1"),
    "heavy_hull": ("hydro_drag_scale-1.2", "added_mass_scale-1.2"),
}
COMMON = (3.7, 4.8)


def design():
    plans = {name: {"category": name, "profile": name} for name in PROFILES[:-1]}
    plans["unity"] = {"category": "control", "request": {"factor": "thrust_water_N", "multiplier": 1}}
    factors = {**FACTORS, "shaft_inertia_kg_m2": (.7, 1.3), "battery_resistance_ohm": (.7, 1.3),
               "hydro_drag_scale": (.8, 1.2), "added_mass_scale": (.8, 1.2)}
    for factor, levels in factors.items():
        for value in levels:
            key = f"{factor}-{value:g}"
            if factor in ("hydro_drag_scale", "added_mass_scale"):
                plans[key] = {"category": "hull", "overrides": {factor: value}}
            else:
                category = "table" if factor.startswith(("thrust_", "torque_")) else "drive"
                plans[key] = {"category": category, "request": {"factor": factor, "multiplier": value}}
    plans.update({
        "m2_gain": {"category": "mismatch", "request": {"factor": "esc_gain", "multiplier": .9, "rotor_id": "M2"}},
        "squared": {"category": "interpolation", "options": {"plant_interpolation": "linear_rpm_squared_v1"}},
        "depth_law": {"category": "transition", "alternate_depth": True},
        "radial": {"category": "transition", "options": {"disk_weighting": "radial"}},
    })
    for name, (left, right) in JOINTS.items():
        pair = (plans[left], plans[right])
        item = {"category": "joint"}
        if "request" in pair[0]:
            item["request"] = {"components": [side["request"] for side in pair]}
        else:
            item["overrides"] = {key: val for side in pair for key, val in side["overrides"].items()}
        plans[name] = item
    return plans


def trial_settings(scene, item, dt, *, environment=None):
    profile = item.get("profile", "uncertainty")
    patch = {"timing": {"dt_s": dt, "control_period_s": .001},
             "recording": {"level": "full", "plots": False}}
    options = dict(item.get("options", {}))
    if scene == WAVE:
        patch["model_versions"] = {"wake_period_s": .001}
    if environment:
        patch["environment"] = environment
    if scene != "hover":
        if profile != "historical":
            patch["near_water_model"] = "off"
        if profile == "basic":
            options["disk_weighting"] = "area"
            patch.update(hull_film_model="off", blade_film_inertia=False, blade_film_torque=False,
                         rotor_transition_model="quasisteady", transition={"cavitation": "off"})
        patch.update(item.get("overrides", {}))
        if item.get("alternate_depth"):
            patch["transition"] = {"depth_law": "edge" if scene == WAVE else "linear"}
    elif "disk_weighting" in options or item.get("overrides") or item.get("alternate_depth"):
        raise ValueError("water load option unavailable in pure air")
    return patch, options


def prepare_trial(inputs, scene, item, dt, environment=None):
    patch, options = trial_settings(scene, item, dt, environment=environment)
    config = ScenarioResolver(inputs).resolve(scene, overrides=patch)
    return prepare(config, inputs, plant_trial=item.get("request"), **options)


def install_wave_inputs(inputs):
    """Change one property of the original explicit 48 components per wave arm."""
    original = json.loads((inputs / "data/spectrum_48_seed15.json").read_text())
    path = inputs / "configs/environments/finite_depth_spectrum.json"
    environment = json.loads(path.read_text())
    files = {}
    for case in WAVE_CASES:
        fixed = {k: original[k] for k in ("omega_radps", "amplitude_m", "phase_rad", "wavevector_radpm")}
        if "wavevector_layout" in original:
            fixed["wavevector_layout"] = original["wavevector_layout"]
        if case == "phase":
            fixed["phase_rad"] = np.random.default_rng(16).uniform(0, 2*np.pi, len(fixed["phase_rad"])).tolist()
        elif case == "height":
            fixed["amplitude_m"] = (1.2 * np.asarray(fixed["amplitude_m"])).tolist()
        else:
            angle = np.deg2rad(15)
            rotation = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            vectors = np.asarray(fixed["wavevector_radpm"])
            fixed["wavevector_radpm"] = (rotation @ vectors if fixed.get("wavevector_layout") == "2xn"
                                         else vectors @ np.asarray(rotation).T).tolist()
        name = f"uncertainty_{case}"
        target = path.with_name(name + ".json")
        write(target, dict(environment, id=name, water_surface=dict(environment["water_surface"], components=fixed)))
        files[target.relative_to(inputs).as_posix()] = _digest(target)
    return files


def describe(history, report, manifest, ids):
    t = history["t"]
    scenario = manifest["scenario"]
    if scenario["crossing"] == "hover":
        q = history["quaternion_wxyz"]
        tilt = np.rad2deg(np.arccos(np.clip(1-2*np.sum(q[:, 1:3]**2, axis=1), -1, 1)))
        result = dict(position_m=history["position_world_m"][-1], peak_tilt_deg=tilt.max(),
                      peaks={key: dict(zip(ids, np.max(np.abs(history[key]), axis=0))) for key in ("T","Q","I")},
                      impulses={})
    else:
        result = metrics(history, report, ids, scenario["crossing"])
    values = {"final_height_error_m": abs(result["position_m"][2] - scenario["reference"]["target_z_m"]),
              "peak_tilt_deg": result["peak_tilt_deg"], "minimum_bus_V": history["bus"].min()}
    sampling = {}
    for surface in (() if scenario["crossing"] == "hover" else ("background", "local")):
        height = history[f"height_{surface}_m"]
        sampling[surface] = replay(t, height, ids, surface)
        for j, rotor in enumerate(ids):
            events = [row for row in sampling[surface]["native"] if row["rotor_id"] == rotor]
            exits = [row["time_s"] for row in events if row["direction"] == "exit"]
            prefix = f"{rotor}.{surface}."
            values[prefix+"rewets"] = sum(row["direction"] == "entry" and any(x < row["time_s"] for x in exits)
                                         for row in events)
            values[prefix+"final_exit"] = int(bool(exits) and np.all(height[t >= t[-1]-1, j] > 0))
            values[prefix+"final_exit_s"] = exits[-1] if exits else None
    for j, rotor in enumerate(ids):
        values[f"{rotor}.limited_s"] = np.diff(t)[history["current_limited"][:-1, j]].sum()
        for field in ("T", "Q", "I"):
            values[f"{rotor}.{field}_peak"] = result["peaks"][field][rotor]
            if field != "I":
                values[f"{rotor}.{field}_common"] = impulse(t, history[field][:, j], sum(COMMON)/2, np.ptp(COMMON)/2)
    values.update({key+".event_impulse": value for key, value in result["impulses"].items()})
    domain = report.get("domains", {})
    return values, sampling, result, domain


def run_arm(inputs, output, scene, name, item, dt, environment=None, study_id=None):
    destination = output / f"{scene}-{name}"
    signature = json_ready(dict(scene=scene, item=item, dt=dt, environment=environment,
                                study_id=study_id))
    saved = destination / "trial.json"
    if saved.is_file():
        report = json.loads(saved.read_text())
        if report["status"] == "complete" and _digest(destination / "native.npz") != report.get("native_sha256"):
            raise ValueError(f"Invalid native archive at {destination}")
        if report["signature"] != signature:
            raise ValueError(f"Different trial signature at {saved}")
        return report
    destination.mkdir(exist_ok=True)
    row = dict(signature=signature, archive=destination.name, status="unavailable", passed=False)
    try:
        model = prepare_trial(inputs, scene, item, dt, environment)
    except ValueError as exc:
        row["failure"] = str(exc)
    else:
        manifest = model.manifest()
        result = simulate(model)
        report = result.report.acceptance or {"passed": False, "checks": {}, "crossings": {}}
        status = result.status
        if status != "complete" or report.get("solver_healthy") is False:
            status = "trim_failed" if result.trim is None and result.report.failure and (
                result.report.failure.error_type == "TrimError") else "numerical_failure"
        row.update(status=status, manifest=manifest, passed=report["passed"], checks=report["checks"],
                   events=report["crossings"], stability=report.get("stability"),
                   trim=None if result.trim is None else asdict(result.trim),
                   failure=None if result.report.failure is None else asdict(result.report.failure))
        if status == "complete":
            history = result.history
            values, sampling, native, domain = describe(history, report, manifest, model.geometry.rotor_ids)
            row.update(metrics=values, sampling=sampling, native=native, domains=domain)
            fields = set(FIELDS) | {"current_limited", "bus"}
            if scene != "hover":
                fields.update(key for key in history.describe()["fields"] if "domain" in key or "near_water" in key
                              or key in {"near_outside", "exit_fr_outside", "entry_depth_outside_history"})
            schema = history.describe()["fields"]
            arrays = {key: history[key] for key in sorted(fields & schema.keys())}
            row["native_fields"] = {key: schema[key] for key in arrays}
            for surface in ("background", "detection", "local"):
                if f"height_{surface}_m" in arrays:
                    key = f"eta_{surface}_m"
                    arrays[key] = arrays["rotor_position_world_m"][:, :, 2] - arrays[f"height_{surface}_m"]
                    row["native_fields"][key] = dict(unit="m", axis="sample", shape=arrays[key].shape,
                        dtype=str(arrays[key].dtype), source=f"hub height minus {surface} clearance")
            np.savez_compressed(destination / "native.npz", **arrays)
            row["native_sha256"] = _digest(destination / "native.npz")
    row = json_ready(row)
    write(saved, row)
    print(destination.name, row["status"], row["passed"], flush=True)
    return row


def pair(base, trial):
    if not all(item["status"] == "complete" for item in (base, trial)):
        return {"valid": False, "reason": "incomplete arm"}
    a, b = (item["manifest"] for item in (base, trial))
    for key in ("observations", "background_wave", "control_clock", "wake_clock"):
        if a.get(key) != b.get(key):
            return {"valid": False, "reason": f"{key} mismatch"}
    for key in ("timing", "control", "position_control", "control_mode", "reference"):
        if a.get("scenario", {}).get(key) != b.get("scenario", {}).get(key):
            return {"valid": False, "reason": f"scenario {key} mismatch"}
    if (a["propulsion_sides"]["controller"] != b["propulsion_sides"]["controller"]
            or a["controller"] != b["controller"]):
        return {"valid": False, "reason": "controller mismatch"}
    return dict(differences(base, trial), valid=True)


def select_wave(pairs, plans):
    selected = {"nominal", "historical", "basic", *JOINTS, *(name for pair in JOINTS.values() for name in pair)}
    winners = {}
    for scene, name, row in pairs:
        if not row["valid"]:
            continue
        if row["flip"] or row["run_pass_flip"] or row["stability_flip"]:
            selected.add(name)
        category = plans[name]["category"]
        if category not in ("drive", "table", "hull", "mismatch", "interpolation", "transition"):
            continue
        score = abs(row["signed_delta"]["final_height_error_m"])
        candidate = (-score, name, scene)
        winners[category] = min(winners.get(category, candidate), candidate)
    selected.update(name for _, name, _ in winners.values())
    return sorted(selected), winners


def prescribed_motion(inputs, plans):
    scene = "still_exit"
    nominal = prepare_trial(inputs, scene, plans["nominal"], .001)
    state, _ = initialize(nominal)
    time, height, speed = trajectory(nominal.propeller_map.params.D / 2, .25, -.25)
    tilt = .23
    bodies = [BodyState([0, 0, z - nominal.geometry.hub_arm_B[0, 2]], [0, 0, v],
                        [np.cos(tilt/2), np.sin(tilt/2), 0, 0], [0, 0, 0])
              for z, v in zip(height, speed, strict=True)]
    rpm = state.shaft_speed_radps * (30/np.pi)
    results = {}
    for name, item in plans.items():
        if name not in ("historical", "basic", "nominal", "unity") and item["category"] not in (
                "table", "interpolation", "transition"):
            continue
        model = prepare_trial(inputs, scene, item, .001)
        settings, options = trial_settings(scene, item, .001)
        strategy = settings.get("transition", {}).get("depth_law", "edge")
        samples, events = evaluate_prescribed(model, model.wet_step.curve, time, bodies,
            np.broadcast_to(rpm, (len(time), len(rpm))), strategy=strategy, initial_reference_rpm=rpm,
            weighting=options.get("disk_weighting", "legacy"))
        results[name] = {"T_N": [sample.loads.T_N for sample in samples],
                         "Q_Nm": [sample.loads.Q_Nm for sample in samples], "events": [asdict(event) for event in events]}
    return dict(t_s=time, height_m=height, speed_mps=speed, rpm=rpm, tilt_rad=tilt, trials=results)


def open_loop(inputs, plans):
    nominal = prepare_trial(inputs, "still_exit", plans["nominal"], .001)
    state, _ = initialize(nominal)
    history = {}
    for name, item in plans.items():
        model = prepare_trial(inputs, "still_exit", item, .001)
        shaft = state.shaft_speed_radps
        steps = []
        for wet in (True, False):
            for _ in range(50):
                load = model.propeller_map.lookup(shaft * (30/np.pi), "water" if wet else "air")
                out = advance(state.duty, shaft, load.Q_Nm, .001, model.powertrain, model.shaft_layout)
                shaft = out.shaft.omega_next_radps
                steps.append((shaft, load.T_N, load.Q_Nm, out.bus.I_A, out.bus.bus_V))
        history[name] = steps
    return {"dt_s": .001, "medium_switch_s": .05, "initial_speed_radps": state.shaft_speed_radps,
            "duty": state.duty, "sample_fields": ["end_speed_radps", "start_T_N", "start_Q_Nm", "I_A", "bus_V"],
            "trials": history}


def negative_control(output, base, trial):
    if base["status"] != "complete" or trial["status"] != "complete" or base["checks"] != trial["checks"]:
        return False
    with np.load(output / base["archive"] / "native.npz", allow_pickle=False) as nominal, np.load(
            output / trial["archive"] / "native.npz", allow_pickle=False) as variant:
        return set(nominal.files) == set(variant.files) and all(np.array_equal(nominal[key], variant[key])
                                                               for key in nominal.files)


def study(source, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".uncertainty.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another study owns this output directory") from error
        return run_stages(source, output, workers)


def run_stages(source, output, workers):
    inputs = output / "inputs"
    plan_path = output / "design.json"
    plans = design()
    package = Path(__file__).resolve().parents[1]
    code = {str(p.relative_to(package)): _digest(p) for p in sorted(package.rglob("*.py"))
            if p.parent.name != "validation" or p.name == Path(__file__).name}
    if plan_path.exists():
        registration = json.loads(plan_path.read_text())
        if registration["variants"] != plans:
            raise ValueError("registered variants changed")
        verify_inputs(inputs, registration["inputs"])
        if registration["source"] != code:
            raise ValueError("registered execution source changed; use a fresh output directory")
    else:
        digests = _freeze_inputs(source, inputs)
        digests.update(install_wave_inputs(inputs))
        registration = dict(inputs=digests, variants=plans, scenes=SCENES,
                            source=code,
                            profiles=PROFILES, joint_components=JOINTS, dt_s=.001, control_s=.001, wake_s=.001,
                            wave_changes={"direction_deg": 15, "amplitude_multiplier": 1.2, "phase_seed": 16},
                            wave_selection="all flips, nominal/basic/historical, all corners and max absolute height effect per factor category; ties by trial ID",
                            invalid="wet-only overrides in hover; observation or waveform mismatch makes a pair ineligible")
        write(plan_path, registration)
    write(output / "prescribed.json", prescribed_motion(inputs, plans))
    write(output / "open_loop.json", open_loop(inputs, plans))
    path = output / "screened.json"
    outcomes, pairs = {}, []
    identity = _digest(plan_path)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def stage(scene, requests):
            jobs = {name: pool.submit(run_arm, inputs, output, scene, name, plans[variant], .001, env, identity)
                    for name, variant, env in requests}
            rows = {key: job.result() for key, job in jobs.items()}
            outcomes.update({(scene, key): result for key, result in rows.items()})
            return rows

        for scene in SCENES:
            rows = stage(scene, [(name, name, None) for name in plans])
            pairs.extend((scene, name, pair(rows["nominal"], row)) for name, row in rows.items() if name != "nominal")
        selected, winners = select_wave(pairs, plans)
        wave = [(name, name, None) for name in selected]
        wave += [(case+"-"+arm, arm, "uncertainty_"+case)
                 for case in WAVE_CASES for arm in ("nominal", "low_supply")]
        write(path, dict(selected=wave, winners=winners, candidate_count=len(plans)))
        rows = stage(WAVE, wave)
        pairs.extend((WAVE, name, pair(rows[name.replace("-low_supply", "-nominal")]
                     if name.endswith("-low_supply") else rows["nominal"], row))
                     for name, row in rows.items() if name != "nominal" and not name.endswith("-nominal"))
    controls = {}
    for scene in SCENES:
        base = outcomes[scene, "nominal"]
        for name in ("unity", *(key for key in plans if scene == "hover" and any(
                key.startswith(prefix) for prefix in ("thrust_water_N-", "torque_water_Nm-")))):
            trial = outcomes[scene, name]
            controls[scene+"/"+name] = negative_control(output, base, trial)
    by_pair = {(scene, name): row for scene, name, row in pairs}
    interactions = {}
    for scene in (*SCENES, WAVE):
        for name, components in JOINTS.items():
            group = [by_pair.get((scene, key), {}) for key in (name, *components)]
            if all(row.get("valid") for row in group):
                combined, left, right = (row["signed_delta"] for row in group)
                interactions[scene+"/"+name] = {key: value-left[key]-right[key] if (
                    value is not None and left.get(key) is not None and right.get(key) is not None) else None
                    for key, value in combined.items()}
            else:
                interactions[scene+"/"+name] = {"status": "unpaired"}
    count = {status: sum(row["status"] == status for row in outcomes.values())
             for status in ("complete", "unavailable", "trim_failed", "numerical_failure")}
    extrema = {}
    for scene, name, row in pairs:
        if row["valid"]:
            for metric, value in row["signed_delta"].items():
                if value is not None:
                    group = extrema.setdefault(scene+"/"+metric, {"min": [value, name], "max": [value, name]})
                    group["min"] = min(group["min"], [value, name])
                    group["max"] = max(group["max"], [value, name])
    report = dict(trials={scene+"/"+name: row["archive"] for (scene, name), row in outcomes.items()},
                  counts=dict(planned=len(outcomes), executed=len(outcomes)-count["unavailable"], **count,
                              valid_pairs=sum(row["valid"] for _, _, row in pairs),
                              unpaired=sum(not row["valid"] for _, _, row in pairs),
                              passed=sum(row["passed"] for row in outcomes.values())),
                  controls=controls, pairs={scene+"/"+name: row for scene, name, row in pairs},
                  interactions=interactions, extrema=extrema, scope="deterministic sample, no hardware probability")
    write(output / "uncertainty.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    return int(not all(study(args.inputs.resolve(), args.output.resolve(), args.workers)["controls"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
