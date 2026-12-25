"""Closed-loop contact trials with fixed controller and native histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import DEFAULT_DISK_RESOLUTION, prepare
from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.model_uncertainty import describe
from amphisim.validation.native import FIELDS
from amphisim.validation.paired_trials import write

WAVE = "spectrum_coupled_exit"
SCENES = ("hover", "still_exit", "still_entry", "attitude_priority_inclined_exit", WAVE)
DRIVE = {key: dict(factor=key, multiplier=.9) for key in ("open_circuit_voltage_V", "esc_gain")}
REQUESTS = dict(DRIVE, joint={"components": list(DRIVE.values())},
                unity=dict(factor="thrust_water_N", multiplier=1.),
                water=dict(factor="thrust_water_N", multiplier=1.2))


def make_model(root, scene, arm, dt, scale, seed, *, delay=None, plant=None, contact_model="hub_curve", recovery=None, coupled=True, memory=1., overrides=None):
    patch = {"contact_model": contact_model, "recording": {"level": "full", "plots": False}}
    if recovery is not None:
        patch["shallow_recovery"] = recovery
    surface = None
    if scene == WAVE:
        entry = json.loads((root / "simulation.json").read_text())
        surface = entry["water_surface"]
        if seed != 15:
            fixture = json.loads((root / "data/spectrum_48_seed15.json").read_text())
            components = {key: fixture[key] for key in
                          ("omega_radps", "amplitude_m", "wavevector_radpm", "wavevector_layout")
                          if key in fixture}
            components.update(seed=seed, phase_rad=np.random.default_rng(seed).uniform(
                0, 2*np.pi, len(components["omega_radps"])).tolist())
            surface = {key: value for key, value in surface.items() if key != "seed"}
            surface["components"] = components
        patch.update(environment=entry["environment"], timing=entry["timing"])
    if arm not in {"W", "N", "L", "delay", *REQUESTS}:
        raise ValueError(f"unknown trial arm {arm!r}")
    patch.setdefault("timing", {}).update(dt_s=dt, control_period_s=.001)
    patch.update(observation_mode="limited", limited_sensor=dict(
        period_s=.001, delay_s=delay if delay is not None else (.005 if arm == "delay" else 0.),
        max_age_s=.008, noise_std=0., bias=0., seed=0))
    if scene != "hover" and coupled:
        patch.update(rotor_transition_model="coupled", rotor_memory_scale=0. if arm == "N" else memory)
    if scene == WAVE:
        patch["model_versions"] = {"wake_period_s": .001}
    patch.update(overrides or {})
    config = ScenarioResolver(root).resolve(scene, overrides=patch, water_surface=surface)
    disk = tuple(round(count * scale) for count in DEFAULT_DISK_RESOLUTION)
    return prepare(config, root, disk_resolution=disk, plant_trial=plant or REQUESTS.get(arm))


def run_arm(root, output, scene, arm, dt=.001, scale=1., seed=15):
    dest = output / f"{scene}-{arm}-{dt:g}-{scale:g}-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    saved = dest / "trial.json"
    if saved.exists():
        row = json.loads(saved.read_text())
        if row.get("native_sha256") and sha256(dest / "native.npz") != row["native_sha256"]:
            raise ValueError(f"changed history at {dest}")
        return row
    row = dict(scene=scene, arm=arm, dt=dt, scale=scale, seed=seed, archive=str(dest))
    if arm == "L" or (scene == "hover" and arm == "N"):
        row.update(status="inapplicable", failure="T04 pure-water acceleration boundary" if arm == "L"
                   else "no water contact model")
    else:
        try:
            run_model = make_model(root, scene, arm, dt, scale, seed)
            resume = None
            if arm != "W" and scene != "hover":
                nominal = make_model(root, scene, "W", dt, scale, seed)
                shared, trim = initialize(nominal)
                candidate, candidate_trim = initialize(run_model)
                initial = replace(candidate, body=shared.body, shaft_speed_radps=shared.shaft_speed_radps,
                                  duty=shared.duty, previous_bus_V=shared.previous_bus_V)
                resume = Checkpoint(run_model.model_digest, initial)
                write(dest / "initial.json", checkpoint_snapshot(resume))
                row.update(common_trim=asdict(trim), independent_trim=asdict(candidate_trim))
            result = simulate(run_model, resume=resume)
        except (ValueError, RuntimeError) as exc:
            row.update(status="trim_failed" if type(exc).__name__ == "TrimError" else "unavailable",
                       failure=str(exc))
        else:
            assessment = result.report.acceptance or {}
            failure = result.report.failure
            status = result.status
            if failure:
                status = {"TrimError": "trim_failed", "ObservationTimeout": "observation_timeout"}.get(
                    failure.error_type, "numerical_failure")
            elif assessment.get("solver_healthy") is False:
                status = "numerical_failure"
            row.update(status=status, manifest=result.manifest, passed=assessment.get("passed", False),
                       checks=assessment.get("checks", {}), stability=assessment.get("stability"),
                       last_valid_step=result.last_valid_step, failure=asdict(failure) if failure else
                       assessment.get("first_failure"), trim=asdict(result.trim) if result.trim else None)
            if result.history and result.history.sample_count:
                hist = result.history
                schema = hist.describe()["fields"]
                fields = set(FIELDS) | {"current_limited", "bus", "torque_body_Nm", "moment_terms_body_Nm",
                                        "shaft_drive_Nm", "step_load_torque_Nm", "observation_time_s"}
                arrays = {key: hist[key] for key in sorted(fields & schema.keys())}
                np.savez_compressed(dest / "native.npz", **arrays)
                row.update(native_sha256=sha256(dest / "native.npz"),
                           native_fields={key: schema[key] for key in arrays}, samples=len(hist["t"]),
                           moment_term_ids=hist.term_ids)
                row["initial"] = {key: arrays[key][0] for key in
                                  ("position_world_m", "quaternion_wxyz", "velocity_world_mps",
                                   "omega_body_radps", "rpm")}
                if status == "complete":
                    values, sampling, native, domains = describe(
                        hist, assessment, result.manifest, run_model.geometry.rotor_ids)
                    row.update(metrics=values, sampling=sampling, native=native, domains=domains,
                               events=assessment["crossings"])
                row["actual_clock"] = {
                    "control_update_strides": np.unique(np.diff(np.flatnonzero(hist["control_updated"]))),
                    "wake_frame_strides": np.unique(np.diff(np.flatnonzero(
                        hist["wake_frame_step"] == np.arange(len(hist["t"]))))) if "wake_frame_step" in arrays else [],
                }
    row = json_ready(row)
    write(saved, row)
    print(dest.name, row["status"], row.get("passed"), flush=True)
    return row


def collect(pool, root, output, jobs):
    futures = [pool.submit(run_arm, root, output, *job) for job in jobs]
    return [future.result() for future in futures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quarter", nargs="+", metavar="ARM")
    parser.add_argument("--seeds", nargs="+", metavar="ARM")
    args = parser.parse_args()
    root, output = Path.cwd(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = {"simulation.json": sha256(root / "simulation.json")}
    for folder in ("configs", "data", "amphisim"):
        pattern = "*.py" if folder == "amphisim" else "*.json"
        inputs.update({str(path.relative_to(root)): sha256(path)
                       for path in sorted((root / folder).rglob(pattern))})
    identity = output / "input_sha256.json"
    if identity.exists() and json.loads(identity.read_text()) != inputs:
        raise ValueError("study input or source changed; use a new output directory")
    if not identity.exists():
        write(identity, inputs)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.quarter:
            collect(pool, root, output, [(WAVE, arm, .00025, 1.) for arm in args.quarter])
            return
        if args.seeds:
            collect(pool, root, output, [(WAVE, arm, .001, 1., seed)
                                         for seed in (16, 17) for arm in args.seeds])
            return
        collect(pool, root, output, [(scene, arm) for scene in SCENES for arm in ("W", "N", "L")]
                + [("hover", arm) for arm in ("unity", "water")]
                + [(WAVE, arm) for arm in (*REQUESTS, "delay")]
                + [(WAVE, arm, dt, scale) for arm in ("W", "N", *DRIVE, "joint", "delay")
                   for dt, scale in ((.0005, 1.), (.001, 2.))])


if __name__ == "__main__":
    main()
