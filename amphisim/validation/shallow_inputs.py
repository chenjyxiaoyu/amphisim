"""Freeze native disk samples before changing the contact recovery law."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import subprocess

import numpy as np

from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_boundary import load, protocol
from amphisim.validation.contact_inputs import nominal_plant
from amphisim.validation.contact_control import INCLINED, read_json
from amphisim.validation.joint import Case, WAVE, model_for, clocks
from amphisim.validation.paired_trials import write

BASELINES = (Case(INCLINED, policy="disk_shallow"),
             Case(WAVE, policy="disk_shallow"),
             Case(WAVE, 17, "disk_shallow", drive="joint"))


def source_identity():
    files = sorted(Path("amphisim").rglob("*.py")) + sorted(Path("configs").rglob("*.json"))
    return dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                files={str(path): sha256(path) for path in files + [Path("simulation.json")]})


def historical():
    root = Path("runs/contact-control/s01-s02-final")
    source, replay = root/"S02-verified", root/"S01"
    matrix = Path("runs/contact-control/s05-s06/S05/target-matrix.csv")
    paths = (source/"peaks.json", source/"samples.npz", replay/"replay.json", replay/"H15/native.npz", matrix)
    if not all(p.is_file() for p in paths):
        return dict(status="historical_unavailable", missing=[str(p) for p in paths if not p.is_file()])
    h, trial = load(source, replay, "H15")
    t, *_ = protocol(h, trial, nominal_plant(Path.cwd()))
    i = int(np.argmin(abs(t-3.959)))
    clearance = h["disk_point_clearance_m"]
    if (clearance.shape != (10001,4,48) or tuple(trial["rotor_ids"]) != ("M1","M2","M3","M4")
            or abs(t[i]-3.959)>1e-12 or np.count_nonzero(clearance[i,0]<0)!=24
            or not np.isclose(h["rpm"][i,0],4014.921,atol=.001,rtol=0)
            or sha256(matrix)!="accc56bb5e2a0bbadb28f9c12b8aabd62f698cc3fecbc18715e1d75ba2916b7f"):
        raise ValueError("H15 or S05 identity mismatch")
    return dict(status="verified", files={str(p):sha256(p) for p in paths}, shape=clearance.shape,
                time_s=t[i], rotor="M1", rpm=h["rpm"][i,0], submerged_points=24)


def verify_native(folder, record, *, ids=("M1","M2","M3","M4")):
    native, initial = folder/"native.npz", folder/"initial.json"
    if (record["ids"] != list(ids) or sha256(native)!=record["native"]
            or sha256(initial)!=record["initial"]):
        raise ValueError("frozen input identity mismatch")
    with np.load(native,allow_pickle=False) as data:
        h = dict(data)
    return verify_samples(h, record)


def verify_samples(h, record):
    t, points = h["t"], h["disk_point_clearance_m"]
    count = record["point_count"]
    if (points.shape!=(len(t),4,count) or h["disk_offset_B"].shape!=(4,count,3)
            or h["disk_load_weights"].shape!=(4,count,2) or not np.isfinite(points).all()
            or record["last"]!=len(t)-1 or not np.all(np.diff(t)>0)
            or not np.array_equal(h["interval_valid"],np.arange(len(t))<len(t)-1)
            or record["final_state_step"]!=record["last"]):
        raise ValueError("invalid native history shape or interval")
    np.testing.assert_allclose(t, np.arange(len(t))*record["clock"]["dt_s"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(points.min(axis=-1),h["disk_sample_min_clearance_m"])
    np.testing.assert_array_equal(points.max(axis=-1),h["disk_max_clearance_m"])
    return h


def capture_trial(output, case, model=None, common=None, identity=None, *, memory=None):
    folder = output/case.label
    folder.mkdir(parents=True,exist_ok=True)
    model = model_for(case) if model is None else model
    state, trim = initialize(model)
    if common is None and case.drive!="nominal":
        common,_ = initialize(model_for(replace(case,drive="nominal")))
    if common is not None:
        state = replace(state,body=common.body,shaft_speed_radps=common.shaft_speed_radps,
                        duty=common.duty,previous_bus_V=common.previous_bus_V)
    resume = Checkpoint(model.model_digest,state)
    write(folder/"initial.json",checkpoint_snapshot(resume))
    points, shaft_residuals = [], []
    def capture(view):
        water = view.wet_diagnostics.water
        if water is None:
            grid = model.wet_step.grid
            xyz = view.kinematics.hub_W[:, None, :] + grid.offset_B @ view.kinematics.R_WB.T
            points.append(xyz[...,2].copy())
        else:
            points.append(water.disk_point_clearance_m.copy())
        shaft_residuals.append(view.electrical.shaft.residual_Nm.copy())
    result = simulate(model,resume=resume if model.wet_step else None,
                      on_sample=capture if model.wet_step else None)
    h = {k:result.history[k] for k in result.history.describe()["fields"]} if result.history else {}
    count = len(h.get("t", []))
    if points:
        grid = model.wet_step.grid
        clearance = np.asarray(points[:count])
        air = model.propeller_map.lookup(h["rpm"], "air")
        water = model.propeller_map.lookup(h["rpm"], "water")
        h.update(disk_point_clearance_m=clearance, disk_offset_B=grid.offset_B,
                 disk_load_weights=grid.load_weights, disk_sample_min_clearance_m=clearance.min(axis=-1),
                 disk_max_clearance_m=clearance.max(axis=-1),
                 air_T=air.T_N,air_Q=air.Q_Nm,water_T=water.T_N,water_Q=water.Q_Nm,
                 shaft_residual_Nm=np.asarray(shaft_residuals[:count]))
    h["interval_valid"] = np.arange(count)<count-1
    native = folder/"native.npz"
    if memory is None:
        np.savez_compressed(native, **h)
    else:
        memory.update(h)
    row = dict(case=asdict(case),status=result.status,last=result.last_valid_step,
               final_state_step=None if result.final_state is None else result.final_state.step,
               manifest=result.manifest,trim=asdict(trim),ids=model.geometry.rotor_ids,
               clock=asdict(model.clock),native=sha256(native) if memory is None else None,initial=sha256(folder/"initial.json"),
               point_count=0 if not points else clearance.shape[-1],acceptance=result.report.acceptance,
               failure=None if result.report.failure is None else asdict(result.report.failure))
    if identity is not None:
        row["run_identity"] = identity
    pending = folder/"trial.json.pending"
    write(pending,row)
    pending.replace(folder/"trial.json")
    return row


def freeze(output):
    output.mkdir(parents=True,exist_ok=True)
    if (output/"inputs.json").exists():
        for case in BASELINES:
            folder = output/case.label
            clocks(case,verify_native(folder,read_json(folder/"trial.json")))
        return
    source = source_identity()
    try:
        history = historical()
    except (ValueError, KeyError, AssertionError) as exc:
        history = dict(status="historical_quarantined", reason=str(exc))
    with ProcessPoolExecutor(max_workers=3) as executor:
        rows = list(executor.map(capture_trial,[output]*3,BASELINES))
    for case,row in zip(BASELINES,rows,strict=True):
        if row["status"]!="complete":
            raise ValueError(f"{case.label}: incomplete")
        clocks(case, verify_native(output/case.label, read_json(output/case.label/"trial.json")))
    if source!=source_identity():
        raise ValueError("source changed during capture")
    write(output/"plan.json",dict(current=[c.label for c in BASELINES], historical="H15",
        H_over_R=[.5,1,1.5], lambda0=[0,.01,.1], laws=["power-1","power-2","smoothstep"],
        fixed_memory=[0,1], shaft_memory=[1], supplemental_memory=[.5,2],
        diagnostics=["wet ceiling","hub_curve","T/Q cross","near/film switches","zero thickness"],
        selection="union of nominal forms, window extrema and worst rank reversals"))
    write(output/"inputs.json",dict(source=source,historical=history,trials=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    freeze(parser.parse_args().output)
