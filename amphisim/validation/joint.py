"""S09 preregistered joint trials. Run from the project root."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import shutil
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.validation.contact_baseline import TABLE, sha256
from amphisim.validation.contact_closed import SCENES, WAVE, make_model
from amphisim.validation.contact_control import INCLINED, read_json, scan, integrate
from amphisim.validation.contact_evidence import window
from amphisim.validation.paired_trials import write
from amphisim.validation.unloading_control import estimator

ROOT = Path("runs/contact-control")
ENERGY = ROOT/"s05-s06/S06/energy.json"
CONTROL = ROOT/"s07-s08-verified/S08/control-pairs.json"


def gates():
    energy, control = read_json(ENERGY), read_json(CONTROL)
    if not (len(energy["arms"]) == 7 and all(a["status"] == "passed" for a in energy["arms"].values())
            and len(energy["negative_controls"]) == 3
            and sha256(ENERGY.with_name("shaft.csv")) == energy["shaft_sha256"]
            and control["passed"] and sha256(CONTROL.with_name("inclined.json")) == control["inclined_sha256"]):
        raise ValueError("S06 or S08 gate failed")
    return {str(p):sha256(p) for p in (ENERGY, CONTROL, TABLE)}


@dataclass(frozen=True)
class Case:
    scene: str
    seed: int = 15
    policy: str = "legacy"
    controller: str = "C0"
    drive: str = "nominal"
    delay_ms: int = 0
    us: int = 1000
    scale: int = 1

    @property
    def label(self):
        return "-".join(map(str,asdict(self).values()))


def design():
    for scene in SCENES[:3]:
        for drive in (("nominal","water","unity") if scene=="hover" else ("nominal",)):
            yield Case(scene,drive=drive,controller="PID")
    for seed in (17,15,16,18,19):
        for scene in ((INCLINED,WAVE) if seed==15 else (WAVE,)):
            base = Case(scene,seed)
            for policy in ("legacy","shallow"):
                for control in ("C0","C3"):
                    case = replace(base,policy=policy,controller=control)
                    yield case
                    if scene==WAVE and seed==17:
                        for factor in ("V90","G90","joint"):
                            yield replace(case,drive=factor)
            yield replace(base,policy="release")
            yield replace(base,policy="N")
            yield replace(base,controller="C1")
            yield replace(base,controller="C3anti")
            if seed==15:
                for drive in ("V95","V90","G95","G90","joint"):
                    yield replace(base,controller="C3",drive=drive)
                for delay in (2,5):
                    yield replace(base,controller="C3",delay_ms=delay)


def model_for(case):
    drive = case.drive
    plant = None
    if drive[0] in "VG":
        plant = dict(factor="esc_gain" if drive.startswith("G") else "open_circuit_voltage_V",
                     multiplier=int(drive[1:])/100)
    arm = "N" if case.policy=="N" else drive
    base = make_model(Path.cwd(),case.scene,arm,case.us/1e6,case.scale,case.seed,
                      delay=case.delay_ms/1000,plant=plant)
    system = None
    if case.controller.startswith(("C1","C3")):
        nominal_grid = base if case.scale==1 else make_model(
            Path.cwd(),case.scene,"W",case.us/1e6,1,case.seed)
        system = estimator(nominal_grid,case.controller[:2],"disk",case.scene==WAVE)
    digest = hashlib.sha256(((base.model_digest or 'hover')+case.label).encode()).hexdigest()
    if case.scale!=1 and system is not None:
        digest = hashlib.sha256((digest+"/fixed-controller-grid-4x12").encode()).hexdigest()
    return replace(base,contact_policy="legacy" if arm=="N" else case.policy,
                   model_digest=digest,load_estimator=system,freeze_positive_integral=case.controller=="C3anti")


def trial(output, case):
    dest = output/case.label
    dest.mkdir()
    start = time.monotonic()
    row = dict(case=asdict(case))
    try:
        model = model_for(case)
        state, trim = initialize(model)
        if case.drive!="nominal":
            common,_ = initialize(model_for(replace(case,drive="nominal")))
            state = replace(state,body=common.body,shaft_speed_radps=common.shaft_speed_radps,
                            duty=common.duty,previous_bus_V=common.previous_bus_V)
        resume = Checkpoint(model.model_digest,state)
        write(dest/"initial.json",checkpoint_snapshot(resume))
        row.update(trim=asdict(trim),initial=sha256(dest/"initial.json"),digest=model.model_digest,
                   ids=model.geometry.rotor_ids,clock=asdict(model.clock))
        bounds = []
        def capture(view):
            h = view.wet_diagnostics.water.disk_point_clearance_m
            bounds.append((h.min(axis=1),h.max(axis=1)))
        result = simulate(model,resume=resume if model.wet_step else None,on_sample=capture if model.wet_step else None)
        row.update(status=result.status,last=result.last_valid_step,manifest=result.manifest,
                   acceptance=result.report.acceptance,failure=asdict(result.report.failure) if result.report.failure else None)
        if result.history and result.history.sample_count:
            keys = """t position_world_m quaternion_wxyz T Q rpm duty control_updated wake_frame_step
                observation_time_s height_background_m height_local_m weight_used weight_target
                disk_wet_fraction disk_min_clearance_m torque_body_Nm omega_body_radps wet_detection
                reference_position_world_m velocity_world_mps command_limited bus_residual_V solve_residual""".split()
            fields = result.history.describe()["fields"]
            h = {k:result.history[k] for k in keys if k in fields}
            if bounds:
                h["disk_point_clearance_m"] = np.array(bounds[:len(h["t"])]).transpose(0,2,1)
            h["sample_index"] = np.arange(len(h["t"]))
            np.savez_compressed(dest/"native.npz",**h)
            row["native"] = sha256(dest/"native.npz")
    except (ValueError,RuntimeError) as exc:
        row.update(status="invalid",failure=str(exc))
    row["seconds"] = time.monotonic()-start
    write(dest/"trial.json",row)
    print(case.label,row["status"],row.get("failure"),flush=True)


WINDOWS = {"common":(3.7,5.), "tail":(3.820,3.934), "challenge":(5.265,5.465)}


def clocks(case,h):
    stride = 1000//case.us
    i = np.arange(len(h["t"]))
    sample = i//stride-case.delay_ms
    np.testing.assert_array_equal(h["control_updated"],(i%stride==0)&(sample>=0))
    np.testing.assert_allclose(h["observation_time_s"],np.where(sample<0,-1.,sample*.001),rtol=0,atol=1e-12)
    if case.scene==WAVE:
        np.testing.assert_array_equal(h["wake_frame_step"],i//stride*stride)


def summarize(case,folder):
    path = folder/"trial.json"
    record = read_json(path)
    if record["case"]!=asdict(case) or record["initial"]!=sha256(folder/"initial.json"):
        raise ValueError("trial or initial identity mismatch")
    if record["status"]!="complete":
        return dict(status=record["status"],reason=record.get("failure"))
    model = model_for(case)
    expected = model.manifest()
    actual = record["manifest"]
    if record["digest"]!=model.model_digest or record["ids"]!=list(model.geometry.rotor_ids):
        raise ValueError("model or rotor identity mismatch")
    for key in ("controller","scenario","observations","background_wave","control_clock","propulsion_sides"):
        if actual.get(key)!=expected.get(key):
            raise ValueError(f"manifest mismatch: {key}")
    if case.scene==WAVE:
        wave = actual["background_wave"]
        baseline = model_for(Case(WAVE)).manifest()["background_wave"]
        if len(wave["phase_rad"])!=48 or any(wave[k]!=baseline[k] for k in
                  ("omega_radps","amplitude_m","wavevector_radpm")):
            raise ValueError("spectrum differs beyond phase")
    raw = folder/"native.npz"
    if sha256(raw)!=record["native"]:
        raise ValueError("native digest mismatch")
    with np.load(raw) as data:
        h = dict(data)
    clocks(case,h)
    clock = model.clock
    t = h["t"]
    if model.wet_step:
        tau = actual["scenario"]["control"]["wet_detection_tau_s"]
        np.testing.assert_allclose(model.wet_detection_alpha,-np.expm1(-clock.dt_s/tau))
    if record["last"]!=clock.intervals or len(t)!=clock.intervals+1:
        raise ValueError("incomplete recording")
    acceptance = record["acceptance"]
    if not acceptance.get("solver_healthy",True) or np.max(abs(h["bus_residual_V"]))>=1e-8 or np.max(abs(h["solve_residual"]))>1e-10:
        raise ValueError("numerical health")
    state = read_json(folder/"initial.json")["state"]
    initial = {key:state[key] for key in ("body","shaft_speed_radps","duty","previous_bus_V")}
    tilt = np.degrees(np.arccos(np.clip(1-2*np.sum(h["quaternion_wxyz"][:,1:3]**2,axis=1),-1,1)))
    values = dict(height=h["position_world_m"][-1,2],tilt=tilt.max())
    result = dict(status="healthy",passed=acceptance["passed"],checks=acceptance["checks"],
                  initial=initial,position=h["position_world_m"][-1],values=values,events={},
                  seconds=record["seconds"],native=record["native"],trial=sha256(path))
    if case.scene=="hover":
        return result
    stats,windows,_ = scan(case.label,h,record["ids"],np.arange(clock.intervals+1)*clock.dt_s,read_json(TABLE))
    result.update(scan=stats,windows=windows)
    for j,rotor in enumerate(record["ids"]):
        for surface,events in stats["events"].items():
            series = [e.copy() for e in events if e["rotor_id"]==rotor]
            result["events"][rotor+"/"+surface] = series
            for e in series:
                stamp = e["time_s"]
                e.update(overlap=sum(abs(x["time_s"]-stamp)<.2 for x in series)>1,
                         truncated=stamp<.1 or stamp>t[-1]-.1,
                         loads=window(h,j,(stamp-.1,stamp+.1)))
        for field in ("T","Q"):
            series = h[field][:,j]
            for name,bounds in dict(WINDOWS,full=(0.,t[-1]+clock.dt_s)).items():
                key = f"{rotor}/{name}/{field}"
                begin,end = np.searchsorted(t,bounds)
                index = begin+np.argmax(abs(series[begin:end]))
                values[key+"/peak"] = abs(series[index])
                values[key+"/time"] = t[index]
                for method,value in integrate(t,series,[bounds]).items():
                    values[key+"/"+method] = value
    return result


def reuse_verified(source, output, cases, plan):

    old = read_json(source/"plan.json")
    if old["inputs"]!=plan["inputs"] or any(plan["cases"].get(k)!=v for k,v in old["cases"].items()):
        raise ValueError("incompatible source plan")
    for name,digest in old["sources"].items():
        if name=="amphisim/validation/joint.py" and digest=="4ef43c90e1dc24096115c8c17e76b53474c1c99c0d415cf1305bd5a8d2bf8b78":
            # Audited v2 runner: only its original 4x12 trials are compatible.
            continue
        if plan["sources"].get(name)!=digest:
            raise ValueError(f"changed source {name}")
    pending = []
    for case in cases:
        path = source/case.label
        if case.label not in old["cases"] or case.scale!=1 or not (path/"trial.json").is_file():
            pending.append(case)
            continue
        row = summarize(case,path)
        if row["status"]!="healthy":
            pending.append(case)
            continue
        shutil.copytree(path,output/case.label)
        plan["reused"][case.label] = row["trial"]
    return pending


def run(output, workers=12, reuse=None):
    sources = gates()
    output.mkdir(parents=True)
    cases = [replace(c,us=u,scale=s) for u,s in ((1000,1),(500,1),(1000,2),(250,1))
             for c in design() if s==1 or c.controller!="PID"]
    plan = dict(inputs=sources,command=sys.argv,revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                sources={str(p):sha256(p) for p in Path("amphisim").rglob("*.py")},
                cases={c.label:asdict(c) for c in cases})
    plan.update(reused={}, controller_grid=[4,12])
    if reuse is not None:
        plan["previous_plan"] = sha256(reuse/"plan.json")
        cases = reuse_verified(reuse,output,cases,plan)
    write(output/"plan.json",plan)
    cases.sort(key=lambda c:c.us)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(trial,[output]*len(cases),cases))


if __name__=="__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 12, Path(sys.argv[3]) if len(sys.argv)>3 else None)
