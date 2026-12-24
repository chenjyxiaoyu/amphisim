"""S07 offline unloading identification and S08 fixed-plant control pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.control.load_estimate import EstimateState, LoadEstimator
from amphisim.control.observations import LimitedSensor, ObservationTimeout
from amphisim.core.types import BodyState
from amphisim.motor import SharedBus, solve_shared_bus
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import checkpoint_snapshot
from amphisim.simulation.run import simulate
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_closed import WAVE, make_model, run_arm
from amphisim.validation.contact_control import INCLINED, read_json
from amphisim.validation.paired_trials import write

STEERING = {"voltage_and_gain_factors": (.9, 1., 1.1), "inertia_fraction": (.0, .3),
            "min_rpm": 30., "gamma": 1.25, "tau_s": .024, "confidence_cap": .35}
DIAGNOSTICS = ("prior","Q_interval_Nm","contrast_Nm","q_raw","q_bounds","confidence","reason")


def estimator(model, mode, prior, wave=False, *, cache=False):
    nominal = model.controller_powertrain

    def bind(bus):
        def drive(duty, speed):
            solved = solve_shared_bus(duty,speed,bus)
            return solved.drive_Nm, solved.current_limited
        if not cache:
            return drive
        cached = lru_cache(maxsize=20000)(drive)
        return lambda duty,speed: cached(tuple(duty),tuple(speed))

    alternatives = [nominal]
    for scale in (.9,1.1):
        alternatives.append(SharedBus(nominal.rotor_ids,
            tuple(replace(m,esc_gain=min(1.,m.esc_gain*scale)) for m in nominal.motor_params),
            replace(nominal.battery,open_circuit_voltage_V=nominal.battery.open_circuit_voltage_V*scale)))
    prop, binding = model.controller_map, model.wet_step
    r = prop.params.D/2

    def torque(speed):
        rpm = speed*30/np.pi
        return prop.lookup(rpm,"air").Q_Nm, prop.lookup(rpm,"water").Q_Nm

    def edge(height):
        weight, _, _ = binding.curve.target(height,np.zeros(4),radius_m=r,
            gravity_mps2=model.dry_body.gravity_mps2,band_m=prop.params.band_m,strategy="edge")
        return weight

    return LoadEstimator(mode,prior,model.geometry.hub_arm_B,binding.grid.offset_B,r,prop.params.band_m,
                         nominal.shaft_inertia_kg_m2,torque,tuple(map(bind,alternatives)),edge,
                         water_uncertainty_m=r if wave else 0.)


def inclined_model(root, plant):
    if plant == "coupled":
        return make_model(root, INCLINED, "W", .001, 1., 15)
    config = ScenarioResolver(root).resolve(INCLINED,overrides={
        "recording":{"level":"full","plots":False}, "rotor_transition_model":"quasisteady",
        "observation_mode":"limited", "timing":{"dt_s":.001,"control_period_s":.001},
        "limited_sensor":{"period_s":.001,"delay_s":0.,"max_age_s":.008,
                          "noise_std":0.,"bias":0.,"seed":0}})
    return prepare(config,root)


def offline(h, system, delay, *, checkpoint=None, begin=0, end=None, snapshots=None):
    clock = h["t"]
    dt = clock[1]-clock[0]
    sensor = LimitedSensor(period_s=dt,delay_s=delay,max_age_s=.008)
    if checkpoint is None:
        from amphisim.control.observations import SensorState
        queue, state = SensorState(), EstimateState()
    else:
        queue, state = checkpoint
    result = []
    for i in range(begin,len(clock) if end is None else end):
        now = clock[i]
        body = BodyState(*(h[k][i] for k in ("position_world_m","velocity_world_mps",
                         "quaternion_wxyz","omega_body_radps")))
        speed = h["rpm"][i]*np.pi/30
        queue = sensor.sample(queue,i,dt,body,speed,h["switch"][i],.02)
        if not state.commands:
            state = state.issue(now,h["duty"][i])
        sample = queue.available
        if sample is None:
            result.append(dict(t=now, measurement_s=-1.,arrival_s=-1., issued_s=now,
                               control_weights=np.full((4,2),np.nan),prior=np.full((4,2),np.nan),
                               Q_interval_Nm=np.full(4,np.nan),contrast_Nm=np.full(4,np.nan),
                               q_raw=np.full(4,np.nan),q_bounds=np.full((2,4),np.nan),
                               confidence=np.zeros(4),reason=np.full(4,"awaiting_sample")))
        else:
            w,state,debug = system.update(state,now,sample.time_s,sample.observation,
                                           np.asarray(queue.detection)>.5,dt)
            result.append(dict(t=now,measurement_s=sample.time_s,arrival_s=sample.time_s+delay,
                               issued_s=now,control_weights=w,**dict(zip(DIAGNOSTICS,debug,strict=True))))
        state = state.issue(now,h["duty"][i])
        if snapshots is not None and i in snapshots:
            snapshots[i] = (queue,state)
    return {k:np.asarray([row[k] for row in result]) for k in result[0]}


def subset(h, synthesize_switch=False):
    keys = ("t","position_world_m","velocity_world_mps","quaternion_wxyz","omega_body_radps","rpm","duty")
    switch = (h["height_detection_m"] < 0 if synthesize_switch else h["observed_wet_switch"])
    return {**{k:h[k] for k in keys},"switch":switch}


def historical_wave(root, seed, arm, output, existing=None):
    directory = root/"runs/contact-study"/f"{WAVE}-{arm}-0.001-1-{seed}"
    if existing is not None and not (directory/"native.npz").is_file():
        directory = existing / directory.name
    if not (directory/"native.npz").is_file():
        trial = run_arm(root,output,WAVE,arm,.001,1.,seed)
        if trial["status"] != "complete":
            raise ValueError(f"seed {seed} failed: {trial}")
        directory = Path(trial["archive"])
    path = directory/"native.npz"
    if sha256(path) != read_json(directory/"trial.json")["native_sha256"]:
        raise ValueError(f"invalid wave archive {path}")
    with np.load(path,allow_pickle=False) as h:
        return dict(h), sha256(path)


def observe_case(root,name,raw,digest,synth):
    stored, report = {}, {}
    wave = name != "inclined-W-C0"
    model = make_model(root,WAVE,"W",.001,1.,15) if wave else inclined_model(root,"coupled")
    h = subset(raw,synth)
    report[name] = {"archive_sha256":digest,"switch_source":"reconstructed from detection clearance"
                    if synth else "archived sensor switch","arms":{}}
    cached_system = estimator(model,"C2","edge",wave,cache=True)
    for mode,prior,delay in (("C0","edge",0.),("C1","edge",0.),("C1","disk",0.),
                             ("C2","edge",0.),("C2","edge",.002),("C2","edge",.005)):
        setting = mode+"-"+prior+f"-{delay:g}"
        system = replace(cached_system,mode=mode,prior=prior)
        snapshots = {249:None} if name=="inclined-W-C0" and mode=="C2" and delay==.005 else None
        trace = offline(h,system,delay,snapshots=snapshots)
        valid = trace["measurement_s"]>=0
        assert np.all(trace["arrival_s"][valid]<=trace["t"][valid]+1e-12)
        if snapshots:
            again=offline(h,system,delay,checkpoint=snapshots[249],begin=250,end=280)
            for key in again:
                np.testing.assert_array_equal(again[key],trace[key][250:280],err_msg=key)
        for key,array in trace.items():
            stored[f"{name}/{setting}/{key}"]=array
        reasons,counts=np.unique(trace["reason"],return_counts=True)
        report[name]["arms"][setting]=dict(zip(reasons,counts,strict=True))
        anchor={"inclined-W-C0":(5.001,0),"joint15":(9.901,0),"CW15":(4.001,2)}.get(name)
        if anchor and mode=="C2" and delay==0.:
            stamp,j=anchor
            i=np.argmin(abs(trace["t"]-stamp))
            report[name]["anchor"]=dict(interval_end_s=stamp,rotor=model.geometry.rotor_ids[j],
                rpm_start=raw["rpm"][i-1,j],q_raw=trace["q_raw"][i,j],
                torque_Nm=trace["Q_interval_Nm"][i,j],bounds=trace["q_bounds"][i,:,j],
                reason=trace["reason"][i,j],true_Qstep_Nm=raw.get("step_load_torque_Nm",raw["Q"])[i-1,j],
                observed_wet=bool(h["switch"][i-1,j]))
    if name=="inclined-W-C0":
        allowed=offline(h,estimator(model,"C3","edge"),.002,end=280)
        hidden={**h,"Q":np.full(len(h["t"]),-1.),"weight_used":np.zeros((len(h["t"]),4,2))}
        repeated=offline(hidden,estimator(model,"C3","edge"),.002,end=280)
        for key in allowed:
            np.testing.assert_array_equal(allowed[key],repeated[key])
        changed={**h,"rpm":h["rpm"].copy()}
        changed["rpm"][240,0] += 50
        altered=offline(changed,estimator(model,"C3","edge"),.002,end=280)
        assert not np.array_equal(allowed["Q_interval_Nm"][242],altered["Q_interval_Nm"][242])
        try:
            offline(h,estimator(model,"C3","edge"),.009,end=20)
        except ObservationTimeout:
            pass
        else:
            raise ValueError("stale observation did not fail")
    return stored, report[name]


def observer(source, replay, energy, output, existing_holdout=None):
    energy_report = read_json(energy)
    if (any(v["status"]!="passed" for v in energy_report["arms"].values())
            or sha256(energy.with_name("shaft.csv")) != energy_report["shaft_sha256"]):
        raise ValueError("S06 energy evidence not accepted")
    output.mkdir(parents=True)
    root = Path.cwd()
    cases = {}
    for name in ("inclined-W-C0","CW15"):
        path = replay/name/"native.npz"
        trial = read_json(replay/"replay.json")["trials"][name]
        assert sha256(path)==trial["native_sha256"]
        with np.load(path,allow_pickle=False) as native:
            cases[name] = (dict(native),sha256(path),False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        waves = [(15,"joint"),(16,"W"),(17,"W"),(18,"W"),(19,"W")]
        jobs = {f"{arm}{seed}":pool.submit(historical_wave,root,seed,arm,output/"holdout",existing_holdout)
                for seed,arm in waves}
        for name,job in jobs.items():
            raw,digest = job.result()
            cases[name]=(raw,digest,True)
    stored, report = {}, {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={name:pool.submit(observe_case,root,name,*case) for name,case in cases.items()}
        for name,job in jobs.items():
            arrays,report[name]=job.result()
            stored.update(arrays)
            print("observer",name,"complete",flush=True)
    np.savez_compressed(output/"observations.npz",**stored)
    write(output/"observer.json",dict(command=sys.argv,settings=STEERING,cases=report,
        gate_passed=True,energy_sha256=sha256(energy),arrays_sha256=sha256(output/"observations.npz"),
        resumed_delay_005=True,future_rejected=True,hidden_input_isolation=True,
        scope="offline nominal load evidence; torque does not directly measure thrust"))


def metrics(h, model, result, evidence):
    t=h["t"]
    dt=np.diff(t)
    position=h["position_world_m"]
    tilt=np.arccos(np.clip(1-2*np.sum(h["quaternion_wxyz"][:,1:3]**2,axis=1),-1,1))
    last=t>=t[-1]-1.
    error=position[:,2]-h["reference_position_world_m"][:,2]
    switches = np.asarray(evidence["switch"],dtype=bool)
    changed=np.flatnonzero(np.any(~switches,axis=1))
    weights=h["command_curve_weights"]
    first=np.flatnonzero(np.any((weights[...,0]<.95)&switches,axis=1))
    target=h["command_target_rpm"]
    acceptance=result.report.acceptance or {}
    checks=dict(complete=result.status=="complete" and len(t)==model.clock.intervals+1,
        scenario_pass=acceptance.get("passed",False),
        terminal_error=abs(error[-1])<.025,
        last_second_dry=bool(np.all(h["disk_min_clearance_m"][last]>0)),
        last_second_height=bool(np.all(abs(error[last])<=.05)),
        last_second_speed=bool(np.all(abs(h["velocity_world_mps"][last,2])<=.10)),
        last_second_tilt=bool(np.all(tilt[last]<=np.deg2rad(10))))
    return dict(checks=checks,passed=all(checks.values()),final_height_m=position[-1,2],
        final_error_m=error[-1],peak_tilt_deg=np.rad2deg(tilt.max()),
        last_second_tilt_deg=np.rad2deg(tilt[last].max()),last_second_speed_mps=abs(h["velocity_world_mps"][last,2]).max(),
        first_unloading_s=None if not first.size else t[first[0]],
        first_dry_switch_s=None if not changed.size else t[changed[0]],
        unloading_lead_s=None if not first.size or not changed.size else t[changed[0]]-t[first[0]],
        last_second_height_error_m=abs(error[last]).max(),
        peak_thrust_gap_N=np.max((h["command_target_thrust_N"]-h["T"]).sum(axis=1)),
        max_rpm_jump=np.max(abs(np.diff(target,axis=0)),initial=0.),
        final_thrust_gap_N=(h["command_target_thrust_N"][-1]-h["T"][-1]).sum(),
        integral_limit_s=dt @ (h["priority_integrals_m_s"][:-1,2]>=1.),
        saturated_s=dt @ np.any(h["command_limited"][:-1],axis=1),scenario_checks=acceptance.get("checks",{}),
        crossings=acceptance.get("crossings",{}))


def control_trial(root,output,plant,mode,prior,antiwindup=False):
    base=inclined_model(root,plant)
    label=f"{plant}-{mode}-{prior}"+("-antiwindup" if antiwindup else "")
    dest=output/label
    dest.mkdir()
    system=None if mode=="C0" else estimator(base,mode,prior)
    model=base if system is None else replace(base,load_estimator=system,
        freeze_positive_integral=antiwindup,model_digest=hashlib.sha256(
            f"{base.model_digest}/{mode}/{prior}/{antiwindup}/{STEERING}".encode()).hexdigest())
    debug={"switch":[]}
    for key in DIAGNOSTICS:
        debug[key]=[]

    def capture(view):
        if view.observation is None:
            raise ValueError("nominal zero-delay trial did not receive observation")
        debug["switch"].append(view.observed_wet_switch)
        if view.load_evidence is not None:
            for key,value in zip(DIAGNOSTICS,view.load_evidence,strict=True):
                debug[key].append(value)

    result=simulate(model,on_sample=capture)
    if result.history is None or result.status!="complete":
        return dict(status=result.status,failure=str(result.report.failure))
    fields=result.history.describe()["fields"]
    h={key:result.history[key] for key in fields}
    np.savez_compressed(dest/"native.npz",**h,**{f"observer_{k}":np.asarray(v) for k,v in debug.items() if len(v)})
    write(dest/"initial.json",checkpoint_snapshot(result.initial_checkpoint))
    initial_identity=hashlib.sha256((dest/"initial.json").read_bytes().split(b'"state":',1)[1]).hexdigest()
    record=dict(metrics(h,model,result,debug),plant_digest=base.model_digest,initial_state_sha256=initial_identity,
                control_digest=model.model_digest,policy=mode,prior=prior,antiwindup=antiwindup,
                native_sha256=sha256(dest/"native.npz"),initial_sha256=sha256(dest/"initial.json"),
                manifest=result.manifest)
    write(dest/"trial.json",record)
    print(label,record["final_height_m"],record["passed"],flush=True)
    return record


def closed(observer_path, output):
    evidence=read_json(observer_path)
    if not evidence["gate_passed"] or evidence["arrays_sha256"]!=sha256(observer_path.with_name("observations.npz")):
        raise ValueError("S07 observer gate is not satisfied")
    output.mkdir(parents=True)
    cases=[(plant,mode,prior,anti) for plant in ("quasi","coupled") for mode,prior,anti in (
        ("C0","none",False),("C1","edge",False),("C1","disk",False),
        ("C3","edge",False),("C3","disk",False),("C3","edge",True))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={case:pool.submit(control_trial,Path.cwd(),output,*case) for case in cases}
        rows={"/".join(map(str,case)):job.result() for case,job in jobs.items()}
    pairs={}
    for plant,expected in (("quasi",-.08074),("coupled",-.08190)):
        baseline=rows[f"{plant}/C0/none/False"]
        cohorts={k:v for k,v in rows.items() if k.startswith(plant+"/")}
        assert abs(baseline["final_height_m"]-expected)<1e-4
        assert all(v.get("plant_digest")==baseline["plant_digest"] for v in cohorts.values())
        assert all(v.get("initial_state_sha256")==baseline["initial_state_sha256"] for v in cohorts.values())
        edge=cohorts[f"{plant}/C3/edge/False"]["passed"]
        disk=cohorts[f"{plant}/C3/disk/False"]["passed"]
        pairs[plant]=dict(edge_passed=edge,disk_passed=disk,prior_dependent=edge and not disk,
                          baseline_stagnation=True,plant_digest=baseline["plant_digest"])
    write(output/"inclined.json",dict(command=sys.argv,trials=rows,observer_sha256=sha256(observer_path)))
    write(output/"control-pairs.json",dict(command=sys.argv,pairs=pairs,
        passed=all(p["disk_passed"] for p in pairs.values()),
        inclined_sha256=sha256(output/"inclined.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    for name,args in (("observe",("source","replay","energy","output")),("closed",("observer_path","output"))):
        sub=modes.add_parser(name)
        for arg in args:
            sub.add_argument(arg,type=Path)
        if name=="observe":
            sub.add_argument("--existing-holdout",type=Path)
    options=vars(parser.parse_args())
    {"observe":observer,"closed":closed}[options.pop("mode")](**options)
