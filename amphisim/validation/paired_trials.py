"""Paired nominal-control sensitivity trials on a fixed theory table."""

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.types import BodyState
from amphisim.motor import advance
from amphisim.propeller import blade_film, near_water
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.prescribed import evaluate_prescribed
from amphisim.validation.convergence import event_rows, impulse
from amphisim.validation.sensitivity import run_trial


DRIVE_FACTORS = {
    "kv_rpm_per_V": (.9,1.1), "winding_resistance_ohm": (.8,1.2), "no_load_current_A": (.8,1.2),
    "shaft_inertia_kg_m2": (.8,1.2), "battery_resistance_ohm": (.8,1.2), "open_circuit_voltage_V": (.9,.95),
    "esc_gain": (.9,.95), "current_limit_A": (.9,.95),
}
FACTORS = {**DRIVE_FACTORS, "thrust_air_N": (.9,1.1), "torque_air_Nm": (.9,1.1),
    "thrust_water_N": (.9,1.1), "torque_water_Nm": (.9,1.1),
}


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_ready(value),ensure_ascii=False,allow_nan=False,indent=2))
    temporary.replace(path)


def check_factor(nominal, trial, request):
    controller = nominal.manifest()["propulsion_sides"]["controller"]
    sides = trial.manifest()["propulsion_sides"]
    if sides["controller"] != controller:
        raise ValueError("controller changed in plant trial")
    factor = request["factor"] if request else None
    multiplier = request["multiplier"] if request else 1
    for group in ("motor","battery"):
        for name, base in controller[group].items():
            expected = base * multiplier if name == factor else base
            if sides["plant"][group][name] != expected:
                raise ValueError(f"unexpected change to {name}")
    for name in ("thrust_N","torque_Nm"):
        for i, medium in enumerate(("air","water")):
            field = name.replace("_","_"+medium+"_")
            row = getattr(nominal.propeller_map.table,name)[i]
            expect = row * multiplier if field == factor else row
            np.testing.assert_array_equal(getattr(trial.propeller_map.table,name)[i],expect)
    np.testing.assert_array_equal(nominal.propeller_map.table.rpm_grid,trial.propeller_map.table.rpm_grid)


def summarize_trial(archive, report):
    meta = json.loads((archive/"config.json").read_text())
    resolved = meta["resolved_config"]
    failure = meta.get("failure") or {}
    if report.get("archive_failure") or failure.get("phase") == "archive":
        raise OSError(str(failure))
    status = ("complete" if report["status"] == "complete" else
              "trim_failed" if failure.get("error_type") == "TrimError" else "numerical_failure")
    if status == "complete" and (report.get("solver_healthy") is False or
            report["checks"].get("numerical_health") is False):
        status = "numerical_failure"
    result = {"status":status,"failure":failure,"passed":report["passed"],"checks":report["checks"],
              "stability":report.get("stability"),"events":report["crossings"],"trim":meta["trim"],
              "sides":resolved["propulsion_sides"],"clock":{k:meta["runtime"][k] for k in
              ("dt_s","duration_s","wake_period_s","control_period_s")}, "wave_components":meta["wave_components"]}
    if status != "complete":
        return result
    with np.load(archive/"history.npz") as h:
        t, pos, q = h["t"],h["position_world_m"],h["quaternion_wxyz"]
        ids = resolved["rotor_ids"] if "rotor_ids" in resolved else meta["rotor_ids"]
        direction = resolved["scenario"]["crossing"]
        events = event_rows(report)
        target = resolved["scenario"]["reference"]["target_z_m"]
        result["metrics"] = {"final_height_error_m":abs(pos[-1,2]-target),
            "minimum_bus_V":h["bus"].min(),"peak_tilt_deg":np.rad2deg(np.arccos(np.clip(
                1-2*np.sum(q[:,1:3]**2,axis=1),-1,1))).max(),
            "limited_s": np.diff(t)[h["current_limited"][:-1].any(axis=1)].sum()}
        ticks = h["control_updated"]
        for i, rotor in enumerate(ids):
            if ticks.any():
                result["metrics"][rotor+".mean_rpm_error"] = (h["rpm"][ticks,i]-h["command_rpm"][ticks,i]).mean()
            center = events.get((rotor,"local",direction,1))
            for channel in ("T","Q","I"):
                values = h[channel][:,i]
                result["metrics"][rotor+"."+channel+"_peak"] = np.max(abs(values))
                if channel != "I":
                    result["metrics"][rotor+"."+channel+"_impulse"] = None if center is None else impulse(t,values,center)
    return json_ready(result)


def one(inputs, output, identity, scenario, factor, scale):
    name = f"{scenario}-{factor or 'nominal'}-{scale:g}"
    destination = output/name
    request = None if factor is None else {"factor":factor,"multiplier":scale}
    signature = {"inputs":identity,"scenario":scenario,"request":request}
    if destination.exists():
        saved = json.loads((destination/"trial.json").read_text())
        if saved["signature"] != signature:
            raise ValueError(f"trial identity mismatch: {name}")
        return saved
    cfg = ScenarioResolver(inputs).resolve(scenario)
    nominal = prepare(cfg,inputs)
    trial = prepare(cfg,inputs,plant_trial=request)
    check_factor(nominal,trial,request)
    with TemporaryDirectory(dir=output,prefix="pending-") as tmp:
        staged = Path(tmp)/"trial"
        archive = staged/"archive"
        staged.mkdir()
        _, report = run_trial(scenario,inputs,archive,request,{"recording":{"level":"full","plots":False}})
        if report["status"] == "parameter_error":
            raise ValueError(str(report))
        result = summarize_trial(archive,report)
        result.update(signature=signature,archive=name+"/archive")
        write(staged/"trial.json",result)
        staged.rename(destination)
    return result


def differences(base, trial):
    before, after = base.get("metrics",{}), trial.get("metrics",{})
    metric = {k:None if after.get(k) is None or before.get(k) is None else after[k]-before[k]
              for k in before.keys() | after.keys()}
    a,b = (event_rows({"crossings":item["events"]}) for item in (base,trial))
    events = [{"key":key,"delta_s":b[key]-a[key] if key in a and key in b else None,
               "nominal_s":a.get(key),"trial_s":b.get(key)} for key in sorted(a.keys()|b.keys())]
    valid = all(x["status"] == "complete" for x in (base,trial))
    tracking = ("height_tracking","horizontal_tracking","horizontal_drift","final_height",
                "stable_final_second","final_horizontal_error")
    def task_verdict(item):
        checks = [item["checks"][key] for key in tracking if key in item["checks"]]
        return all(checks) if checks else None
    nominal_verdict, trial_verdict = task_verdict(base), task_verdict(trial)
    return {"signed_delta":metric,"events":events,"trim_failed":trial["status"]=="trim_failed",
            "interpretable":base["status"]=="complete" and (valid or trial["status"]=="trim_failed"),
            "flip":(nominal_verdict != trial_verdict) if valid and None not in (nominal_verdict,trial_verdict) else None,
            "run_pass_flip":(base["passed"] != trial["passed"]) if valid else None,
            "stability_flip":(base["stability"] != trial["stability"]) if valid else None}


def ranking(by_factor):
    rows = []
    for factor in FACTORS:
        data = [x for x in by_factor.get(factor,[]) if x["interpretable"]]
        if not data:
            continue
        increase = [x["signed_delta"]["final_height_error_m"] for x in data
                    if x["signed_delta"].get("final_height_error_m") is not None]
        rows.append((factor,any(x["trim_failed"] for x in data),any(x["flip"] for x in data),
                     max(increase,default=None)))
    return sorted(rows,key=lambda x:(x[1],x[2],-np.inf if x[3] is None else x[3]),reverse=True)


def open_loop(inputs):
    cfg = ScenarioResolver(inputs).resolve("still_exit")
    model = prepare(cfg,inputs)
    state, trim = initialize(model)
    speed, duty = state.shaft_speed_radps,state.duty
    rpm = speed * (60/(2*np.pi))
    radius = model.propeller_map.params.D/2
    t = np.arange(401)*.001
    h = np.interp(t,[0,.05,.125,.127,.128,.129,.2,.25,.324,.325,.326,.328,.4],
                  [-2*radius,-2*radius,0,.004999,.005,.005001,2*radius,2*radius,.005001,.005,.004999,0,-2*radius])
    bodies = [BodyState([0,0,z-model.geometry.hub_arm_B[0,2]], [0,0,v], [1,0,0,0],[0,0,0])
              for z,v in zip(h,np.gradient(h,t))]
    prescribed = {}
    for strategy in ("edge","linear"):
        samples,_ = evaluate_prescribed(model,model.wet_step.curve,t,bodies,np.broadcast_to(rpm,(len(t),4)),
                                        strategy=strategy,initial_reference_rpm=rpm)
        thrust = np.array([s.loads.T_N for s in samples])
        torque = np.array([s.loads.Q_Nm for s in samples])
        prescribed[strategy] = {"t_s":t,"clearance_m":h,"rpm":rpm,"T_N":thrust,"Q_Nm":torque,
            "weights":[s.loads.used for s in samples],
            "T_impulse_Ns":np.trapz(thrust,t,axis=0),"Q_impulse_Nms":np.trapz(torque,t,axis=0)}
    water_model = prepare(ScenarioResolver(inputs).resolve("spectrum_coupled_exit"),inputs)
    water = water_model.wet_step.water
    air = model.propeller_map.lookup(rpm,"air")
    wetness = None
    increments = []
    # Only the prescribed kinematics are reused here. Each correction is evaluated
    # on the same edge-law weights to separate its increment from a motor response.
    for z,weights in zip(h,prescribed["edge"]["weights"]):
        wet = np.full(4,np.clip((model.propeller_map.params.band_m-z)/(2*model.propeller_map.params.band_m),0,1))
        correction = near_water.evaluate(water.near,background_clearance_m=z,radius_m=radius,
            air_thrust_N=air.T_N,air_torque_Nm=air.Q_Nm,wet_fraction=wet,
            thrust_water_weight=weights[:,0],torque_water_weight=weights[:,1])
        film = blade_film.evaluate(water.blade,wetness,wet,speed,z,weights[:,1],air.Q_Nm,0.,
            radius=radius,band=model.propeller_map.params.band_m,density=model.propeller_map.water_density_kg_m3,
            dt_s=.001)
        wetness = film.next_wetness
        increments.append({"near_only_T_N":correction.thrust_increment_N,"near_only_Q_Nm":correction.torque_increment_Nm,
                           "film_only_J_kg_m2":film.inertia_kg_m2,"film_only_Q_Nm":film.torque_Nm})
    prescribed["individual_increments"] = increments
    drives = {}
    for field, levels in [(None,(1,)),*DRIVE_FACTORS.items()]:
        for scale in levels:
            request = None if field is None else dict(factor=field,multiplier=scale)
            variant = prepare(cfg,inputs,plant_trial=request)
            out = advance(duty,speed,trim.propeller_torque_Nm,model.clock.dt_s,variant.powertrain,variant.shaft_layout)
            drives[f"{field or 'nominal'}-{scale:g}"] = {"current_A":out.bus.I_A,"bus_V":out.bus.bus_V,
                "delta_speed_radps":out.shaft.omega_next_radps-speed}
    return {"prescribed":prescribed,"drive":{"initial_speed_radps":speed,"duty":duty,"single_step":drives}}


def study(inputs, output, workers, convergence):
    output.mkdir(parents=True,exist_ok=True)
    with (output/".sensitivity.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another sensitivity study owns this output directory") from error
        return _run_stages(inputs,output,workers,convergence)


def _run_stages(inputs,output,workers,convergence):
    resolution = json.loads((convergence/"convergence.json").read_text())
    if set(resolution) != {"dt","wake","grid_scale","disk_scale"}:
        raise ValueError("sensitivity requires a complete four-axis convergence study")
    files = [*sorted(inputs.glob("configs/**/*.json")),*sorted(inputs.glob("data/**/*.json")),
             inputs/"data/measurements/figure_samples.csv"]
    identity = sha256(json.dumps([(str(p.relative_to(inputs)),sha256(p.read_bytes()).hexdigest())
                                  for p in files]).encode()).hexdigest()
    code = Path(__file__).resolve().parents[1]
    identity = sha256((identity+"".join(sha256(p.read_bytes()).hexdigest() for p in sorted(code.rglob("*.py")))).encode()).hexdigest()
    header = {"model_and_inputs_sha256":identity,"factors":json_ready(FACTORS),
              "convergence_sha256":sha256((convergence/"convergence.json").read_bytes()).hexdigest()}
    header_path = output/"design.json"
    if header_path.exists() and json.loads(header_path.read_text()) != header:
        raise ValueError("sensitivity study identity differs from the committed design")
    write(header_path,header)
    write(output/"open_loop.json",open_loop(inputs))
    by_factor, ledger, comparisons = {}, [], {}
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:
        def stage(scenarios,factors):
            futures = []
            for scene in scenarios:
                for factor,levels in [(None,(1,)),*((f,FACTORS[f]) for f in factors)]:
                    for level in levels:
                        futures.append((scene,factor,level,pool.submit(one,inputs,output,identity,scene,factor,level)))
            nominal = {}
            for scene,factor,level,future in futures:
                item = future.result()
                ledger.append(item["archive"])
                if factor is None:
                    nominal[scene]=item
                else:
                    base = nominal[scene]
                    if base["clock"] != item["clock"] or base["wave_components"] != item["wave_components"]:
                        raise ValueError("paired trials have mismatched clocks or waves")
                    diff = differences(base,item)
                    if scene == "hover" and factor in ("thrust_water_N","torque_water_Nm"):
                        if (item["status"] != "complete" or base["status"] != "complete" or item["checks"] != base["checks"]
                            or item["events"] != base["events"] or item["metrics"] != base["metrics"]):
                            raise ValueError("water-only variant changed pure air control")
                    comparisons[item["archive"]] = diff
                    if scene in ("hover","still_exit"):
                        by_factor.setdefault(factor,[]).append(diff)
                print(item["archive"],item["status"],flush=True)
        stage(("hover","still_exit"),FACTORS)
        ordered = ranking(by_factor)
        stage(("still_entry","spectrum_coupled_exit"),[row[0] for row in ordered[:2]])
    write(output/"sensitivity.json",{"inputs":identity,"trials":ledger,"ranking":ordered,"comparisons":comparisons,
        "first_measurement":ordered[0][0] if ordered else None,"scope":"tested one-factor set only",
        "unresolved_resolution_metrics":{key:item["unresolved"] for key,item in resolution.items()},
        "resolution_scope":"nominal full spectrum at fixed 2 ms control; not a bound on perturbed trials",
        "interactions":"not tested"})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",required=True,type=Path)
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--convergence",required=True,type=Path)
    args=parser.parse_args()
    study(args.inputs.resolve(),args.output_dir.resolve(),args.workers,args.convergence)
