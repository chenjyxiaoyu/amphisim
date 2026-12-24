"""Closed-loop shallow recovery comparisons with one nominal controller."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_closed import make_model
from amphisim.validation.contact_control import read_json
from amphisim.validation.joint import Case, INCLINED, WAVE
from amphisim.validation.paired_trials import write
from amphisim.validation.shallow_inputs import capture_trial, source_identity
from amphisim.validation.shallow_matrix import config, endpoints, grid, metrics, write_csv


@dataclass(frozen=True)
class Pair(Case):
    law: str = ""
    depth: float = 1.
    shallow: float = .01
    coupled: bool = True

    @property
    def recovery(self):
        return config((self.law,self.depth,self.shallow)) if self.law else None


def plan(selection):
    conditions=[Pair(INCLINED,coupled=False),Pair(INCLINED),Pair(INCLINED,drive="V95"),
                Pair(INCLINED,drive="G95")]
    conditions.extend(Pair(WAVE,seed) for seed in (15,16,17,18,19))
    conditions.extend(Pair(WAVE,17,drive=drive) for drive in ("V90","G90","joint"))
    for condition in conditions:
        for p in [None,*selection]:
            yield variant(condition,p)
    for scene in ("hover","still_exit","still_entry"):
        for name in ("hub_curve","disk_shallow"):
            yield Pair(scene,policy=name,controller="PID")


def variant(condition,p):
    from dataclasses import replace
    if p is None:
        return condition
    law,depth,shallow=p
    return replace(condition,policy="disk_shallow",law=law,depth=depth,shallow=shallow)


def prepared(case):
    if case.controller=="PID":
        root=Path.cwd()
        cfg=ScenarioResolver(root).resolve(case.scene,overrides={"contact_model":case.policy})
        return prepare(cfg,root),None
    plant=None
    arm="W"
    if case.drive in ("V90","V95","G90","G95"):
        plant=dict(factor="open_circuit_voltage_V" if case.drive[0]=="V" else "esc_gain",
                   multiplier=int(case.drive[1:])/100)
    elif case.drive=="joint":
        arm="joint"
    root=Path.cwd()
    common=make_model(root,case.scene,"W",case.us/1e6,case.scale,case.seed,coupled=case.coupled)
    model=make_model(root,case.scene,arm,case.us/1e6,case.scale,case.seed,coupled=case.coupled,
                     contact_model=case.policy,recovery=case.recovery,plant=plant)
    for key in ("controller","observations","controller_id","background_wave","control_clock"):
        if model.manifest().get(key)!=common.manifest().get(key):
            raise ValueError(f"closed-loop pairing changed {key}")
    return model,initialize(common)[0]


def crossing_fields(acceptance, scene):
    """Keep missing checks distinct from failed checks and independent event evidence."""
    values = {}
    flags = []
    direction = "entry" if scene == "still_entry" else "exit"
    for surface in ("background", "local"):
        key = surface + "_crossing"
        raw = acceptance.get("checks", {}).get(key)
        events = acceptance.get("crossings", {}).get(surface, {})
        rebuilt = None
        ids = ["M1", "M2", "M3", "M4"]
        if scene != "hover" and all(isinstance(events.get(m), list) for m in ids):
            rebuilt = all(any(e["direction"] == direction and e["rotor_id"] == m
                              for e in events[m]) for m in ids)
        values[key] = raw
        values[key + "_events"] = rebuilt
        values[key + "_conflict"] = None if None in (raw, rebuilt) else raw != rebuilt
        flags.append(raw if isinstance(raw, bool) else None)
    values["crossing"] = ("not_applicable" if scene == "hover" else
                          None if None in flags else all(flags))
    return values


def summarize(case,folder,record):
    row=dict(asdict(case),key=case.label,status=record["status"],numerical_healthy=False,passed=False)
    if record["status"]!="complete":
        return dict(row,failure=record.get("failure"))
    with np.load(folder/"native.npz",allow_pickle=False) as native:
        h=dict(native)
    a=record["acceptance"]
    t=h["t"]
    stable=t>=t[-1]-1.
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(h["quaternion_wxyz"][:,1:3]**2,axis=1),-1,1)))
    error=h["position_world_m"][:,2]-h["reference_position_world_m"][:,2]
    healthy=(a.get("solver_healthy",True) and np.max(abs(h["bus_residual_V"]))<1e-8
             and np.max(abs(h["solve_residual"]))<=1e-10)
    checks=dict(a.get("checks",{}))
    load_metrics={}
    reentries=0
    if case.controller!="PID":
        dry=(h["disk_point_clearance_m"]>=0).all(axis=-1) if "disk_point_clearance_m" in h else (
             h["disk_min_clearance_m"]>=0)
        reentries=int(np.count_nonzero(dry[:-1]&~dry[1:]))
        if "air_T" in h:
            _,contrast=endpoints(h)
            direct=contrast*h["weight_used"]
            for j in range(4):
                for c,channel in enumerate(("T","Q")):
                    for field,value in metrics(t,direct[:,j,c],3.7,5.).items():
                        if field in ("peak","impulse"):
                            load_metrics[f"M{j+1}_{channel}_{field}"]=value
        checks.update(last_height=abs(error[-1])<.025,final_disk_side=bool(dry[stable].all()),
                      stable_height=np.max(abs(error[stable]))<=.05,
                      stable_vertical_speed=np.max(abs(h["velocity_world_mps"][stable,2]))<=.1,
                      stable_tilt=np.max(tilt[stable])<=10.)
    ref_difference=h.get("command_curve_weights")
    updates=h["control_updated"]
    estimate=0. if ref_difference is None or not updates.any() else float(
        np.max(abs(ref_difference[updates]-h["weight_used"][updates])))
    return dict(row,numerical_healthy=bool(healthy),passed=bool(healthy and a["passed"] and all(checks.values())),
        **crossing_fields(a,case.scene),
        last_height_error_m=float(error[-1]),peak_tilt_deg=float(tilt.max()),
        max_estimate_error=estimate,max_moment_Nm=float(np.max(np.linalg.norm(h["torque_body_Nm"],axis=1))),
        reentries=reentries,**load_metrics,
        limited_samples=int(np.count_nonzero(h.get("command_limited",h["current_limited"]))),
        failure=[key for key,value in checks.items() if not value],native=record["native"])


def run_one(args):
    out,case,identity=args
    folder=out/case.label
    path=folder/"trial.json"
    try:
        if path.exists():
            record=read_json(path)
            if (record.get("run_identity")!=identity or record["case"]!=asdict(case)
                    or sha256(folder/"native.npz")!=record["native"]
                    or sha256(folder/"initial.json")!=record["initial"]):
                raise ValueError("cannot reuse archived trial with changed identity")
        else:
            model,common=prepared(case)
            record=capture_trial(out,case,model=model,common=common,identity=identity)
        row=summarize(case,folder,record)
    except (ValueError,RuntimeError,AssertionError) as exc:
        row=dict(asdict(case),key=case.label,status="invalid",numerical_healthy=False,passed=False,failure=str(exc))
        if not path.exists():
            folder.mkdir(exist_ok=True)
            write(path,row)
    print(case.label,row["status"],row["passed"],flush=True)
    return row


def ranking_reversed(rows, indices, scene, seed, drive, shaft):
    from itertools import combinations
    base_drive = "joint" if scene==WAVE and seed==17 and drive=="joint" else "nominal"
    prefix=f"{scene}-{seed}-disk_shallow-load_aware-{base_drive}-"
    eligible={(rows[i]["law"],rows[i]["depth"],rows[i]["shallow"]):rows[i] for i in indices
              if rows[i]["law"]}
    by_metric=defaultdict(dict)
    for row in shaft:
        if not row["history"].startswith(prefix) or row["window"]!="common":
            continue
        key=(row["law"],float(row["depth"]),float(row["shallow"]))
        if key in eligible:
            for name in ("peak","impulse"):
                if row[name]:
                    by_metric[f'{row["rotor"]}_{row["channel"]}_{name}'][key]=float(row[name])
    for name,values in by_metric.items():
        for a,b in combinations(values,2):
            x,y=eligible[a].get(name),eligible[b].get(name)
            if x is not None and y is not None and (values[a]-values[b])*(x-y)<0:
                return True
    return False


def closed(selection_path,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    import csv
    shaft_path=selection_path.parent/"shaft.csv"
    with shaft_path.open() as stream:
        shaft=list(csv.DictReader(stream))
    combinations=read_json(selection_path)["combinations"]
    chosen=[tuple(item["parameters"]) for item in combinations]
    cases=list(plan(chosen))
    identity=dict(source=source_identity(),selection=sha256(selection_path))
    write(out/"plan.json",dict(identity=identity,cases=[asdict(case) for case in cases]))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        def batch(arms):
            return list(executor.map(run_one,((out,c,identity) for c in arms)))
        rows=batch(cases)
        write_csv(out/"closed.csv",rows)
        groups=defaultdict(list)
        for i,(case,row) in enumerate(zip(cases,rows,strict=True)):
            if case.controller!="PID" and row["numerical_healthy"]:
                groups[(case.scene,case.seed,case.drive,case.coupled)].append(i)
        extra=[]
        for (scene,seed,drive,coupled),indices in groups.items():
            if len({rows[i]["passed"] for i in indices})>1 or ranking_reversed(rows, indices, scene, seed, drive, shaft):
                extra.extend(variant(Pair(scene,seed,drive=drive,coupled=coupled),p)
                             for p in grid() if p not in chosen)
        rows.extend(batch(extra))
    write_csv(out/"closed.csv",rows)
    write(out/"failures.json",[row for row in rows if not row["passed"]])
    write(out/"refinement-plan.json",dict(trials=[row["key"] for row in rows if row["numerical_healthy"]],
                                          additional=[asdict(case) for case in extra]))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    closed(args.selection,args.output,args.workers)
