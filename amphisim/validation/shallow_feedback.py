"""Recorded-duty shallow recovery study with dynamically integrated shafts."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path

import numpy as np

from amphisim.validation.contact_control import read_json
from amphisim.validation.joint import WINDOWS
from amphisim.validation.paired_trials import write
from amphisim.validation.shallow_inputs import BASELINES, verify_native
from amphisim.validation.shallow_matrix import NOMINAL, endpoints, evaluate, grid, metrics, write_csv
from amphisim.validation.shallow_shaft import simulate_shafts, validate_energy, negative_controls


def shaft_arm(model,h,initial,parameters,scale,torque=None,near=True,film=True,zero=False):
    a,lo,cap,w,_=evaluate(model,h,parameters,scale,torque=torque,
                           initial=None if initial["medium"]["weights"] is None else
                           np.asarray(initial["medium"]["weights"]))
    if parameters==NOMINAL and scale==1. and torque is None:
        np.testing.assert_allclose(w,h["weight_used"],rtol=1e-12,atol=1e-12)
        w=h["weight_used"]
    y=simulate_shafts(model,h,w,near=near,film=film,zero_thickness=zero,initial_state=initial)
    energy=validate_energy(y,model)
    air, _ = endpoints_at_speed(model,y["rpm"])
    for channel,components in (("T",("direct_T","near_T")),("Q",("direct_Q","near_Q","film_Q"))):
        index=0 if channel=="T" else 1
        expected=air[...,index]+sum(y[key] for key in components)
        np.testing.assert_allclose(y[channel],expected,rtol=1e-12,atol=1e-12)
    return y,energy


def endpoints_at_speed(model,rpm):
    return endpoints({f"{medium}_{channel}":getattr(result,channel+unit)
                      for medium in ("air","water")
                      for result in (model.propeller_map.lookup(rpm,medium),)
                      for channel,unit in (("T","_N"),("Q","_Nm"))})


def rows_for(y,name,parameters):
    t=y["t"]
    rows=[]
    for r,rotor in enumerate(("M1","M2","M3","M4")):
        for c in ("T","Q"):
            for window,(start,stop) in dict(full=(0.,np.nextafter(t[-1],np.inf)),**WINDOWS).items():
                components = ("direct", "total", "near") if c=="T" else ("direct", "total", "near", "film")
                for kind in components:
                    field=c if kind=="total" else f"{kind}_{c}"
                    rows.append(dict(history=name,law=parameters[0],depth=parameters[1],shallow=parameters[2],
                        rotor=rotor,channel=c,window=window,kind=kind,
                        **metrics(t,y[field][:,r],start,stop)))
    return rows


def summarize_energy(y,energy,h,model):
    different=np.argwhere(~np.isclose(y["rpm"],h["rpm"],atol=1e-12,rtol=1e-12))
    duration=np.diff(y["t"])
    limited=np.abs(y["effective_duty"][:-1]-y["duty"][:-1])>1e-12
    net=(y["shaft_drive_Nm"]-y["step_load_torque_Nm"]+y["shaft_stop_Nm"])[:-1]
    return dict(channels=energy["channels"],momentum_residual_max=float(np.max(abs(energy["momentum_error_Nms"]))),
                bus_residual_max=float(np.max(abs(y["bus_residual_V"]))),
                first_speed_divergence=None if not different.size else different[0].tolist(),
                limited_seconds=duration@limited,net_torque_peak_Nm=np.max(abs(net),axis=0),
                momentum_change_Nms=duration@net,film_transport="unidentified")


def run_case(args):
    frozen,case,parameters,scale,channel,near,film,zero=args
    from amphisim.validation.joint import model_for
    folder=frozen/case.label
    record=read_json(folder/"trial.json")
    h=verify_native(folder,record)
    initial=read_json(folder/"initial.json")["state"]
    model=model_for(case)
    y,energy=shaft_arm(model,h,initial,parameters,scale,channel,near,film,zero)
    nominal=parameters==NOMINAL and scale==1 and channel is None and near and film and not zero
    if nominal:
        for key in ("rpm","T","Q","bus","I","Ibat","step_load_torque_Nm","effective_shaft_inertia_kg_m2"):
            np.testing.assert_allclose(y[key],h[key],rtol=1e-12,atol=1e-12,err_msg=key)
    report=summarize_energy(y,energy,h,model)
    if channel is not None:
        baseline=evaluate(model,h,NOMINAL,scale)[3]
        crossed=evaluate(model,h,parameters,scale,torque=channel)[3]
        _,contrast=endpoints(h)
        if parameters==NOMINAL:
            np.testing.assert_array_equal((crossed*contrast)[...,0],(baseline*contrast)[...,0])
        if channel==NOMINAL:
            np.testing.assert_array_equal((crossed*contrast)[...,1],(baseline*contrast)[...,1])
        report["fixed_rpm_channel_isolation"]="passed"
    if nominal:
        report["negative_controls"]=negative_controls(y,model)
    return rows_for(y,case.label,parameters),report


def select(fixed,shaft):
    candidates=set(grid())
    by_key=defaultdict(lambda: defaultdict(dict))
    for stage,rows in (("fixed",fixed),("shaft",shaft)):
        for row in rows:
            if (row["history"]=="H15" or row["kind"]!="direct"
                    or (stage=="fixed" and float(row["memory"])!=1)):
                continue
            for measure in ("peak","impulse"):
                if row[measure] not in ("",None):
                    key=tuple(row[k] for k in ("history","rotor","channel","window"))+(measure,)
                    parameters=(row["law"],float(row["depth"]),float(row["shallow"]))
                    if parameters not in candidates:
                        continue
                    by_key[key][stage][parameters]=float(row[measure])
    reasons=defaultdict(list)
    for law in ("power-1","power-2","smoothstep"):
        reasons[(law,1.,.01)].append(dict(reason="mandatory"))
    for key,stages in by_key.items():
        for stage,values in stages.items():
            for direction,choose in (("min",min),("max",max)):
                extent=choose(values.values())
                ties=sorted(k for k,v in values.items() if v==extent)
                reasons[ties[0]].append(dict(key=key,stage=stage,reason=direction,ties=ties))
        f,s=stages["fixed"],stages["shaft"]
        reversals=[]
        for a,b in combinations(sorted(f.keys()&s.keys()),2):
            df,ds=f[a]-f[b],s[a]-s[b]
            if df*ds<0:
                reversals.append((abs(df)+abs(ds),a,b))
        if reversals:
            highest=max(x[0] for x in reversals)
            ties=sorted(x[1:] for x in reversals if x[0]==highest)
            for a in ties[0]:
                reasons[a].append(dict(key=key,reason="rank_reversal",ties=ties))
    return [dict(parameters=key,reasons=reasons[key]) for key in sorted(reasons)]


def guarded(args):
    try:
        return run_case(args),None
    except (ValueError,AssertionError,RuntimeError) as exc:
        return None,str(exc)


def feedback(frozen,fixed,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    main_runs=[(frozen,c,p,1.,None,True,True,False) for c,p in product(BASELINES,grid())]
    shaft,energy,failures,channels=[],[],[],[]
    progress=out/"progress"
    progress.mkdir(exist_ok=True)
    def consume(executor,work,kind):
        for args,(answer,error) in zip(work,executor.map(guarded,work),strict=True):
            _,case,p,m,q,near,film,zero=args
            key=dict(history=case.label,parameters=p,memory=m,torque=q,near=near,film=film,zero_thickness=zero)
            if error is not None:
                failures.append(dict(key,error=error))
            else:
                rows,report=answer
                energy.append(dict(key,**report))
                if kind=="main":
                    shaft.extend(rows)
                else:
                    channels.extend(dict(row,memory=m,torque=q,near=near,film=film,zero_thickness=zero) for row in rows)
            label="-".join(map(str,(case.label,p,m,q,near,film,zero)))
            write(progress/f"{label}.json",dict(key,status="invalid" if error else "complete",
                                                failure=error,energy=None if error else report))
            print("shaft",kind,case.label,p,m,q,"invalid" if error else "complete",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        consume(executor,[args for args in main_runs if args[2]==NOMINAL],"main")
        if failures:
            write(out/"energy.json",dict(trials=energy,failures=failures))
            raise ValueError("nominal fixed-duty reproduction failed")
        consume(executor,[args for args in main_runs if args[2]!=NOMINAL],"main")
        with (fixed/"fixed.csv").open() as stream:
            selection=select(list(csv.DictReader(stream)),shaft)
        write_csv(out/"shaft.csv",shaft)
        write(out/"selection.json",dict(combinations=selection,invalid=failures,
                                        covered_main=len(energy),planned_main=len(main_runs)))
        diagnostics=[]
        for case,item in product(BASELINES,selection):
            p=tuple(item["parameters"])
            diagnostics.extend((frozen,case,p,m,None,True,True,False) for m in (.5,2.))
            if p!=NOMINAL:
                diagnostics.extend([(frozen,case,p,1.,NOMINAL,True,True,False),
                                    (frozen,case,NOMINAL,1.,p,True,True,False)])
            diagnostics.extend((frozen,case,p,1.,None,n,f,z) for n,f,z in
                               ((True,False,False),(False,True,False),(False,False,False),(True,True,True)))
        consume(executor,diagnostics,"diagnostic")
    write_csv(out/"channels.csv",channels)
    write(out/"energy.json",dict(trials=energy,failures=failures))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("frozen","fixed","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=8)
    values=parser.parse_args()
    feedback(values.frozen,values.fixed,values.out,values.workers)
