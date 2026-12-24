"""Compare adjacent resolutions without using mission outcomes as physical gates."""
from dataclasses import replace
import numpy as np

from amphisim.validation.contact_control import read_json
from amphisim.validation.divergence import investigate
from amphisim.validation.joint import clocks, WINDOWS
from amphisim.validation.joint_analysis import align
from amphisim.validation.paired_trials import write
from amphisim.validation.recovery_archive import components
from amphisim.validation.recovery_motion import measure
from amphisim.validation.shallow_closed import Pair
from amphisim.validation.shallow_inputs import verify_native, verify_samples
from amphisim.validation.shallow_matrix import write_csv


def snapshot(folder, memory=None):
    record = read_json(folder/"trial.json")
    case = Pair(**record["case"])
    if (folder.name!=case.label or record["clock"]["dt_s"]!=case.us/1e6 or
            record["point_count"]!=48*case.scale**2):
        raise ValueError("resolution mismatch")
    if memory is None:
        h = verify_native(folder,record)
    else:
        if record["status"]!="complete" or record["ids"]!=["M1","M2","M3","M4"]:
            raise ValueError("incomplete in-memory trial")
        h = verify_samples(memory,record)
    clocks(case,h)
    t = h["t"]
    loads = {}
    events = {}
    dry = h["disk_sample_min_clearance_m"]>=.005
    for j in range(4):
        rotor = f"M{j+1}"
        for surface in ("background","local"):
            events[rotor,surface] = record["acceptance"]["crossings"][surface][rotor]
        for label,mask in (("soft",dry[:,j]),("geometric",h["disk_sample_min_clearance_m"][:,j]>=0)):
            events[rotor,label] = [dict(direction="exit" if mask[i] else "entry",time_s=t[i])
                                   for i in np.flatnonzero(mask[1:]!=mask[:-1])+1]
    for c,direct,near,film in components(h):
        if case.law and np.any(direct[dry]):
            raise ValueError("dry direct load")
        parts = dict(air=h["air_"+c],direct=direct,residual=direct*dry,total=h[c])
        if "near_outside" in h:
            parts.update(near=near,near_outside=near*h["near_outside"])
        if c=="Q" and "blade_film_torque_Nm" in h:
            parts["film"] = film
        for part,y in parts.items():
            for j in range(4):
                for window,(a,b) in dict(full=(0.,np.nextafter(t[-1],np.inf)),**WINDOWS).items():
                    loads[f"M{j+1}",window,part,c] = measure(t,y[:,j],a,b)
    tilt = np.degrees(np.arccos(np.clip(1-2*np.sum(h["quaternion_wxyz"][:,1:3]**2,axis=1),-1,1)))
    fields = ("rpm","force_world_N","torque_body_Nm","omega_body_radps","quaternion_wxyz","position_world_m")
    return dict(case=case,events=events,loads=loads,tilt=tilt.max(),passed=record["acceptance"]["passed"],
                states={k:h[k][::1000//case.us] for k in fields})


def compare(a,b):
    keys = dict(coarse_key=a["case"].label,fine_key=b["case"].label,
                axis="time" if a["case"].us!=b["case"].us else "grid")
    events = [dict(**keys,rotor=r,surface=s,**align(seq,b["events"][r,s]))
              for (r,s),seq in a["events"].items()]
    rows = []
    for key,x in a["loads"].items():
        r,w,p,c = key
        y = b["loads"][key]
        for field in ("peak","impulse","trapezoid"):
            rows.append(dict(**keys,rotor=r,window=w,part=p,channel=c,metric=field,
                unit=("N" if c=="T" else "Nm")+("" if field=="peak" else " s"),
                **investigate(x[field],y[field],c,.05 if field=="peak" else .02),
                coarse_samples=x,fine_samples=y))
    final = np.linalg.norm(a["states"]["position_world_m"][-1]-b["states"]["position_world_m"][-1])
    tilt = abs(a["tilt"]-b["tilt"])
    states = dict(**keys,position_m=final,position_ok=final<=.005,tilt_deg=tilt,tilt_ok=tilt<=.5,
                  coarse_mission=a["passed"],fine_mission=b["passed"])
    for field,x in a["states"].items():
        delta = abs(x-b["states"][field])
        first = np.flatnonzero(delta.max(axis=1)>1e-12)
        states[field+"_first_s"] = first[0]*.001 if first.size else None
        states[field+"_max"] = delta.max(axis=0).tolist()
    return rows,events,states


def resolution(root,out):
    plan = read_json(out/"plan.json")
    coverage,rows,events,states = [],[],[],[]
    for spec in plan["requested"]:
        case = Pair(**spec)
        path = out/case.label
        available = (path/"trial.json").exists()
        coverage.append(dict(key=case.label,available=available))
        if not available:
            continue
        previous = replace(case,us=min(1000,2*case.us),scale=max(1,case.scale//2))
        source = root/"R05" if (previous.us,previous.scale)==(1000,1) else out
        loads,crossings,state = compare(snapshot(source/previous.label),snapshot(path))
        rows.extend(loads)
        events.extend(crossings)
        states.append(state)
    write_csv(out/"differences.csv",rows)
    write_csv(out/"events.csv",events)
    write_csv(out/"critical.csv",[e for e in events if not e["resolved"]])
    write_csv(out/"physics-checks.csv",states)
    write_csv(out/"coverage.csv",coverage)
    write(out/"refinement.json",dict(planned=len(coverage),verified=len(states),
        unresolved=sum(not r["stable"] for r in rows),critical=sum(not e["resolved"] for e in events),
        mission_flips=sum(s["coarse_mission"]!=s["fine_mission"] for s in states)))
