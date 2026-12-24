"""Analyze native joint trials without dropping failed or unpaired arms."""
import csv
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np

from amphisim.validation.contact_baseline import TABLE, sha256
from amphisim.validation.contact_closed import WAVE
from amphisim.validation.contact_control import integrate, read_json, scan
from amphisim.validation.contact_evidence import historical_refinement, window
from amphisim.validation.divergence import investigate
from amphisim.validation.joint import Case, gates, model_for
from amphisim.validation.paired_trials import write

WINDOWS = {"common":(3.7,5.), "tail":(3.820,3.934), "challenge":(5.265,5.465)}
CELLS = (("legacy","C0"), ("shallow","C0"), ("legacy","C3"), ("shallow","C3"))


def align(a,b):
    same = [e["direction"] for e in a] == [e["direction"] for e in b]
    delta = [y["time_s"]-x["time_s"] for x,y in zip(a,b)] if same else None
    ambiguous = same and any(sum(x["direction"]==y["direction"] and
        abs(x["time_s"]-y["time_s"])<=.002 for y in right)>1
        for left,right in ((a,b),(b,a)) for x in left)
    return dict(raw=[a,b],delta_s=delta,ambiguous=ambiguous,
                resolved=same and not ambiguous and all(abs(t)<=.002 for t in delta))


def direction(a,b,c,d,stable):
    if stable and (b-a)*(d-c)>0 and min(abs(b-a),abs(d-c))>max(abs(c-a),abs(d-b)):
        return 1 if b>a else -1
    return None


def interaction(values):
    if len(values)!=4 or None in values:
        return None
    a,b,c,d = values
    return (d-c)-(b-a)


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


def compare_metric(key,a,b):
    if key in ("height","tilt"):
        return abs(a-b) <= (.005 if key=="height" else .5)
    _,_,field,measure = key.split("/")
    if measure=="time":
        return None  # No peak-time acceptance tolerance was specified.
    return investigate(a,b,field,.05 if measure=="peak" else .02)["stable"]


def refinement(a,b):
    events = {}
    for key,seq in a["events"].items():
        other = b["events"][key]
        match = align(seq,other)
        match["reentries"] = [sum(e["direction"]=="entry" for e in s[1:]) for s in (seq,other)]
        match["loads"] = []
        if match["resolved"]:
            for x,y in zip(seq,other,strict=True):
                match["loads"].append({field:{k:investigate(x["loads"][field][k],y["loads"][field][k],
                    field,.05 if k=="peak" else .02) for k in ("peak","impulse","impulse_left_hold")}
                    for field in ("T","Q")})
        events[key] = match
    position = float(np.linalg.norm(np.subtract(a["position"],b["position"])))
    delta = {k:b["values"][k]-v for k,v in a["values"].items()}
    stable = {k:compare_metric(k,v,b["values"][k]) for k,v in a["values"].items()}
    return dict(position_m=position,position_ok=position<=.005,events=events,delta=delta,stable=stable,
                task=[a["passed"],b["passed"]],checks=[a["checks"],b["checks"]])


def finer(c):
    if c.scale==1 and c.us>250:
        yield "time",replace(c,us=c.us//2)
    if c.scale==1 and c.us==1000 and c.controller!="PID":
        yield "disk",replace(c,scale=2)


def contrasts(c):
    if c.controller=="PID":
        if c.drive!="nominal":
            yield "negative",replace(c,drive="nominal")
        return
    if c.delay_ms:
        yield "delay",replace(c,delay_ms=0)
    if c.drive!="nominal":
        yield "drive",replace(c,drive="nominal")
        if c.drive=="joint":
            yield "added_voltage_drop",replace(c,drive="G90")
            yield "added_gain_drop",replace(c,drive="V90")
    if (c.drive=="nominal" and not c.delay_ms) or c.seed==17:
        if c.policy!="legacy":
            yield "policy",replace(c,policy="legacy")
        if c.controller!="C0":
            yield "controller",replace(c,controller="C3" if c.controller=="C3anti" else "C0")


def valid(rows,*cases):
    first = rows[cases[0].label]
    return all(rows[c.label]["status"]=="healthy" and rows[c.label]["initial"]==first["initial"]
               for c in cases)


def analyze(rows,cases):
    comparisons, pairs, groups = {}, [], []
    for c in cases:
        for axis,f in finer(c):
            if valid(rows,c,f):
                comparisons[c.label+"/"+axis] = refinement(rows[c.label],rows[f.label])
        if c.controller=="C0" and c.policy=="legacy":
            cells = [replace(c,policy=p,controller=k) for p,k in CELLS]
            ids = [cell.label for cell in cells]
            group = dict(cells=ids,interaction=None)
            if valid(rows,*cells):
                group["interaction"] = {k:interaction([rows[i]["values"][k] for i in ids])
                                        for k in rows[ids[0]]["values"]}
                group["tasks"] = [rows[i]["passed"] for i in ids]
            groups.append(group)
    for b in cases:
        for factor,a in contrasts(b):
            pair = dict(a=a.label,b=b.label,factor=factor,valid=valid(rows,a,b))
            pairs.append(pair)
            if not pair["valid"]:
                pair["reason"] = "missing, unhealthy or incompatible initial state"
                continue
            x,y = rows[a.label],rows[b.label]
            pair["task"] = [x["passed"],y["passed"]]
            pair["delta"] = {k:y["values"][k]-v for k,v in x["values"].items()}
            if factor=="negative":
                pair["identical"] = x["native"]==y["native"]
            for (axis,c),(_,d) in zip(finer(a),finer(b),strict=True):
                if not valid(rows,c,d) or not valid(rows,a,c) or not valid(rows,b,d):
                    continue
                left,right = (comparisons[q.label+"/"+axis] for q in (a,b))
                trends = {}
                for k in pair["delta"]:
                    stable = left["stable"][k] and right["stable"][k]
                    if k=="height":
                        stable = stable and left["position_ok"] and right["position_ok"]
                    trends[k] = direction(*(rows[q.label]["values"][k] for q in (a,b,c,d)),stable)
                pair[axis] = dict(direction=trends,task_flip=left["task"]==[True,True] and
                    right["task"]==[False,False] or left["task"]==[False,False] and right["task"]==[True,True],
                    failure_checks=[left["checks"],right["checks"]])
    return comparisons,pairs,groups


def history():
    records = []
    for side,dt in (("coarse",.0005),("fine",.00025)):
        path = Path("runs/contact-study-m2")/side
        old = read_json(path/"report.json")
        settings = old["settings"]
        if (settings["dt_s"],settings["control_period_s"],settings["wake_period_s"])!=(dt,.002,.01):
            raise ValueError("invalid historical clock")
        records.append(dict(status=old["status"],archive=str(path),native=old["metrics"],
            rotor_ids=old["rotor_ids"],settings=settings,native_sha256=sha256(path/"history.npz")))
    events = []
    return dict(inputs=records,comparison=historical_refinement(records,events),events=events)


def report(source,dest):
    plan = read_json(source/"plan.json")
    if gates()!=plan["inputs"]:
        raise ValueError("predecessor digest changed")
    dest.mkdir(parents=True)
    cases = [Case(**item) for item in plan["cases"].values()]
    rows = {}
    with (dest/"events.csv").open("x",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial","rotor","surface","index","direction","time_s","overlap","truncated"])
        for case in cases:
            label = case.label
            try:
                row = summarize(case,source/label)
            except FileNotFoundError as exc:
                row = dict(status="missing",reason=str(exc))
            except (ValueError,AssertionError,KeyError) as exc:
                row = dict(status="invalid",reason=str(exc))
            rows[label] = row
            for key,seq in row.get("events",{}).items():
                for i,event in enumerate(seq):
                    writer.writerow([label,*key.split("/"),i,event["direction"],event["time_s"],
                                     event["overlap"],event["truncated"]])
    comparisons,pairs,groups = analyze(rows,cases)
    counts = Counter(row["status"] for row in rows.values())
    counts.update(planned=len(cases),ran=sum((source/c.label/"trial.json").exists() for c in cases),
                  task_failed=sum(r.get("passed") is False for r in rows.values()),
                  comparable=sum(p["valid"] for p in pairs),planned_pairs=len(pairs))
    write(dest/"refinement.json",dict(comparisons=comparisons,historical_M2=history()))
    write(dest/"pairs.json",dict(command=sys.argv,source=str(source),plan=sha256(source/"plan.json"),
        counts=dict(counts),rows=rows,pairs=pairs,groups=groups,
        inapplicable={"hover":"air only","PID":"regression only, no priority estimator"},
        events=sha256(dest/"events.csv"),refinement=sha256(dest/"refinement.json")))
    print(dict(counts))


if __name__=="__main__":
    report(Path(sys.argv[1]),Path(sys.argv[2]))
