"""Analyze native joint trials without dropping failed or unpaired arms."""
import csv
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np

from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_closed import WAVE
from amphisim.validation.contact_control import read_json
from amphisim.validation.contact_evidence import historical_refinement
from amphisim.validation.divergence import investigate
from amphisim.validation.joint import Case, gates, summarize
from amphisim.validation.paired_trials import write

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
