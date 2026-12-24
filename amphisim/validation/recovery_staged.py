"""Bounded-storage refinement with resumable per-case evidence."""
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
from dataclasses import replace,asdict
import gzip
import json
import shutil
import numpy as np
from amphisim.validation.recovery_followup import ROOT,OUT
from amphisim.validation.shallow_refine import cases,levels
from amphisim.validation.shallow_closed import prepared,Pair
from amphisim.validation.shallow_inputs import source_identity, capture_trial
from amphisim.validation.recovery_resolution import snapshot,compare
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_control import read_json
from amphisim.validation.paired_trials import write

DEST = OUT/"compact"


def encode(v):
    if isinstance(v,np.generic):
        return v.item()
    if isinstance(v,np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


def collect(case,identity,*,destination=DEST):
    folder = destination/case.label
    folder.mkdir(exist_ok=True)
    saved = folder/"summary.json"
    if saved.exists():
        rec = read_json(saved)
        if rec["identity"]!=identity or rec["digest"]!=sha256(folder/"samples.npz"):
            raise ValueError("invalid cache")
        with np.load(folder/"samples.npz") as data:
            states = dict(data)
        return dict(case=case,states=states,events={tuple(k):v for k,v in rec["events"]},
                    loads={tuple(k):v for k,v in rec["loads"]},passed=rec["passed"],tilt=rec["tilt"])
    with TemporaryDirectory(dir=DEST) as tmp:
        path = ROOT/"physical/R06"/case.label
        memory = None
        if not (path/"trial.json").exists():
            path = Path(tmp)/case.label
            model,common = prepared(case)
            memory = {}
            capture_trial(Path(tmp),case,model,common,identity,memory=memory)
        s = snapshot(path,memory)
        shutil.copyfile(path/"trial.json",folder/"trial.json")
        shutil.copyfile(path/"initial.json",folder/"initial.json")
        np.savez_compressed(folder/"samples.npz",**s["states"])
        write(saved,dict(identity=identity,digest=sha256(folder/"samples.npz"),events=list(s["events"].items()),
                         loads=list(s["loads"].items()),passed=s["passed"],tilt=s["tilt"]))
        return s


def audit(args):
    case,identity,reasons = args
    if shutil.disk_usage(DEST).free<6*2**30:
        raise OSError("low storage")
    base = snapshot(ROOT/"R05"/case.label)
    variants = levels(case)
    first = [collect(v,identity) for v in variants[:2]]
    checks = [compare(base,s) for s in first]
    def flags(check):
        rows,events,state = check
        return {("load",r["rotor"],r["window"],r["part"],r["channel"],r["metric"])
                for r in rows if not r["stable"]} | {
                ("event",e["rotor"],e["surface"]) for e in events if not e["resolved"]} | {
                (k,) for k in ("position_ok","tilt_ok") if not state[k]}
    if any(flags(c) for c in checks):
        reasons.append("resolution")
    if any(s["passed"]!=base["passed"] for s in first):
        reasons.append("mission flip")
    if reasons:
        fine = [collect(v,identity) for v in variants[2:]]
        checks.extend(compare(x,y) for x,y in zip(first,fine))
        if flags(checks[2])!=flags(checks[3]):
            cross = collect(replace(case,us=250,scale=4),identity)
            checks.extend(compare(x,cross) for x in fine)
    target = DEST/(case.label+".json.gz")
    tmp = target.with_suffix(".pending")
    with gzip.open(tmp,"wt") as f:
        json.dump(dict(reasons=reasons,checks=checks),f,default=encode,allow_nan=False)
    tmp.replace(target)
    return case.label


def main(workers=8):
    DEST.mkdir(exist_ok=True)
    selected = read_json(OUT/"selection.json")
    main_cases = [c for c in cases(ROOT) if c.controller!="PID"]
    if {c.label for c in main_cases}!=set(selected):
        raise ValueError("selection mismatch")
    source = source_identity()
    identity = {k:v for k,v in source["files"].items() if not k.startswith("amphisim/validation/")}
    path = DEST/"plan.json"
    plan = dict(identity=identity,base=[asdict(c) for c in main_cases],reasons=selected)
    if path.exists() and read_json(path)!=plan:
        raise ValueError("input changed")
    write(path,plan)
    main_cases.sort(key=lambda c:(not (ROOT/"physical/R06"/levels(c)[0].label).exists(),c.drive!="joint"))
    with ProcessPoolExecutor(workers) as pool:
        for label in pool.map(audit,[(c,identity,selected[c.label]) for c in main_cases]):
            print("verified",label,flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args().workers)
