"""Independent physical time and disk refinement of paired cases."""
from dataclasses import replace, asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import shutil
import argparse

from amphisim.validation.shallow_closed import Pair, run_one, WAVE
from amphisim.validation.shallow_inputs import source_identity, verify_native
from amphisim.validation.joint import clocks
from amphisim.validation.contact_control import read_json
from amphisim.validation.paired_trials import write


def cases(root):
    with (root/"R05/closed.csv").open() as f:
        for row in csv.DictReader(f):
            case = Pair(**read_json(root/"R05"/row["key"]/"trial.json")["case"])
            if case.label != row["key"]:
                raise ValueError("case key mismatch")
            yield case


def levels(case):
    return [replace(case,us=u,scale=s) for u,s in ((500,1),(1000,2),(250,1),(1000,4))]


def checked(args):
    out,case,_ = args
    row = run_one(args)
    if row["status"] != "complete":
        raise ValueError(row)
    folder = out/case.label
    record = read_json(folder/"trial.json")
    if record["clock"]["dt_s"] != case.us/1e6 or record["point_count"] != 48*case.scale**2:
        raise ValueError("resolution mismatch")
    clocks(case,verify_native(folder,record))
    return row


def refine(root,out,workers,pilot):
    base = list(cases(root))
    main = [c for c in base if c.controller != "PID"]
    frozen = read_json(out.parent/"R05/refinement-plan.json")
    if frozen["main"] != [c.label for c in main] or frozen["pid"] != [
            c.label for c in base if c.controller=="PID"]:
        raise ValueError("R05 selection mismatch")
    design = [v for c in main for v in levels(c)]
    identity = source_identity()
    plan = dict(base=[c.label for c in main],pid=[c.label for c in base if c.controller=="PID"],
                requested=[asdict(c) for c in design],identity=identity)
    path = out/"plan.json"
    if path.exists() and read_json(path)!=plan:
        raise ValueError("changed plan")
    write(path,plan)
    if pilot:
        design = [c for c in design if c.scene==WAVE and (not c.law or (c.law,c.depth,c.shallow)==("power-1",1.,.01)) and
                  ((c.seed==15 and c.drive=="nominal") or c.drive=="joint")]
    with ProcessPoolExecutor(workers) as pool:
        for i in range(0,len(design),workers):
            if shutil.disk_usage(out).free < (2+workers)*2**30:
                raise OSError("insufficient space for next batch")
            list(pool.map(checked,[(out,c,identity) for c in design[i:i+workers]]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    refine(Path("runs/shallow-recovery"),args.out,args.workers,args.pilot)
