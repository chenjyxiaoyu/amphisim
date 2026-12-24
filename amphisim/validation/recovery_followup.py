"""Supplement frozen trials without changing controller or plant."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import numpy as np

from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_control import read_json
from amphisim.validation.recovery_motion import contact_windows
from amphisim.validation.shallow_matrix import histories, write_csv
from amphisim.validation.paired_trials import write
from amphisim.propeller.disk_shallow import apply_memory, memory_rates

ROOT = Path("runs/shallow-recovery")
OUT = ROOT/"followup"


def leaves(data,path=""):
    if isinstance(data,dict):
        for k,v in data.items():
            yield from leaves(v,f"{path}.{k}" if path else k)
    else:
        yield path,data


def union_duration(windows):
    end = -np.inf
    duration = 0.
    for a,b in sorted(windows):
        if b<a:
            raise ValueError("invalid window")
        duration += max(0,b-max(end,a))
        end = max(end,b)
    return duration


def inputs():
    params,events = [],[]
    for name,m,h,record in histories(ROOT/"R01"):
        for k,v in leaves(record["manifest"]):
            if k.split(".")[0] in ("history","load_terms"):
                continue
            unit = next((u for u in ("kg_m3","kg_m2","rpm_per_V","mps2","mps","radps","ohm",
                "rpm","rad","kg","m3","m","s","V","A","N","Nm") if k.endswith("_"+u)),"unspecified")
            params.append(dict(history=name,parameter=k,value=v,unit=unit,
                source="theory" if k.startswith("static_table.") else "archived configuration",
                measurement="unknown",digest=record.get("native",record.get("native_sha256"))))
        for j in range(4):
            windows = contact_windows(h,j,m.propeller_map.params.band_m,m.wet_step.grid.radius_m)
            for kind in ("height_background_m","height_local_m","release","first_wet","last_wet",
                         "deep","soft_return","accelerating","dry"):
                spans = [(max(a,0.),min(b,h["t"][-1])) for key,(a,b) in windows.items()
                         if key.startswith(kind+"/")]
                events.append(dict(history=name,rotor=j+1,kind=kind,count=len(spans),
                    status="present" if spans else "no_event",union_s=union_duration(spans),windows=spans))
    if len(events)!=144:
        raise ValueError("missing history")
    write_csv(OUT/"parameters.csv",params)
    write_csv(OUT/"events.csv",events)


def continuous():
    rows = []
    from amphisim.validation.recovery_sources import boundary
    states = {}
    rates = memory_rates(.001,.0889,9.80665,1.)
    for row in boundary():
        k = row["policy"],row["rotor"],row["channel"]
        prev = states.get(k,row["previous"])
        target = row["target"]
        if k[0]=="disk_shallow":
            used,nxt = apply_memory(target,row["floor"],row["cap"],prev,rates)
            if row["min_m"]>=row["band_m"] and (used or nxt):
                raise ValueError("residual after release")
        else:
            used = min(prev,row["cap"])
            tau = np.sqrt(.0889/9.80665)*(.25+.5*(target>used))
            nxt = used+(target-used)*(-np.expm1(-.001/tau))
        states[k] = nxt
        rows.append(dict(row,previous=prev,used=used,following=nxt,
                         increment=used*row["increment"]/row["used"] if row["used"] else 0.))
    write_csv(OUT/"memory.csv",rows)


def select():
    with (ROOT/"physical/R04/energy-index.csv").open() as f:
        trials = list(csv.DictReader(f))
    fields = ("history","parameters","memory","torque","near","film","zero_thickness")
    if len({tuple(r[k] for k in fields) for r in trials})!=699 or any(
            r["film_transport"]!="unidentified" or float(r["bus_residual_max"])>=1e-8
            or float(r["momentum_residual_max"])>1e-10 for r in trials):
        raise ValueError("invalid drive evidence")
    write(OUT/"drive.json",dict(records=len(trials),transport="unknown",primary=81,
        diagnostic="618 summaries only",missing="film transport work and individual diagnostic time series"))
    with (ROOT/"physical/R05/closed-reviewed.csv").open() as f:
        closed = {r["key"]:r for r in csv.DictReader(f) if r["controller"]=="load_aware"}
    if len(closed)!=333:
        raise ValueError("missing pair")
    groups = defaultdict(list)
    reasons = defaultdict(set)
    for k,r in closed.items():
        group = tuple(r[x] for x in ("scene","seed","drive","coupled"))
        if r["drive"]=="joint" or not r["law"] or (r["law"]=="power-1" and
                float(r["depth"])==1 and float(r["shallow"])==.01):
            reasons[k].add("reference or joint")
        if r["points_side"]!=r["target_side"]:
            reasons[k].add("disk disagreement")
        groups[group].append(k)
    with (ROOT/"physical/R05/physics.csv").open() as f:
        physics = {(r["key"],r["rotor"],r["channel"]):r for r in csv.DictReader(f)}
    for keys in groups.values():
        for rotor in ("M1","M2","M3","M4"):
            for c in "TQ":
                for field in ("peak","total_abs","near_outside_abs","fr_outside_abs","dry_peak"):
                    data = {k:abs(float(physics[k,rotor,c][field])) for k in keys}
                    peak = max(data.values())
                    for k,v in data.items():
                        if v==peak and peak:
                            reasons[k].add(f"{rotor}/{c}/{field}")
    write(OUT/"selection.json",{k:sorted(reasons[k]) for k in closed})


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    inputs()
    continuous()
    select()
