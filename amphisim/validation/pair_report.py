"""Audit closed-loop identities and compare only healthy paired trajectories."""
import json
from pathlib import Path

from amphisim.validation.closed_pairs import CLOCKS, SCENES, VARIANTS, resolution
from amphisim.validation.convergence import event_rows
from amphisim.validation.paired_trials import differences, write


def read_case(path, clock, name):
    meta = json.loads((path/"config.json").read_text())
    report = json.loads((path/"assessment.json").read_text())
    cfg = meta["resolved_config"]
    scenario = cfg["scenario"]
    sides = cfg["propulsion_sides"]
    runtime = meta["runtime"]
    trial = sides["trial"]
    if runtime["dt_s"] != CLOCKS[clock] or (trial is None) != (VARIANTS[name] is None):
        raise ValueError(f"unexpected trial {path}")
    if trial and any(trial[k]!=v for k,v in VARIANTS[name].items()):
        raise ValueError(f"unexpected perturbation {path}")
    identity = dict(control=cfg["controller"], observation=cfg["observations"],
                    propulsion=sides["controller"], control_period=runtime["control_period_s"],
                    wake=runtime["wake_period_s"], waves=meta["wave_components"],
                    reference=scenario["reference"], duration=runtime["duration_s"])
    failure = meta["failure"] or {}
    status = ("trim_failed" if failure.get("error_type")=="TrimError" else
              "complete" if meta["status"]=="complete" and report["checks"]["numerical_health"]
              else "numerical_failure")
    metrics = {k:v for k,v in report["metrics"].items() if type(v) in (int,float)}
    order = {}
    for surface, batches in report["crossings"].items():
        order[surface] = sorted((e["time_s"],rotor) for rotor,events in batches.items()
                                for e in events if e["direction"]==scenario["crossing"])
    return identity,dict(archive=path.name,status=status,trim=meta["trim"],failure=failure,
        passed=report["passed"],checks=report["checks"],stability=report["stability"],
        law=scenario["transition"]["depth_law"],events=report["crossings"],order=order,
        metrics=metrics,domains={k:v["all_rotors"] for k,v in report["domains"].items()})


def compare(rows, name):
    arms = [rows[c][variant] for c in CLOCKS for variant in ("base",name)]
    coarse, fine = differences(*arms[:2]), differences(*arms[2:])
    healthy = all(r["status"]=="complete" for r in arms)
    metrics = [r["metrics"] if healthy else {} for r in arms]
    ranks = {k:resolution(*(m.get(k) for m in metrics))
             for k in set().union(*(r["metrics"] for r in arms))}
    events = [event_rows({"crossings":r["events"]}) for r in arms]
    timing = [dict(key=key,**resolution(*(e.get(key) if healthy else None for e in events)))
              for key in sorted(set().union(*events))]
    return dict(coarse=coarse,fine=fine,ranking=ranks,event_timing=timing,
                tracking_flip_confirmed=healthy and coarse["flip"] and fine["flip"] and
                arms[0]["checks"]==arms[2]["checks"] and arms[1]["checks"]==arms[3]["checks"])


def summarize(root, scene):
    frozen = None
    rows = {}
    for clock in CLOCKS:
        batch = rows[clock] = {}
        for name in VARIANTS:
            identity, row = read_case(root/f"{scene}-{clock}-{name}",clock,name)
            if frozen is None:
                frozen = identity
            if identity != frozen:
                raise ValueError(f"unpaired controller, observations, waves or clock: {row['archive']}")
            batch[name] = row
            if (row["law"]!=rows["coarse"]["base"]["law"]) != (name=="strategy"):
                raise ValueError("strategy changed in wrong trial")
    return dict(identity=frozen,trials=rows,comparisons={k:compare(rows,k) for k in VARIANTS if k!="base"})


def report(root):
    results = {s:summarize(root,s) for s in SCENES}
    trials = [r for scene in results.values() for batch in scene["trials"].values() for r in batch.values()]
    write(root/"pairs.json",dict(total=len(trials),passed=sum(r["passed"] for r in trials),
        trim_failed=sum(r["status"]=="trim_failed" for r in trials),
        unstable=sum(r["stability"]=="failed" for r in trials),scenes=results))


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
