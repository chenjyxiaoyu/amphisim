"""Cross-check study identities, negative-control signals and decision boundaries."""
import ast
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .platform_checks import ROOT,output,save
from .contact_baseline import sha256
from .paired_trials import write
from .shallow_inputs import source_identity


def read(ticket,name):
    with (output(ticket)/(name+".csv")).open() as stream:
        yield from csv.DictReader(stream)


def drive_checks():
    requests = {}
    for row in read(10,"attitude-slice"):
        if float(row["sample_N"])==json.loads(row["requested"])[0]:
            requests[float(row["t"])] = row
    examples = []
    counts = Counter()
    for row in read(10,"joint-final"):
        current = any(ast.literal_eval(row["current_limited"]))
        limited = any(ast.literal_eval(row["command_limited"]))
        counts["current" if current else "command_only" if limited else "neither"] += 1
        counts["integral_at_1"] += int(json.loads(row["priority_integrals_m_s"])[2]>=1.)
        t = float(row["t"])
        if "hub_curve" not in row["key"] or t not in requests:
            continue
        r = requests[t]
        target = json.loads(row["requested_wrench"])
        np.testing.assert_allclose(target,json.loads(r["requested"]),atol=1e-12,rtol=1e-12)
        examples.append(dict(t=t,requested_N=target[0],allocated_N=json.loads(row["allocated_wrench"])[0],
            actual_N=sum(json.loads(row["T"])),steady_air=r["reachable"],command_limit=limited,current_limit=current,
            predicted_30ms_N=json.loads(r["finite_wrench"])[0] if r["finite_wrench"] else None,
            rpm_gap=(np.array(json.loads(row["command_target_rpm"]))-json.loads(row["rpm"])).tolist()))
    if len(examples)!=5:
        raise ValueError("unpaired attitude-slice clock")
    save(output(10)/"tracking.csv",examples)
    counts["limited_transient_rotors"] = sum(row["limit_s"]!="[]" for row in read(10,"transients"))
    return counts


def film_checks():
    from itertools import groupby
    def setting(r):
        return tuple(r[k] for k in ("thickness","drain","inertia","torque","near"))
    results = []
    for key,stream in groupby(read(13,"film-budget"),setting):
        rows = list(stream)
        def values(k):
            return np.array([float(r[k]) for r in rows])
        m = values("blade_kg")
        delta = values("blade_pickup_kg")-values("blade_drain_kg")
        np.testing.assert_allclose(m[1:]-m[:-1],delta[:-1],rtol=1e-12,atol=1e-12)
        J,w = values("J"),values("omega")
        if (m<0).any() or (J<0).any() or (values("Q")<0).any():
            raise ValueError(("negative film component",key))
        if key[0]=="0" and (m.any() or J.any() or values("Q").any()):
            raise ValueError("zero thickness")
        results.append(dict(setting=key,peak_mass_kg=m.max(),hull_impulse_Ns=.001*values("Fz").sum(),
            film_torque_Nms=.001*values("Q").sum(),hull_work_J=values("work_J").sum(),
            blade_loss_J=values("shaft_work_J").sum(),peak_storage_J=(.5*J*w**2).max(),
            peak_momentum_Nms=(J*w).max(),unresolved_J=.5*np.diff(J)@(w[1:]**2),
            unresolved_Nms=np.diff(J)@w[1:]))
    save(output(13)/"transport.csv",results)


def summarize():
    film_checks()
    stats = dict(drive=drive_checks())
    for name,n,field in (("balance",10,"balance"),("refinement",9,"resolved"),("mission",9,"mission")):
        file = {"balance":"transients","refinement":"soft-refinement","mission":"closed"}[name]
        stats[name] = Counter(row[field] for row in read(n,file))
    stats["tails_T"] = Counter(("hub" if "hub_curve" in r["key"] else "disk")+
        ("_residual" if float(r["active_s"])>0 else "_zero") for r in read(9,"tails") if r["channel"]=="T")
    stats["baseline_max_error"] = max(float(r["baseline_difference"]) for r in read(15,"estimator-replay")
                                      if r["id"].endswith("baseline"))
    stats["timeouts"] = sum(r["status"]=="timeout" for r in read(15,"observation-errors"))
    stats["critical_scope"] = "R06 soft comparisons, not unique trajectories"
    stats["phase"] = {}
    rows = list(read(12,"phase-sweep"))
    for rpm in ("120","300","1000","5000"):
        subset = [r for r in rows if r["rpm"]==rpm and r["case"]=="crest" and r["channel"]=="T_N" and r["count"]=="16"]
        duration = [float(r["contact_s"]) for r in subset]
        stats["phase"][rpm] = dict(contact_s=[min(duration),max(duration)],
            mean_N=np.mean([float(r["mean"]) for r in subset]),disk48=float(subset[0]["disk48"]),
            disk192=float(subset[0]["disk192"]))
    folder = output(9).parent
    write(folder/"summary.json",stats)
    sources = source_identity()
    sources["inputs"] = {p.parent.name:json.loads(p.read_text())["native"] for p in (ROOT/"R05").glob("*load_aware*/trial.json")}
    sources["inputs"]["R06"] = sha256(ROOT/"followup/acceptance/final/R06/events.csv")
    sources["outputs"] = {str(p.relative_to(folder)):sha256(p) for p in sorted(folder.glob("R*/*")) if p.is_file()}
    sources["R01"] = {p.parent.name:sha256(p) for p in (ROOT/"R01").glob("*/native.npz")}
    sources["R04"] = sha256(ROOT/"R04-replay/energy.json")
    write(folder/"manifest.json",sources)


if __name__=="__main__":
    summarize()
