"""Rebuild physical and mission evidence from immutable R05 trials."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import numpy as np

from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_control import read_json
from amphisim.validation.joint import clocks
from amphisim.validation.paired_trials import write
from amphisim.validation.shallow_closed import Pair, summarize
from amphisim.validation.shallow_inputs import verify_native
from amphisim.validation.shallow_matrix import write_csv


def components(h):
    for i,channel in enumerate(("T","Q")):
        air = h["air_"+channel]
        direct = (h["water_"+channel]-air)*h["weight_used"][...,i]
        near = h.get(("near_thrust_N","near_torque_Nm")[i],np.zeros_like(air))
        film = h.get("blade_film_torque_Nm",np.zeros_like(air)) if i else np.zeros_like(air)
        bad = np.argwhere(abs(air+direct+near+film-h[channel])>1e-10)
        if bad.size:
            raise ValueError(f"{channel} component mismatch at {bad[0]}")
        yield channel, direct, near, film


def inspect(folder):
    rec = read_json(folder/"trial.json")
    c = Pair(**rec["case"])
    if (c.label!=folder.name or rec["manifest"]["controller_id"]!=c.controller.lower()
            or sha256(folder/"initial.json")!=rec["initial"] or
            sha256(folder/"native.npz")!=rec["native"]):
        raise ValueError(f"trial identity mismatch {folder}")
    row = summarize(c,folder,rec)
    a = rec["acceptance"]
    stable = a.get("metrics",{}).get("stability_criteria",{})
    row.update(raw_passed=a["passed"],checks=a["checks"],stable=stable)
    if c.controller=="PID":
        return row, []
    h = verify_native(folder,rec)
    clocks(c,h)
    t = h["t"]
    end = t>=t[-1]-1.
    dry = h["disk_sample_min_clearance_m"]>=.005
    z = h["priority_integrals_m_s"][end,2]
    horizontal = np.linalg.norm((h["position_world_m"]-h["reference_position_world_m"])[end,:2],axis=1)
    row.update(target_side=stable["target_side"],points_side=bool(dry[end].all()),
               final_horizontal_m=horizontal[-1],stable_horizontal_m=horizontal.max(),
               rpm_clipped=h["rpm_clipped"].sum(),fr_outside=h["exit_fr_outside"].sum(),
               near_outside=h["near_outside"].sum() if "near_outside" in h else "disabled",current_limited=h["current_limited"].sum(),
               end_limited=h["current_limited"][end].sum(),integral_min=z.min(),integral_max=z.max(),
               delay_max_s=np.max(t[h["control_updated"]]-h["observation_time_s"][h["control_updated"]]),
               last_target_N=h["target_thrust_N"][-1].sum(),last_actual_N=h["T"][-1].sum(),
               last_requested=h["inverse_requested_thrust_N"][-1].sum(),
               last_allocated=h["allocated_wrench"][-1].tolist(),
               end_peak_duty=h["duty"][end].max(),end_peak_A=h["I"][end].max(),
               last_rpm_gap=(h["command_rpm"][-1]-h["rpm"][-1]).tolist())
    if not row["passed"]:
        row["group"] = ("incomplete" if row["crossing"] is False else
                        "unknown" if row["crossing"] is None else
                        "held" if stable["target_side"] else "lost")
        row["height_only"] = (not a["checks"]["final_height"] and all(stable.values())
                              and a["checks"].get("final_horizontal_error",True) and row["group"]=="held")
    row.update(requested_end_N=h["requested_wrench"][end,0].mean(),
               allocated_end_N=h["allocated_wrench"][end,0].mean(),
               actual_end_N=h["T"][end].sum(axis=1).mean(),
               tracking_rms_rpm=np.sqrt(np.mean((h["command_rpm"]-h["rpm"])**2,axis=0)).tolist(),
               allocation_rms_N=np.sqrt(np.mean((h["requested_wrench"][:,0]-h["allocated_wrench"][:,0])**2)),
               integral_at_upper_end_s=np.diff(t)@(((h["priority_integrals_m_s"][:-1,2]>=1.-1e-12)&end[:-1])),
               anti_windup="not independently recorded")
    parts = []
    for channel,direct,near,film in components(h):
        for j in range(4):
            residual = np.where(dry[:,j],direct[:,j],0)
            if c.law and np.any(residual):
                raise ValueError("dry disk load")
            peak = np.argmax(abs(residual))
            parts.append(dict(key=c.label,rotor=f"M{j+1}",channel=channel,
                dry_peak=residual[peak],dry_peak_s=t[peak],dry_impulse=np.diff(t)@residual[:-1],
                near_outside_abs=np.diff(t)@abs((near*h.get("near_outside",False))[:-1,j]),
                fr_outside_abs=np.diff(t)@abs((direct*h["exit_fr_outside"])[:-1,j]),
                total_abs=np.diff(t)@abs(h[channel][:-1,j]),peak=abs(h[channel][:,j]).max(),
                releases=np.count_nonzero(np.diff(dry[:,j].astype(int))==1),
                wet_returns=np.count_nonzero(np.diff((h["disk_sample_min_clearance_m"][:,j]<0).astype(int))==1)))
    return row,parts


def rebuild(root,out):
    with (root/"closed.csv").open() as f:
        keys = [r["key"] for r in csv.DictReader(f)]
    if len(keys)!=339 or len(set(keys))!=339:
        raise ValueError("missing or repeated trial")
    with ProcessPoolExecutor(6) as pool:
        rows,parts = zip(*pool.map(inspect,[root/key for key in keys]))
    write_csv(out/"closed-reviewed.csv",rows)
    write_csv(out/"physics.csv",[item for group in parts for item in group])
    counts = Counter(r.get("group","passed") for r in rows)
    counts["height_only"] = sum(bool(r.get("height_only")) for r in rows)
    counts["PID"] = sum(r["controller"]=="PID" for r in rows)
    write(out/"counts.json",dict(counts))
    if counts!=Counter(passed=198,held=124,lost=8,incomplete=9,height_only=40,PID=6):
        raise ValueError(counts)
    write(out/"refinement-plan.json",dict(
        main=[r["key"] for r in rows if r["controller"]=="load_aware"],
        pid=[r["key"] for r in rows if r["controller"]=="PID"],
        reason="all main keys including failures, extrema, seed 15 tail and seed 17 return",
        selection_sha256=sha256(root.parent/"R04-replay/selection-qualified.json")))
