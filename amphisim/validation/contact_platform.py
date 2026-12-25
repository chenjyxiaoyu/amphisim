"""R09. Native interval integrals, independent geometric release and contact ledgers."""
import ast
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from .shallow_matrix import event_windows, metrics
from .platform_checks import ROOT, native, save, windows, output

FIELDS = """t ref_valid height_local_m disk_point_clearance_m weight_target weight_used near_thrust_N near_torque_Nm
blade_film_torque_Nm air_T air_Q water_T water_Q T Q exit_fr_outside near_outside
near_water_applicable height_background_m rpm wet_reference_rpm regime ventilation_factor
cavitation_factor bus_residual_V""".split()


def audit(path):
    m,h = native(path,FIELDS)
    t = h["t"]
    dt = np.diff(t)
    params = m["propeller_geometry"]["params"]
    radius = params["D"]/2
    minimum = h["disk_point_clearance_m"].min(-1)
    dry = minimum >= params["band_m"]
    zeros = np.zeros_like(minimum)
    tails, domains, events = [], [], []
    for i,rotor in enumerate(m["rotor_ids"]):
        for c,k in enumerate("TQ"):
            air = h["air_"+k][:,i]
            contrast = h["water_"+k][:,i]-air
            w = h["weight_used"][:,i,c]
            target = h["weight_target"][:,i,c]
            direct = w*contrast
            near = h.get(("near_thrust_N","near_torque_Nm")[c],zeros)[:,i]
            film = zeros[:,i] if not c else h.get("blade_film_torque_Nm",zeros)[:,i]
            total = h[k][:,i]
            identity = dict(key=path.name,rotor=rotor,channel=k)
            np.testing.assert_allclose(total,air+direct+near+film,rtol=1e-12,atol=1e-12)
            if "disk_shallow" in path.name:
                check_release(dry[:,i],direct)
            for label,(lo_s,hi_s) in event_windows(h,i,params["band_m"]).items():
                if label.startswith("dry/"):
                    continue
                calculated = metrics(t,direct,lo_s,hi_s)
                active = (t>=lo_s)&(t<hi_s)
                events.append(dict(**identity,window=label,lo_s=lo_s,hi_s=hi_s,
                    truncated=lo_s<t[0] or hi_s>t[-1]+1e-12,
                    jump=abs(np.diff(direct[active])).max(initial=0),**calculated))
            for a,b in windows(dry[:-1,i]):
                s = slice(a,b)
                part = direct[s]
                delta = np.diff(part)
                speed = np.diff(contrast[s])*(w[a+1:b]+w[a:b-1])/2
                tails.append(dict(**identity,start_s=t[a],end_s=t[b],duration_s=t[b]-t[a],
                    active_s=dt[s]@(part!=0),target=target[a],used=w[a],initial=part[0],
                    peak=part.max(),peak_s=t[a+part.argmax()],rise=np.maximum(delta,0).sum(),
                    zero_jump=np.abs(delta[part[1:]==0]).max(initial=0),
                    impulse=dt[s]@part,near=dt[s]@near[s],film=dt[s]@film[s],
                    speed_variation=abs(speed).sum(),weight_variation=abs(delta-speed).sum(),
                    recontact=b<len(dt),next_peak_20ms=direct[b:b+20].max(initial=0) if b<len(dt) else None))
            height = h["height_background_m"][:,i]/radius
            loading = h["air_T"][:,i]/(np.pi*radius**2)
            gate = h.get("near_water_applicable",zeros)[:,i].astype(bool)
            low,high = m["near_water_source"].get("disk_loading_range_N_m2",(0,np.inf))
            lo,hi = m["static_table"]["grid_rpm"]
            outside = (h["rpm"][:,i]<lo)|(h["rpm"][:,i]>hi)
            ref = h["wet_reference_rpm"][:,i]
            valid = h["ref_valid"][:,i].astype(bool)
            exiting = (h["regime"][:,i]==3)&("hub_curve" in path.name)
            fr = np.maximum(ref,1)/60*np.sqrt(radius/9.80665)
            if exiting.any():
                np.testing.assert_array_equal(exiting&((fr<.7)|(fr>1.5)),h["exit_fr_outside"][:,i])
            masks = dict(deep_window=exiting&valid,estimated=exiting&~valid&(ref>0),
                endpoint=exiting&~valid&(ref==0),fr=h.get("exit_fr_outside",zeros)[:,i],near=h.get("near_outside",zeros)[:,i],
                height=gate&((height<.1)|(height>4)),loading=gate&((loading<low)|(loading>high)),
                table=outside,water_used=outside&(w>0),air_used=outside&(w<1),
                ventilation=h.get("ventilation_factor",zeros+1)[:,i]!=1,
                cavitation=h.get("cavitation_factor",zeros+1)[:,i]!=1)
            for name,mask in masks.items():
                weights = dt*mask[:-1]
                correction = near if name in ("height","loading","near") else direct
                domains.append(dict(**identity,domain=name,duration_s=weights.sum(),denominator_s=dt.sum(),
                    abs_total=weights@abs(total[:-1]),abs_near_or_mix=weights@abs(correction[:-1]),
                    ledger_error=abs(total-air-direct-near-film).max(),
                    max_bus_residual_V=abs(h["bus_residual_V"]).max()))
    return tails,domains,events


def check_release(dry,increment):
    bad = np.flatnonzero(dry&(increment!=0))
    if len(bad):
        raise ValueError(f"residual at sample {bad[0]}")


def run():
    paths = sorted((ROOT/"R05").glob("*load_aware*"))
    if len(paths)!=333 or sum("hub_curve" in p.name for p in paths)!=12:
        raise ValueError("unexpected R05 cohort")
    with (ROOT/"followup/acceptance/final/R06/events.csv").open() as stream:
        refinement = [row for row in csv.DictReader(stream) if row["surface"]=="soft"]

    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(audit,paths))
    native_exits = defaultdict(list)
    for tails,_,_ in rows:
        for tail in tails:
            if tail["channel"]=="T" and tail["start_s"]>0:
                native_exits[tail["key"],tail["rotor"]].append(tail["start_s"])
    for item in refinement:
        key = item["coarse_key"],item["rotor"]
        coarse,fine = ast.literal_eval(item["raw"])
        exits = [e["time_s"] for e in coarse if e["direction"]=="exit"]
        fine_times = [e["time_s"] for e in fine if e["direction"]=="exit"]
        item["native_exits"] = native_exits.get(key)
        item["fine_exits"] = fine_times
        item["native_match"] = None if key not in native_exits else (
            len(exits)==len(native_exits[key]) and np.allclose(exits,native_exits[key],rtol=0,atol=1e-12))
        item["critical"] = item["resolved"]!="True" or item["native_match"] is False
    save(output(9)/"soft-refinement.csv",refinement)
    for i,name in enumerate(("tails","domain-contributions","windows")):
        save(output(9)/(name+".csv"),[r for pair in rows for r in pair[i]])


if __name__ == "__main__":
    run()
