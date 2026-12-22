"""Recompute only the external exit curve and its cross-condition checks."""

import csv
import json
from pathlib import Path

import numpy as np


def read_groups(path):
    groups = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            groups.setdefault(row["CaseId"],[]).append(
                [float(row[k]) if row[k] else np.nan for k in ("z_over_R","rpm","lift_N","torque_Nm")])
    return {name:np.asarray(rows) for name,rows in groups.items()}


def normalized(rows, column):
    z,rpm,load = rows[:,0],rows[:,1],rows[:,column]
    deep = z < -.85
    valid_rpm = np.isfinite(rpm) & (rpm>0)
    known = np.isfinite(load)
    if not (deep & valid_rpm).any() or not (deep & known).any():
        return None
    ref = float(np.median(rpm[deep & valid_rpm]))
    ref_load = float(np.median(load[deep & known]))
    if ref_load<=0:
        return None
    valid = valid_rpm & known & np.isfinite(z)
    order = np.argsort(z[valid])
    x = z[valid][order]
    if np.any(np.diff(x)<=0):
        raise ValueError("curve abscissas must be unique")
    return x,(load[valid]/ref_load*(ref/rpm[valid])**2)[order],ref


def trial_partition(fitted_ids, held_out_ids):
    if set(fitted_ids) & set(held_out_ids):
        raise ValueError("fit and validation share trial IDs")
    if not fitted_ids or not held_out_ids:
        raise ValueError("fit and validation each require a complete trial")


def external_check(inputs):
    groups = read_groups(inputs/"data/measurements/figure_samples.csv")
    fixed = json.loads((inputs/"configs/calibrations/exit_reference_v1.json").read_text())
    bai = json.loads((inputs/"configs/calibrations/near_water_bai_v1.json").read_text())
    prop = json.loads((inputs/"configs/propulsion/drive_7in.json").read_text())
    radius = .064
    g = json.loads((inputs/"configs/environments/still_water.json").read_text())["gravity_mps2"]
    nodes = np.asarray(fixed["x"])
    train = groups.pop("fig2_train")
    trial_partition(["fig2_train"],list(groups))
    report = {"running_radius_m":prop["propeller"]["params"]["D"]/2, "figure_radius_m":radius,
              "bai_reference_radii_m":{k:v["radius_m"] for k,v in bai["profiles"].items()},
              "bai_source":bai["source"],"fit":{"rows":len(train),"x":nodes.tolist()}, "external_checks":{}}
    for column,key in ((2,"wT"),(3,"wQ")):
        x, y, rpm = normalized(train,column)
        fitted = np.minimum.accumulate(np.clip(np.interp(nodes,x,y),0,1))
        fitted[:2] = 1
        fitted[-1] = 0
        fr = rpm/60*np.sqrt(radius/g)
        report["fit"][key] = {"pairs":len(x),"values":fitted.tolist(),"delta":(fitted-fixed[key]).tolist()}
    report["fit"].update(fr=fr,fr_difference=fr-fixed["fr"],reference_rpm=rpm)
    for name,rows in groups.items():
        result = {"rows":len(rows),"channels":{}}
        for column,key in ((2,"wT"),(3,"wQ")):
            data = normalized(rows,column)
            if data is None:
                result["channels"][key] = {"count":0,"bias":None,"rmse":None,
                    "reason":"no_load_channel" if not np.isfinite(rows[:,column]).any() else "no_deep_reference"}
                continue
            x,y,rpm = data
            score = x>=-.85
            if not score.any():
                result["channels"][key] = {"count":0,"bias":None,"rmse":None,"reason":"no_scored_rows"}
                continue
            local_fr = rpm/60*np.sqrt(radius/g)
            mapped = x[score]*fr/local_fr
            delta = np.interp(mapped,nodes,fixed[key])-y[score]
            result["channels"][key] = {"count":len(delta),"reference_rpm":rpm,"fr":local_fr,
                "bias":float(delta.mean()),"rmse":float(np.sqrt(np.mean(delta**2))),
                "endpoint_holds":int(np.sum((mapped<nodes[0])|(mapped>nodes[-1])))}
        report["external_checks"][name] = result
    return report
