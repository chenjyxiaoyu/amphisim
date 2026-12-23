"""Horizontal prescribed crossings. No shaft or vehicle feedback."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from amphisim.core.types import BodyState
from amphisim.environment.water_surface import StillWater
from amphisim.results.crossing import detect_crossings
from amphisim.results.six_dof import json_ready
from amphisim.results.domains import summarize_rule
from amphisim.results.schema import REGIME_CODE
from amphisim.simulation.build import prepare_scenario
from amphisim.simulation.prescribed import evaluate_prescribed
from amphisim.validation.native import verify_inputs
from amphisim.validation.paired_trials import open_loop, write


def trajectory(radius, up, down):
    if not up > 0 > down:
        raise ValueError("expected signed exit and entry rates")
    leg = np.unique(np.r_[np.linspace(-2*radius, 2*radius, 401), .004999, .005, .005001])
    h = np.r_[leg[0], leg, leg[::-1], leg[0]]
    dh = np.diff(h)
    v = np.select([dh > 0, dh < 0], [up, down])
    dt = np.divide(dh, v, out=np.full_like(v, .06), where=v != 0)
    return np.r_[0., dt.cumsum()], h, np.r_[v, 0.]


def exposure(t, ids, T, Q, active, outside):
    known = np.isfinite(T) & np.isfinite(Q)
    if outside is None:
        known[:] = False
    else:
        known &= np.isfinite(outside)
    result = summarize_rule(t, ids, T, Q, (), active=active, known=known,
                            outside=outside)["rotors"]
    for i, key in enumerate(ids):
        row = result[key]
        valid = (active & known)[:-1, i]
        row["outside_time_fraction"] = (row["outside_s"]/row["known_s"]
                                         if row["known_s"] else None)
        row["denominator"] = {name: abs(x[:-1, i][valid]) @ np.diff(t)[valid]
                              if valid.any() else None for name, x in (("T_Ns", T), ("Q_Nms", Q))}
    return result


def crossing_rates(t, h, speed, ids, scene):
    rows = []
    for event in detect_crossings(t, h, ids):
        i = ids.index(event.rotor_id)
        j = np.searchsorted(t, event.time_s)
        k = j - 1
        while j < len(t) and h[j, i] == 0:
            j += 1
        if k < 0 or j >= len(t):
            raise ValueError(f"unbracketed crossing {event}")
        rows.append(dict(scene=scene, rotor=event.rotor_id, t_s=event.time_s,
                         left_s=t[k], right_s=t[j], rpm=speed[k, i],
                         rate=(h[j,i]-h[k,i])/(t[j]-t[k])))
    return rows


def points(root, ids, nominal):
    rates, rpm, crossings, counts = {}, {1: [], -1: []}, [], {}
    for scene in ("still_exit", "spectrum_coupled_exit"):
        with np.load(root/scene/"archive/history.npz") as data:
            t, h, speed, regime = (data[k] for k in ("t", "height_local_m", "rpm", "regime"))
        for sign, name in ((1, "exiting"), (-1, "entering")):
            mask = regime == REGIME_CODE[name]
            counts[scene+"."+name] = dict(zip(ids, mask.sum(axis=0)))
            rpm[sign].extend(speed[mask])
        crossings.extend(crossing_rates(t,h,speed,ids,scene))
    quantiles = {}
    for sign in rpm:
        values = np.unique([r["rate"] for r in crossings if sign*r["rate"] > 0])
        if not len(values) or not rpm[sign]:
            raise ValueError(f"missing directional samples {sign}")
        rates[sign] = values if len(values)<3 else sign*np.quantile(abs(values), [.1,.5,.9])
        quantiles[str(sign)] = np.quantile(rpm[sign], [.5,.9])
    speeds = np.unique([nominal, *quantiles["1"], *quantiles["-1"]])
    return dict(rule="pooled regime rpm P50/P90; unique local crossing |dh/dt| P10/50/90 linear or all if <3; left rpm",
                counts=counts, rpm_quantiles=quantiles, crossings=crossings, nominal_rpm=nominal), product(
                    speeds, rates[1], rates[-1])


def evaluate_pair(model, speed, up, down, path):
    ids = model.geometry.rotor_ids
    radius = model.propeller_map.params.D/2
    t, h, v = trajectory(radius, up, down)
    # Shift the water datum so the hub is exactly zero at the 5 mm boundary.
    bodies = [BodyState([0,0,(z-.005)-model.geometry.hub_arm_B[0,2]], [0,0,w],
                        [1,0,0,0], [0,0,0]) for z,w in zip(h,v)]
    rpm = np.full((len(t), len(ids)), speed)
    arrays = dict(t=t, requested_m=h, rate_mps=v, rpm=rpm, axis=model.shaft_layout.axis_B)
    result = {}
    for law in ("edge","linear"):
        try:
            samples, _ = evaluate_prescribed(model, model.wet_step.curve, t, bodies, rpm,
                surface=StillWater(-.005), strategy=law, initial_reference_rpm=rpm[0])
        except (ValueError, ArithmeticError) as error:
            raise ValueError(f"{path} {law} [{t[0]}, {t[-1]}] s: {error}") from error
        common = dict(h=np.array([s.hub_clearance_m[2] for s in samples]),
                      wet=np.array([s.disk_wetting.wet_fraction for s in samples]),
                      regime=np.array([[d.regime for d in s.directions] for s in samples]),
                      reference=np.array([[d.candidate.reference_rpm for d in s.directions] for s in samples]),
                      deep=np.array([[d.candidate.reference_valid for d in s.directions] for s in samples]))
        for key, value in common.items():
            mismatch = np.argwhere(arrays.setdefault(key,value) != value)
            if mismatch.size:
                k, i = mismatch[0]
                raise ValueError(f"{law} {key} {ids[i]} mismatch at sample {k}, {t[k]} s")
        for k in np.flatnonzero(h == .005):
            np.testing.assert_array_equal(common["h"][k], .005, err_msg=f"{law} boundary at {t[k]} s")
        for name in ("T_N","Q_Nm","used","target","fr_outside","entry_outside","rpm_clipped"):
            arrays[law+"_"+name] = np.array([getattr(s.loads,name) for s in samples])
        result[law] = {}
        for direction, sign in (("exit",1),("entry",-1)):
            idx = np.flatnonzero(sign*v > 0)
            sl = slice(idx[0], idx[-1]+2)
            T, Q = (arrays[law+"_"+key][sl] for key in ("T_N","Q_Nm"))
            row = {}
            for field, x in (("T",T), ("Q",Q)):
                if not np.isfinite(x).all():
                    raise ValueError(f"{path} {law} {direction} {field} {t[sl][~np.isfinite(x).all(axis=1)]}")
                row[field+"_peak"] = abs(x).max(axis=0)
                row[field+"_impulse"] = np.trapz(x,t[sl],axis=0)
            for key, active in (("rpm_clipped",np.ones_like(T,bool)),
                                ("entry_outside", common["regime"][sl]=="entering"),
                                ("fr_outside", common["regime"][sl]=="exiting")):
                row[key] = exposure(t[sl],ids,T,Q,active,arrays[law+"_"+key][sl])
            result[law][direction] = row
    np.savez_compressed(path, **arrays)
    return result


def matrix(root, output, historical):
    inputs = root/"inputs"
    verify_inputs(inputs,json.loads((root/"identity.json").read_text())["inputs"])
    output.mkdir(parents=True)
    replay = open_loop(inputs)
    if json_ready(replay) != json.loads(historical.read_text()):
        raise ValueError("task 56 open loop mismatch")
    write(output/"replay.json",replay)
    model = prepare_scenario(inputs,"still_exit",{}, {})
    ids = model.geometry.rotor_ids
    design, cases = points(root,ids,replay["prescribed"]["edge"]["rpm"][0])
    design.update(ids=ids, model=model.model_digest, scope="axis demand only; density entry, no lag",
                  table_rpm=model.propeller_map.table.rpm_grid[[0,-1]], cases=[])
    for i,(speed,up,down) in enumerate(cases):
        name = f"pair-{i:02d}.npz"
        observed = [any(r["rate"] == v and r["rpm"] == speed for r in design["crossings"]) for v in (up,down)]
        row = dict(file=name,rpm=speed,up=up,down=down,observed_exit_entry=observed,
                   outside=bool(model.propeller_map.lookup(speed,"water").rpm_clipped))
        print(row,flush=True)
        try:
            row.update(evaluate_pair(model,speed,up,down,output/name))
        except (ValueError, ArithmeticError, AssertionError) as error:
            write(output/"failure.json",dict(point=row,error=str(error)))
            raise
        design["cases"].append(row)
    write(output/"matrix.json",design)


if __name__ == "__main__":
    import sys
    matrix(*(Path(p).resolve() for p in sys.argv[1:]))
