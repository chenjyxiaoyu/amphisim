"""Factorial corrections on one shared nominal edge trajectory."""
import json
from pathlib import Path
from dataclasses import replace

import numpy as np

from amphisim.propeller import near_water, blade_film
from amphisim.simulation.build import prepare_scenario
from amphisim.validation.load_matrix import exposure, trajectory
from amphisim.validation.paired_trials import write


def run(inputs, directory, output):
    design = json.loads((directory/"matrix.json").read_text())
    nominal = [r for r in design["cases"] if r["rpm"] == design["nominal_rpm"]]
    case = sorted(nominal,key=lambda r:r["up"])[len(nominal)//2]
    with np.load(directory/case["file"]) as archive:
        a = dict(archive)
    model = prepare_scenario(inputs,"still_exit",{}, {})
    spectrum = prepare_scenario(inputs,"spectrum_coupled_exit",{}, {})
    prop, water = model.propeller_map, spectrum.wet_step.water
    if design["model"] != model.model_digest or prop.source_sha256 != spectrum.propeller_map.source_sha256:
        raise ValueError("inconsistent model or table")
    output.mkdir(parents=True)
    radius, band = prop.params.D/2, prop.params.band_m
    t, rpm, h, wet, weights = (a[k] for k in ("t","rpm","h","wet","edge_used"))
    np.testing.assert_array_equal(rpm,design["nominal_rpm"])
    expected_t, expected_h, expected_rate = trajectory(radius, case["up"], case["down"])
    np.testing.assert_array_equal(t, expected_t)
    np.testing.assert_array_equal(a["rate_mps"], expected_rate)
    np.testing.assert_allclose(h, np.broadcast_to(expected_h[:,None], h.shape), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(a["reference"], rpm)
    np.testing.assert_array_equal(a["axis"], model.shaft_layout.axis_B)
    np.testing.assert_array_equal(wet[0], 1.)
    air = prop.lookup(rpm,"air")
    for medium, mask in (("water",h == h.min()),("air",h == h.max())):
        pure = prop.lookup(rpm,medium)
        for key in ("T_N","Q_Nm"):
            np.testing.assert_allclose(a["edge_"+key][mask],getattr(pure,key)[mask],rtol=1e-12)
    report = dict(source=case["file"],model=model.model_digest,corrections=spectrum.model_digest,
                  pure_limits=True,initial_wetness=wet[0],cases={})
    values = {}
    for label, near_on, film_on in (("off",0,0),("near",1,0),("film",0,1),("both",1,1)):
        near = near_water.evaluate(water.near if near_on else None,background_clearance_m=h,
            radius_m=radius,air_thrust_N=air.T_N,air_torque_Nm=air.Q_Nm,wet_fraction=wet,
            thrust_water_weight=weights[:,:,0],torque_water_weight=weights[:,:,1])
        params = water.blade if film_on else replace(water.blade,thickness_m=0.)
        memory = wet[0].copy()
        films = []
        for k,dt in enumerate(np.diff(t,append=t[-1]+model.clock.dt_s)):
            film = blade_film.evaluate(params,memory,wet[k],rpm[k]*np.pi/30,h[k],weights[k,:,1],
                air.Q_Nm[k],near.torque_increment_Nm[k],radius=radius,band=band,
                density=prop.water_density_kg_m3,dt_s=dt)
            films.append(film)
            memory = film.next_wetness
        T = a["edge_T_N"]+near.thrust_increment_N
        Q = a["edge_Q_Nm"]+near.torque_increment_Nm+np.array([f.torque_Nm for f in films])
        values[label] = dict(T_N=T,Q_Nm=Q,J=np.array([f.inertia_kg_m2 for f in films]),
                             mass=np.array([f.mass_kg for f in films]))
        outside = near.height_clipped | near.loading_clipped
        retained = values[label]["mass"] > 0
        film_active = (values[label]["J"] > 0) | (np.array([f.torque_Nm for f in films]) != 0)
        np.savez(output/(label+".npz"),t=t,near_active=near.applicable,near_outside=outside,
                 film_active=film_active,film_retained=retained,**values[label])
        report["cases"][label] = dict(
            near=exposure(t,design["ids"],T,Q,near.applicable,outside),
            film=exposure(t,design["ids"],T,Q,film_active,None))
    deltas = {}
    for key, base in values["off"].items():
        n = values["near"][key]-base
        f = values["film"][key]-base
        interaction = (values["both"][key]-values["near"][key])-f
        np.testing.assert_allclose(base+n+f+interaction,values["both"][key],atol=1e-14)
        deltas.update({key+"_near":n,key+"_film":f,key+"_interaction":interaction})
    np.savez(output/"increments.npz",t=t,**deltas)
    report["peak_abs"] = {k:abs(v).max() for k,v in deltas.items()}
    write(output/"film.json",report)


if __name__ == "__main__":
    import sys
    run(*(Path(p).resolve() for p in sys.argv[1:]))
