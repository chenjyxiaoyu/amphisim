"""Factorial corrections on one shared nominal edge trajectory."""
import json
from pathlib import Path
from dataclasses import replace

import numpy as np

from amphisim.propeller import near_water, blade_film
from amphisim.propeller.entry import VentilationParams
from amphisim.propeller.transition import evaluate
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
        film_wetness = []
        release = np.clip(h / band, 0, 1) * (1 - weights[:,:,1])
        for k,dt in enumerate(np.diff(t,append=t[-1]+model.clock.dt_s)):
            film = blade_film.evaluate(params,memory,wet[k],rpm[k]*np.pi/30,h[k],weights[k,:,1],
                air.Q_Nm[k],near.torque_increment_Nm[k],radius=radius,band=band,
                density=prop.water_density_kg_m3,dt_s=dt)
            film_wetness.append(memory.copy())
            maximum_mass = 2 * params.area_ratio * np.pi * radius**2 * prop.water_density_kg_m3 * params.thickness_m
            assert np.all((film.mass_kg >= 0) & (film.mass_kg <= maximum_mass + 1e-15))
            expected_J = release[k] * film.mass_kg * (.7*radius)**2 if params.inertia else 0.
            np.testing.assert_allclose(film.inertia_kg_m2, expected_J, atol=1e-16)
            raw_film_Q = (params.torque_gain*(params.thickness_m/.0001)*memory*release[k]*air.Q_Nm[k]
                          if params.torque else np.zeros_like(memory))
            expected_Q = np.maximum(0.,raw_film_Q - np.maximum(0.,near.torque_increment_Nm[k]))
            np.testing.assert_allclose(film.torque_Nm, expected_Q, atol=1e-16)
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
                 film_active=film_active,film_retained=retained,release=release,
                 film_wetness=film_wetness,film_torque=np.array([f.torque_Nm for f in films]),
                 base_T=a["edge_T_N"],base_Q=a["edge_Q_Nm"],
                 near_T=near.thrust_increment_N,near_Q=near.torque_increment_Nm,**values[label])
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
    report["sensitivity"] = sensitivity(model,spectrum,output)
    report["risk_scope"] = dict(cavitation="diagnostic by default",
                                ventilation="not applicable to this exit-law decomposition")
    report["peak_abs"] = {k:abs(v).max() for k,v in deltas.items()}
    write(output/"film.json",report)



def sensitivity(model,spectrum,output):
    from amphisim.core.types import BodyState
    from amphisim.simulation.prescribed import evaluate_prescribed

    prop,water=model.propeller_map,spectrum.wet_step.water
    radius,band=prop.params.D/2,prop.params.band_m
    dy=np.array([-.18,.18,.012,-.012,.05])
    t=np.linspace(0,2,1001)
    h=np.interp(t,np.linspace(0,2,len(dy)),dy)
    tilt=.23
    bodies=[BodyState([0,0,z-model.geometry.hub_arm_B[0,2]],[0,0,dz],
                      [np.cos(tilt/2),np.sin(tilt/2),0,0],[0]*3) for z,dz in zip(h,np.gradient(h,t))]
    rpm=np.full((len(t),4),119.88777823023764)
    points,events=evaluate_prescribed(model,model.wet_step.curve,t,bodies,rpm,weighting="radial")
    clearance=np.array([p.hub_clearance_m[2] for p in points])
    wet=np.array([p.disk_wetting.wet_fraction for p in points])
    weights=np.array([p.loads.used for p in points])
    baseline=np.stack([np.array([getattr(p.loads,k) for p in points]) for k in ("T_N","Q_Nm")],axis=-1)
    air=prop.lookup(rpm,"air")
    variants={key: (thickness,drain,gain,narrow) for key,thickness,drain,gain,narrow in
              (("base",1,1,1,False),("off",0,1,0,False),("near_only",0,1,1,False),("film_only",1,1,0,False),
               ("thin",.5,1,1,False),("thick",2,1,1,False),("fast",1,.5,1,False),("slow",1,2,1,False),
               ("half_gain",1,1,.5,False),("narrow",1,1,1,True))}
    summary, traces = {}, {}
    for key,(thickness,drain,gain,narrow) in variants.items():
        table=water.near
        if table is not None:
            selection=slice(1,None) if narrow else slice(None)
            table=replace(table,height_ratio=table.height_ratio[selection],gains=table.gains[:,selection]*gain)
        near=near_water.evaluate(table if gain else None,background_clearance_m=clearance,
            radius_m=radius,air_thrust_N=air.T_N,air_torque_Nm=air.Q_Nm,wet_fraction=wet,
            thrust_water_weight=weights[...,0],torque_water_weight=weights[...,1],up_cosine=np.cos(tilt))
        params=replace(water.blade,thickness_m=water.blade.thickness_m*thickness,drain_s=water.blade.drain_s*drain)
        memory=wet[0]
        records=[]
        for i in range(len(t)):
            f=blade_film.evaluate(params,memory,wet[i],rpm[i]*np.pi/30,clearance[i],weights[i,:,1],air.Q_Nm[i],
                                  near.torque_increment_Nm[i],radius=radius,band=band,density=prop.water_density_kg_m3,
                                  dt_s=t[1]-t[0])
            records.append(f)
            memory=f.next_wetness
        q=np.array([r.torque_Nm for r in records])
        mass=np.array([r.mass_kg for r in records])
        inertia=np.array([r.inertia_kg_m2 for r in records])
        total=baseline+np.stack((near.thrust_increment_N,near.torque_increment_Nm+q),axis=-1)
        traces[key]=total
        omega=rpm*np.pi/30
        exchange_angular=np.diff(inertia,axis=0)*omega[1:]
        exchange_energy=.5*exchange_angular*omega[1:]
        drag_work=q[:-1]*omega[:-1]*np.diff(t)[:,None]
        np.savez_compressed(output/f"inclined-{key}.npz",t=t,T=total[...,0],Q=total[...,1],mass=mass,J=inertia,
                            unresolved_exchange_J=exchange_energy,unresolved_exchange_angular=exchange_angular,
                            film_drag_work_J=drag_work,
                            film_Q=q,near_T=near.thrust_increment_N,near_Q=near.torque_increment_Nm)
        summary[key]=dict(unresolved_exchange_energy_J=exchange_energy.sum(axis=0),
                          unresolved_exchange_angular=exchange_angular.sum(axis=0),
                          film_drag_work_J=drag_work.sum(axis=0),peak=abs(total).max(axis=0),impulse=np.trapz(total,t,axis=0),
                          correction_domain=exposure(t,model.geometry.rotor_ids,near.thrust_increment_N,
                              near.torque_increment_Nm,near.applicable,near.height_clipped|near.loading_clipped))
    interaction=traces["base"]-traces["near_only"]-traces["film_only"]+traces["off"]
    np.savez_compressed(output/"inclined-interaction.npz",t=t,delta=interaction)
    # Deliberately high speed to exercise risk and the optional entry corrections.
    configs={name:VentilationParams(101325.,2339.,1.,vent,cav) for name,vent,cav in
             (("off","off",False),("vent","typical",False),("cav","off",True),("both","typical",True))}
    entry={}
    diagnostic=None
    for name,params in configs.items():
        loads=evaluate(prop,model.wet_step.curve,[12000.,20000.,28000.],[0.]*3,["entering"]*3,
                       [-.002,-.005,-.015],.001,ventilation=params)
        entry[name]=np.stack((loads.T_N,loads.Q_Nm),axis=-1)
        diagnostic=loads.cavitation
    return dict(cases=summary,events=len(events),interaction_peak=abs(interaction).max(axis=0),
                entry_risk_sigma=diagnostic.sigma,entry_valid=diagnostic.valid,
                entry_vent_increment=entry["vent"]-entry["off"],entry_cav_increment=entry["cav"]-entry["off"],
                entry_interaction=entry["both"]-entry["vent"]-entry["cav"]+entry["off"])


if __name__ == "__main__":
    import sys
    run(*(Path(p).resolve() for p in sys.argv[1:]))
