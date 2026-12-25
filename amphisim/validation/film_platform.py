"""R13 prescribed wetting cycles and entry transport sensitivity."""
from dataclasses import replace
import numpy as np

from amphisim.propeller import near_water
from amphisim.propeller.blade_film import evaluate
from amphisim.hydrodynamics.added_inertia import Sectional
from amphisim.hydrodynamics.buoyancy import distributed_terms
from amphisim.vehicle.assembly import assemble
from amphisim.backends.numpy_backend import solve
from .wave_platform import controlled
from .hull_platform import immersion, pose
from .platform_checks import output, save


def check_budget(previous, pickup, remaining, force, gravity, speed, dt):
    if np.any(remaining<0) or np.any(pickup<0) or np.any(remaining>previous+pickup+1e-12):
        raise ValueError("mass budget")
    np.testing.assert_allclose(force,-gravity*remaining-pickup*speed/dt,atol=1e-12,rtol=1e-12)


def cycle(model,thickness,drain,inertia,torque,near):
    water = model.wet_step.water
    blade = replace(water.blade,thickness_m=water.blade.thickness_m*thickness,
                    drain_s=water.blade.drain_s*drain,inertia=inertia,torque=torque)
    hull = replace(water.retained,thickness_m=water.retained.thickness_m*thickness,
                   drain_s=water.retained.drain_s*drain)
    geo = model.displacement
    dt = .001
    y = np.zeros(1)
    mass = np.zeros(len(geo.section_ids))
    prior = None
    z = np.interp(np.arange(1801),[0,200,600,1000,1400,1800],[-.1,-.1,.1,.1,-.1,.1])
    for k,h in enumerate(z[:-1]):
        v = (z[k+1]-h)/dt
        rate = np.full_like(mass,v)
        R,wet = immersion(geo,pose(h,0,v))
        updated,pickup,terms = hull.evaluate(wet.fraction,prior,mass,rate,dt,geo.section_ids,geo.centers_B,R)
        check_budget(mass,pickup,updated,terms.force_W[:,2],hull.gravity,max(v,0),dt)
        fraction = np.array([np.clip((.005-h)/.01,0,1)])
        omega = 0. if 600<=k<800 else 500. if 800<=k<1000 else 30.
        air = model.propeller_map.lookup(np.full(4,omega*30/np.pi),"air")
        correction = near_water.evaluate(water.near if near else None,background_clearance_m=h,
            radius_m=water_radius(model),air_thrust_N=air.T_N[:1],air_torque_Nm=air.Q_Nm[:1],
            thrust_water_weight=fraction,torque_water_weight=fraction,wet_fraction=fraction).torque_increment_Nm
        raw = evaluate(blade,y,fraction,omega,h,fraction,air.Q_Nm[:1],correction,
                       radius=water_radius(model),band=.005,density=hull.density,dt_s=dt)
        if not 0<=raw.next_wetness[0]<=1:
            raise ValueError(k)
        wetting = fraction[0]/.035
        drying = (1-fraction[0])*(1+omega**2*water_radius(model)/10000)/blade.drain_s
        mean = (wetting-(raw.next_wetness[0]-y[0])/dt)/(wetting+drying)
        capacity = 2*blade.area_ratio*np.pi*water_radius(model)**2*hull.density*blade.thickness_m
        yield dict(thickness=thickness,drain=drain,inertia=inertia,torque=torque,near=near,
            t=k*dt,commit_s=(k+1)*dt,z_m=h,omega=omega,blade_kg=raw.mass_kg[0],
            blade_pickup_kg=capacity*wetting*(1-mean)*dt,blade_drain_kg=capacity*drying*mean*dt,
            J=raw.inertia_kg_m2[0],Q=raw.torque_Nm[0],near_Q=correction[0],shaft_work_J=raw.torque_Nm[0]*omega*dt,
            initial_kg=mass.tolist(),pickup_kg=pickup.tolist(),remaining_kg=updated.tolist(),
            drain_or_reimmersion_kg=(mass+pickup-updated).tolist(),Fz=terms.force_W[:,2].sum(),
            moment=terms.moment_B.sum(0).tolist(),work_J=terms.force_W[:,2].sum()*v*dt)
        prior,mass,y = wet.fraction,updated,raw.next_wetness


def water_radius(model):
    return model.wet_step.grid.radius_m


def impact(model,speed,roll,dt,initial_wet=False, *, dynamic=False, transport_trace=None):
    geo = model.displacement
    dry = model.dry_body
    ids = geo.section_ids
    water = model.wet_step.water
    film = water.retained
    section = Sectional.build(geo,film.density,model.wet_step.hull.water_area_m2,1.,1.,"ellipsoid")
    zero = np.zeros_like(geo.centers_B)
    prior = np.zeros(len(ids)) if initial_wet else None
    mass = film.area_m2*film.density*film.thickness_m if initial_wet else np.zeros(len(ids))
    rows = {(carry,growth):[] for carry in (False,True) for growth in (False,True)}
    for k in range(round(.24/speed/dt)):
        body = pose(.12-speed*k*dt,roll,-speed)
        R,wet = immersion(geo,body)
        buoy = distributed_terms(wet,ids,R,film.density,dry.gravity_mps2)
        mass,_,retained = film.evaluate(wet.fraction,prior,mass,np.full(len(ids),-speed),dt,ids,geo.centers_B,R)
        for growth in (False,True):
            added,terms = section.evaluate(wet,ids,R,body.velocity_W,np.zeros(3),zero,zero,prior,dt,
                                           growth_scale=float(growth))
            if not growth and transport_trace is not None:
                transport_trace.append(dict(contact=0<wet.fraction.sum()<len(ids)))
            for carry in (False,True):
                loads = assemble(buoy,terms,*([retained] if carry else []),added_inertia=added)
                if transport_trace is not None:
                    transport_trace[-1][carry,growth] = np.r_[
                        loads.force_W[2]-buoy.force_W[:,2].sum(),
                        loads.moment_B-buoy.moment_B.sum(0)]
                result = solve(dry,body,loads,dt,advance=False)
                rows[carry,growth].append(np.r_[loads.force_W[2],result.acceleration_W[2],
                    terms.force_W[-len(ids):,2].sum(),loads.moment_B,wet.fraction.sum(),buoy.force_W[:,2].sum(),np.cross(wet.centroid_B,buoy.force_W@R).sum(0)])
        prior = wet.fraction
    for (carry,growth),values in rows.items():
        data = np.array(values)
        contact = (data[:,6]>0)&(data[:,6]<len(ids))
        first,last = np.flatnonzero(contact)[[0,-1]]
        peak = first+data[first:last+1,0].argmax()
        extra = {}
        if dynamic:
            force = data[:,0]-data[:,7]
            torque = data[:,3:6]-data[:,8:11]
            extra = dict(dynamic_peak_N=force[contact].max(),
                         dynamic_moment_Nms=(torque[contact].sum(0)*dt).tolist(),
                         dynamic_peak_Nm=abs(torque[contact]).max(axis=0).tolist())
        yield dict(**extra,initial_wet=initial_wet,start_s=first*dt,end_s=(last+1)*dt,
            contact_impulse_Ns=data[contact,0].sum()*dt,dynamic_Ns=(data[contact,0]-data[contact,7]).sum()*dt,
            speed=speed,roll=roll,dt=dt,carry=carry,growth=growth,peak_N=data[peak,0],
            peak_s=peak*dt,impulse_Ns=data[:,0].sum()*dt,transport_Ns=data[:,2].sum()*dt,
            moment_Nms=(data[:,3:6].sum(0)*dt).tolist(),virtual_peak_az=data[:,1].max(),
            work_J=-speed*data[:,0].sum()*dt)


def run():
    model = controlled(15)
    settings = [(1,1,i,q,n) for i in (False,True) for q in (False,True) for n in (False,True)]
    settings += [(a,b,True,True,True) for a,b in ((0,1),(.5,1),(2,1),(1,.5),(1,2))]
    save(output(13)/"film-budget.csv",[row for params in settings for row in cycle(model,*params)])
    save(output(13)/"entry-impulse.csv",[row for v in (.5,1.) for angle in (0,.25)
         for dt in (.001,.0005,.00025) for wet in (False,True) for row in impact(model,v,angle,dt,wet)])


if __name__ == "__main__":
    run()
