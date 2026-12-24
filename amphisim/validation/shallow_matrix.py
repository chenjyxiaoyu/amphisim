"""Fixed-motion shallow recovery comparisons on verified native histories."""
import argparse
import ast
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np

from amphisim.propeller.disk_shallow import apply_memory, memory_rates, targets
from amphisim.propeller.transition import evaluate as transition
from amphisim.results.schema import REGIME_CODE
from amphisim.propeller import blade_film, near_water
from amphisim.validation.contact_boundary import load, protocol
from amphisim.validation.contact_inputs import nominal_plant
from amphisim.validation.contact_control import read_json
from amphisim.validation.paired_trials import write
from amphisim.validation.joint import WINDOWS, model_for
from amphisim.validation.shallow_inputs import BASELINES, verify_native


def grid():
    for law, depth, shallow in product(("power-1","power-2","smoothstep"),(.5,1.,1.5),(0.,.01,.1)):
        yield law,depth,shallow


NOMINAL = ("power-1",1.,.01)


def config(parameters):
    law, depth, shallow = parameters
    result = dict(law="power" if law.startswith("power") else law,depth_ratio=depth,shallow_factor=shallow)
    if result["law"]=="power":
        result["exponent"]=float(law[-1])
    return result


def evaluate(model, h, parameters, memory, torque=None, initial=None):
    radius = model.wet_step.grid.radius_m
    b = model.propeller_map.params.band_m
    g, dt = model.dry_body.gravity_mps2, model.clock.dt_s
    p = [config(parameters),config(parameters if torque is None else torque)]
    depth, exponent, shallow, law = ([r.get(k,1.) for r in p] for k in
                                    ("depth_ratio","exponent","shallow_factor","law"))
    points, quadrature = h["disk_point_clearance_m"],h["disk_load_weights"]
    a, lo, cap = targets(points,quadrature,b,np.asarray(depth)*radius,exponent,shallow,law=law)
    if memory==0:
        return a,lo,cap,a,a
    w, following = np.empty_like(a), np.empty_like(a)
    rates=memory_rates(dt,radius,g,memory)
    previous=initial
    for i in range(len(a)):
        if previous is None:
            w[i]=following[i]=a[i]
        else:
            w[i],following[i]=apply_memory(a[i],lo[i],cap[i],previous,rates)
        previous=following[i]
    return a,lo,cap,w,following


def histories(frozen, include_historical=True):
    for case in BASELINES:
        folder = frozen/case.label
        record = read_json(folder/"trial.json")
        if record["status"]!="complete":
            raise ValueError(f"incomplete frozen trial {folder}")
        yield case.label,model_for(case),verify_native(folder,record),record
    if include_historical and read_json(frozen/"inputs.json")["historical"]["status"]=="verified":
        root = Path("runs/contact-control/s01-s02-final")
        h, record = load(root/"S02-verified",root/"S01","H15")
        model = nominal_plant(Path.cwd())
        _,_,_,_,_,_,_,air,contrast = protocol(h,record,model)
        h.update(disk_load_weights=model.wet_step.grid.load_weights,air_T=air[...,0],air_Q=air[...,1],
                 water_T=(air+contrast)[...,0],water_Q=(air+contrast)[...,1])
        yield "H15",model,h,record


def endpoints(h):
    air, water = (np.stack([h[f"{medium}_{c}"] for c in ("T","Q")],axis=-1) for medium in ("air","water"))
    return air,water-air


def fixed_corrections(model,h,w,air):
    if "blade_film_wetness" not in h:
        return None
    water = model.wet_step.water
    radius,band = model.wet_step.grid.radius_m,model.propeller_map.params.band_m
    up = np.maximum(0,1-2*np.sum(h["quaternion_wxyz"][:,1:3]**2,axis=1))[:,None]
    near = near_water.evaluate(water.near,background_clearance_m=h["height_background_m"],radius_m=radius,
        air_thrust_N=air[...,0],air_torque_Nm=air[...,1],thrust_water_weight=w[...,0],
        torque_water_weight=w[...,1],wet_fraction=h["disk_wet_fraction"],up_cosine=up)
    film = blade_film.evaluate(water.blade,h["blade_film_wetness"],h["disk_wet_fraction"],h["rpm"]*np.pi/30,
        h["height_local_m"],w[...,1],air[...,1],near.torque_increment_Nm,radius=radius,band=band,
        density=model.wet_step.hull.water_density_kg_m3,dt_s=model.clock.dt_s)
    return (np.stack((near.thrust_increment_N,near.torque_increment_Nm),axis=-1),
            np.stack((np.zeros_like(film.torque_Nm),film.torque_Nm),axis=-1))


def total_fixed(model,h,w,air,direct):
    terms = fixed_corrections(model,h,w,air)
    if terms is None:
        return None
    near,film = terms
    return air+direct+(near+film)


def metrics(t,y,start,stop):
    eligible = np.flatnonzero((t>=start)&(t<stop))
    dt = np.maximum(0,np.minimum(t[1:],stop)-np.maximum(t[:-1],start))
    if not eligible.size and not dt.any():
        return dict(peak=None, peak_s=None, impulse=None, abs_impulse=None, trapezoid=None)
    if not eligible.size:
        eligible = np.flatnonzero(dt)
    index = eligible[np.argmax(np.abs(y[eligible]))]
    left,right = np.maximum(t[:-1],start), np.minimum(t[1:],stop)
    active=dt>0
    trapezoid = np.dot(dt[active],(np.interp(left[active],t,y)+np.interp(right[active],t,y))/2)
    return dict(peak=float(y[index]),peak_s=float(t[index]),impulse=float(dt@y[:-1]),
                abs_impulse=float(dt@np.abs(y[:-1])),trapezoid=float(trapezoid))


def event_windows(h,r,band):
    t=h["t"]
    all_windows = dict(full=(t[0],np.nextafter(t[-1],np.inf)),**WINDOWS)
    for field in ("height_background_m","height_local_m"):
        x=h[field][:,r]
        idx=np.flatnonzero((x[:-1]>=0)!=(x[1:]>=0))
        for i in idx:
            s=t[i]-x[i]*(t[i+1]-t[i])/(x[i+1]-x[i])
            all_windows[f"{field}/{i}/{'exit' if x[i+1]>=0 else 'entry'}"]=(s-.1,s+.1)
    dry=h["disk_point_clearance_m"][:,r].min(axis=1)>=band
    bounds=np.flatnonzero(np.diff(np.r_[False,dry,False])).reshape(-1,2)
    for lo,hi in bounds:
        all_windows[f"dry/{lo}"]=(t[lo], t[min(hi,len(t)-1)])
    return all_windows


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixed(frozen,out):
    out.mkdir(parents=True,exist_ok=True)
    checks=prescribed_checks()
    fixed_rows,windows,bins,effects=[],[],[],[]
    for name,model,h,record in histories(frozen):
        t=h["t"]
        band,radius=model.propeller_map.params.band_m,model.wet_step.grid.radius_m
        air,contrast=endpoints(h)
        actual_windows=[event_windows(h,r,band) for r in range(4)]
        events=[{name:bounds for name,bounds in item.items() if name.startswith("height_")}
                for item in actual_windows]
        indices=np.digitize(-h["disk_point_clearance_m"]/radius,[0,.05,.1,.25,.5,1.,1.5])
        initial=None if name=="H15" else read_json(frozen/name/"initial.json")["state"]["medium"]["weights"]
        initial=None if initial is None else np.asarray(initial)
        reference = hub_weights(model, h)
        for params,memory in list(product(grid(),(0.,1.)))+[(("power-1",1.,1.),0.), (("hub_curve",1.,0.),1.)]:
            label,depth,shallow=params
            if label=="hub_curve":
                a=w=reference
            else:
                a,lo,cap,w,nxt=evaluate(model,h,params,memory,initial=initial)
            direct=w*contrast
            total=total_fixed(model,h,w,air,direct)
            if name!="H15" and params==NOMINAL and memory==1:
                for actual,expected in ((a,h["weight_target"]),(w,h["weight_used"]),(nxt,h["weight_next"]),
                                        (total,np.stack((h["T"],h["Q"]),axis=-1))):
                    np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)
            dx=np.diff(contrast,axis=0)*(w[1:]+w[:-1])/2
            dw=np.diff(w,axis=0)*(contrast[1:]+contrast[:-1])/2
            np.testing.assert_allclose(dx+dw,np.diff(direct,axis=0),rtol=1e-12,atol=1e-12)
            if label!="hub_curve":
                points=h["disk_point_clearance_m"]
                wet=np.clip((band-points)/(2*band),0,1)
                x=np.clip(-points/(radius*depth),0,1)
                curve=x*x*(3-2*x) if label=="smoothstep" else x**int(label[-1])
                contribution=(wet*(shallow+(1-shallow)*curve))[...,None]*h["disk_load_weights"]
                recovered=contribution.sum(axis=2)
                np.testing.assert_allclose(recovered*contrast+(w-a)*contrast,direct,rtol=1e-12,atol=1e-12)
            for r,rotor in enumerate(("M1","M2","M3","M4")):
                for c,channel in enumerate(("T","Q")):
                    key=dict(history=name,law=label,depth=depth,shallow=shallow,memory=memory,rotor=rotor,channel=channel)
                    effects.append(dict(key,speed_delta=dx[:,r,c].sum(),weight_delta=dw[:,r,c].sum(),
                        speed_abs=np.abs(dx[:,r,c]).sum(),weight_abs=np.abs(dw[:,r,c]).sum()))
                    if label!="hub_curve":
                        for k in range(8):
                            subtotal=np.sum(np.where(indices[:,r]==k,contribution[:,r,:,c],0.),axis=-1)*contrast[:,r,c]
                            bins.append(dict(key,bin=k,impulse=np.dot(np.diff(t),subtotal[:-1])))
                        bins.append(dict(key,bin="memory",impulse=np.dot(np.diff(t),((w-a)*contrast)[:-1,r,c])))
                    for kind,data in (("direct",direct),("total",total)):
                        if data is None:
                            continue
                        for window,(start,stop) in actual_windows[r].items():
                            overlap=window in events[r] and any(
                                name!=window and lo<stop and start<hi for name,(lo,hi) in events[r].items())
                            row=dict(key,kind=kind,window=window,start=start,stop=stop,
                                     event_overlap=overlap,event_count=len(events[r]),
                                     truncated=start<t[0] or stop>np.nextafter(t[-1],np.inf),
                                     **metrics(t,data[:,r,c],start,stop))
                            if window in ("full",*WINDOWS):
                                fixed_rows.append(row)
                            else:
                                windows.append(row)
        print("fixed",name,flush=True)
    if any(row["history"]=="H15" for row in fixed_rows):
        checks["historical_comparisons"]=s05_checks(fixed_rows)
    write(out/"checks.json",checks)
    effects.extend(factor_effects(fixed_rows))
    for file,rows in (("fixed",fixed_rows),("windows",windows),("depth-bins",bins),("effects",effects)):
        write_csv(out/f"{file}.csv",rows)


def hub_weights(model,h):
    binding=nominal_plant(Path.cwd()).wet_step
    if "weight_used" in h and "disk_offset_B" not in h:
        return h["weight_used"]
    labels=np.array(sorted(REGIME_CODE,key=REGIME_CODE.get))
    radius=model.wet_step.grid.radius_m
    g,dt=model.dry_body.gravity_mps2,model.clock.dt_s
    local=h["height_local_m"]
    target=transition(model.propeller_map,binding.curve,h["rpm"],h["wet_reference_rpm"],
        labels[h["regime"].astype(int)],local,dt,gravity_mps2=g,strategy=model.wet_step.depth_law,
        vortex_reference_m=h["vortex_reference_depth_m"],coupled=True,ventilation=model.wet_step.ventilation,
        disk_wet_fraction=h["disk_wet_fraction"]).target
    used=np.empty_like(target)
    ceiling=np.clip(2*(1-np.maximum(local,0)/radius),0,1)
    previous=target[0]
    for i,a in enumerate(target):
        used[i]=np.minimum(previous,ceiling[i,:,None]) if i else a
        tau=np.sqrt(radius/g)*(.25+.5*(a>used[i]))
        previous=used[i]+(a-used[i])*(-np.expm1(-dt/tau))
    return used


def prescribed_checks():
    from amphisim.core.frames import rotation_WB
    model=nominal_plant(Path.cwd())
    grid=model.wet_step.grid
    r,b=grid.radius_m,model.propeller_map.params.band_m
    count=0
    for angle,velocity in product((0.,-.23,.23),(-.25,.25)):
        vertical=(grid.offset_B@rotation_WB(np.array([np.cos(angle/2),0.,np.sin(angle/2),0.])).T)[...,2]
        extent=1.5*r+r*abs(np.sin(angle))+b
        t=np.linspace(0,2*extent/abs(velocity),1401)
        hub=-extent*np.sign(velocity)+velocity*t
        h=hub[:,None,None]+vertical
        for parameters in grid_parameters_examples():
            a,_,cap=targets(h,grid.load_weights,b,r*parameters[1],config(parameters).get("exponent",1.),
                            parameters[2],law=config(parameters)["law"])
            np.testing.assert_array_equal(a[0],0. if velocity<0 else 1.)
            np.testing.assert_array_equal(a[-1],1. if velocity<0 else 0.)
            if np.any(np.diff(a,axis=0)*np.sign(velocity)>1e-12) or np.any(a>cap):
                raise ValueError("prescribed motion is inconsistent with monotone local recovery")
            for rpm in (0.,120.,1500.,3000.,5000.):
                air=model.propeller_map.lookup(rpm,"air")
                water=model.propeller_map.lookup(rpm,"water")
                load=a*np.array([water.T_N-air.T_N,water.Q_Nm-air.Q_Nm])
                if rpm==0:
                    np.testing.assert_array_equal(load,0.)
                count+=1
    points=np.array([b,0.,-b,-r/4,-r/2,-3*r/4,-r])[:,None,None]*np.ones_like(grid.offset_B[...,0])
    for parameters in grid_parameters_examples():
        law=config(parameters)
        a,_,_=targets(points,grid.load_weights,b,r,law.get("exponent",1.),.01,law=law["law"])
        x=np.clip(-points[:,0,0]/r,0.,1.)
        f=np.clip((b-points[:,0,0])/(2*b),0.,1.)
        if law["law"]=="smoothstep":
            expected=f*(.01+.99*np.array([0.,0.,(b/r)**2*(3-2*b/r),.15625,.5,.84375,1.]))
        else:
            expected=f*(.01+.99*x**law["exponent"])
        np.testing.assert_allclose(a,np.broadcast_to(expected[:,None,None],a.shape),atol=1e-12,rtol=1e-12)
    clear=np.full_like(grid.offset_B[...,0],b)
    inner=np.argmin(np.linalg.norm(grid.offset_B,axis=-1),axis=1)
    outer=np.argmax(np.linalg.norm(grid.offset_B,axis=-1),axis=1)
    def annular(indices):
        x=clear.copy()
        x[np.arange(4),indices]=-r
        return targets(x,grid.load_weights,b,r)[0]
    if not np.all(annular(outer)>annular(inner)):
        raise ValueError("outer-ring wetting did not exceed inner-ring wetting")
    # Start deep, stop the shafts in the soft band, restart after complete exit, then re-enter.
    sentinels=np.linspace(-2*r,2*r,1601)
    hub=np.r_[sentinels, sentinels[-2::-1], sentinels[1:]]
    histories=hub[:,None,None]+np.zeros_like(grid.offset_B[...,0])
    speeds=np.interp(hub,(-2*r,-b,0.,b,2*r),(1200.,0.,0.,0.,5000.))
    air=model.propeller_map.lookup(speeds,"air")
    water=model.propeller_map.lookup(speeds,"water")
    contrast=np.stack((water.T_N-air.T_N,water.Q_Nm-air.Q_Nm),axis=-1)[:,None,:]
    for law in grid_parameters_examples():
        _,_,_,used,following=evaluate(model,dict(disk_point_clearance_m=histories,
                                     disk_load_weights=grid.load_weights), law,1.)
        np.testing.assert_array_equal((used*contrast)[speeds==0.],0.)
        np.testing.assert_array_equal(used[hub>=b],0.)
        np.testing.assert_array_equal(following[hub>=b],0.)
        if not np.any(used[1601:3200]>0.):
            raise ValueError("contact did not recover after re-entry")
    return dict(prescribed_arms=count,platforms=7,annular_exchange="passed",
                repeated_entry_and_restart="passed")


def grid_parameters_examples():
    return (NOMINAL,("power-2",1.,.01),("smoothstep",1.,.01))


def s05_checks(rows):
    path=Path("runs/contact-control/s05-s06/S05/target-matrix.csv")
    lookup={(row["depth"],row["shallow"],row["law"]):(row["peak"],row["impulse"]) for row in rows
            if row["history"]=="H15" and row["memory"]==1 and row["rotor"]=="M1"
            and row["channel"]=="T" and row["kind"]=="direct" and row["window"]=="full"}
    checks=0
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["case"] not in ("shallow","disk_shallow") or row["rotor"]!="M1" or row["channel"]!="T":
                continue
            distribution,param,memory=ast.literal_eval(row["factors"])
            if distribution!="radial" or memory!=1 or any(isinstance(v,list) for v in param.values()):
                continue
            key=param.get("depth_ratio",1.),param.get("shallow",.01),f"power-{param.get('exponent',1.):g}"
            np.testing.assert_allclose(lookup[key],[float(row["peak"]),float(row["impulse"])],
                                      rtol=1e-12,atol=1e-12)
            checks+=1
    if checks!=6:
        raise ValueError(f"expected six historical comparisons, received {checks}")
    return checks


def factor_effects(rows):
    from collections import defaultdict
    groups=defaultdict(dict)
    group_fields=("history","rotor","channel","window")
    names=("law","depth","shallow","memory")
    levels=(("power-1","power-2","smoothstep"),(.5,1.,1.5),(0.,.01,.1),(0.,1.))
    for row in rows:
        if row["kind"]=="direct" and row["law"]!="hub_curve" and row["shallow"]!=1. and row["peak"] is not None:
            key=tuple(row[k] for k in group_fields)
            groups[key][tuple(row[k] for k in names)]=np.array([row["peak"],row["impulse"]])
    for key,values in groups.items():
        if len(values)!=54:
            continue
        identity=dict(zip(group_fields,key,strict=True))
        for index,options in enumerate(levels):
            rest=tuple(i for i in range(len(names)) if i!=index)
            for settings in product(*(levels[i] for i in rest)):
                params=dict(zip(rest,settings,strict=True))
                base=tuple(params.get(i,options[0]) for i in range(len(names)))
                for variant in options[1:]:
                    changed=tuple(params.get(i,variant) for i in range(len(names)))
                    delta=values[changed]-values[base]
                    yield dict(identity,effect=names[index],base=str(base),variant=str(changed),
                               peak_delta=delta[0],impulse_delta=delta[1])
        for first,second in combinations(range(len(names)),2):
            rest=tuple(i for i in range(len(names)) if i not in (first,second))
            for settings in product(*(levels[i] for i in rest)):
                params=dict(zip(rest,settings,strict=True))
                lows=dict(params)|{first:levels[first][0],second:levels[second][0]}
                def load(parameters):
                    return values[tuple(parameters[i] for i in range(len(names)))]
                for x,y in product(levels[first][1:],levels[second][1:]):
                    a=load(lows|{first:x})-load(lows)
                    b=load(lows|{first:x,second:y})-load(lows|{second:y})
                    delta=b-a
                    yield dict(identity,effect=f"{names[first]}_by_{names[second]}",
                               base=str(tuple(lows[i] for i in range(len(names)))), variant=str((x,y)),
                               peak_delta=delta[0],impulse_delta=delta[1],
                               peak_reversal=bool(a[0]*b[0]<0),impulse_reversal=bool(a[1]*b[1]<0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    fixed(args.frozen,args.output)
