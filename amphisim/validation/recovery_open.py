"""Independent still-water probes. Prescribed shaft inputs are stress tests."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np

from amphisim.validation.shallow_closed import Pair, prepared, WAVE
from amphisim.validation.shallow_matrix import evaluate, metrics, write_csv
from amphisim.validation.shallow_shaft import simulate_shafts, validate_energy
from amphisim.propeller.transition import evaluate as transition


def motion(us,tilt,mode,grid,rpm):
    ticks = np.arange((480000 if mode=="return" else 240000)//us+1)*us
    t = ticks/1e6
    z = .25*(t-.12)
    if mode=="entry":
        z = -z
    if mode=="return":
        z = .03-.25*abs(t-.24)
    height = np.repeat(z[:,None],4,axis=1)
    points = height[...,None]+np.sin(tilt)*grid.offset_B[...,0]
    command = np.where(ticks//1000<140,.12,.3)
    speed = np.full_like(t,rpm)
    if mode=="return":
        speed += (5000-rpm)*np.clip((t-.14)/.1,0,1)
    return dict(t=t,height_local_m=height,height_background_m=height,
        disk_point_clearance_m=points,disk_load_weights=grid.load_weights,
        disk_wet_fraction=(points<0).mean(axis=-1),duty=np.repeat(command[:,None],4,axis=1),
        rpm=np.repeat(speed[:,None],4,axis=1),
        quaternion_wxyz=np.tile([np.cos(tilt/2),np.sin(tilt/2),0,0],(len(t),1)))


def hub_reference(model,h,mode):
    # Frozen reference rpm, flat surface and no ventilation correction isolate contact.
    state = np.full(h["rpm"].shape,"entering" if mode=="entry" else "exiting",dtype="U10")
    if mode=="return":
        state[h["t"]>.24] = "entering"
    target = transition(model.propeller_map,model.wet_step.curve,h["rpm"],
        np.full_like(h["rpm"],120.),state,h["height_local_m"],model.clock.dt_s,
        strategy=model.wet_step.depth_law).target
    radius = model.wet_step.grid.radius_m
    ceiling = np.clip(2*(1-np.maximum(h["height_local_m"],0)/radius),0,1)
    weights = np.empty_like(target)
    next_w = target[0]
    for i,a in enumerate(target):
        weights[i] = np.minimum(next_w,ceiling[i,:,None])
        tau = np.sqrt(radius/model.dry_body.gravity_mps2)*(.25+.5*(a>weights[i]))
        next_w = weights[i]+(a-weights[i])*(-np.expm1(-model.clock.dt_s/tau))
    return weights


def probe(args):
    out,us,scale,tilt,mode,rpm,law = args
    model,_ = prepared(Pair(WAVE,us=us,scale=scale))
    h = motion(us,tilt,mode,model.wet_step.grid,rpm)
    weights = (hub_reference(model,h,mode) if law=="hub_curve" else
               evaluate(model,h,(law,1.,.01),1.)[3])
    air,wet = [model.propeller_map.lookup(h["rpm"],k) for k in ("air","water")]
    fixed = np.stack((wet.T_N-air.T_N,wet.Q_Nm-air.Q_Nm),axis=-1)*weights
    y = simulate_shafts(model,h,weights,near=False,film=False)
    validate_energy(y,model)
    free = np.stack([y["direct_T"],y["direct_Q"]],axis=-1)
    key = f"{us}-{scale}-{tilt}-{mode}-{rpm}-{law}"
    np.savez_compressed(out/(key+".npz"),t=h["t"],fixed=fixed,free=free,
                        duty=h["duty"],rpm=y["rpm"],weights=weights)
    rows = []
    for arm,data in (("fixed",fixed),("free",free)):
        for j,k in product(range(4),range(2)):
            rows.append(dict(key=key,us=us,scale=scale,tilt=tilt,mode=mode,rpm=rpm,law=law,
                arm=arm,rotor=f"M{j+1}",channel="TQ"[k],
                **metrics(h["t"],data[:,j,k],0,np.nextafter(h["t"][-1],np.inf))))
    return rows


def run_open(out):
    out.mkdir(exist_ok=True)
    jobs = [(out,u,s,a,m,v,l) for u,s in ((1000,1),(500,1),(250,1),(1000,2),(1000,4))
            for a,m in [*product((0.,.23,-.23),("exit","entry")),(.23,"return")]
            for v in ((120,) if m=="return" else (120,1500,5000))
            for l in ("hub_curve","power-1","power-2","smoothstep")]
    with ProcessPoolExecutor(8) as pool:
        rows = pool.map(probe,jobs)
        write_csv(out/"loads.csv",[r for batch in rows for r in batch])



def compare_open(out):
    import csv
    from amphisim.validation.divergence import investigate
    from amphisim.validation.joint_analysis import direction

    with (out/"loads.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    def key(row):
        return tuple(row[k] for k in ("tilt","mode","rpm","arm","rotor","channel","us","scale","law"))
    index = {key(r):r for r in rows}
    if len(index)!=380*16 or len(rows)!=len(index):
        raise ValueError("incomplete open-loop study")
    comparisons = []
    for k,r in index.items():
        u,s = map(int,k[-3:-1])
        if (u,s)==(1000,1):
            continue
        coarse = k[:-3]+(str(min(1000,u*2)),str(max(1,s//2)),k[-1])
        base = index[coarse]
        for metric,fraction in (("peak",.05),("impulse",.02),("trapezoid",.02)):
            a,b = float(base[metric]),float(r[metric])
            check = investigate(a,b,r["channel"],fraction)
            x = float(index[coarse[:-1]+("hub_curve",)][metric])
            y = float(index[k[:-1]+("hub_curve",)][metric])
            both = check["stable"] and investigate(x,y,r["channel"],fraction)["stable"]
            comparisons.append(dict(coarse_key=base["key"],fine_key=r["key"],metric=metric,
                axis="time" if s==1 else "grid",arm=r["arm"],channel=r["channel"],rotor=r["rotor"],
                **check,direction_vs_hub=direction(x,a,y,b,both)))
    write_csv(out/"differences.csv",comparisons)
