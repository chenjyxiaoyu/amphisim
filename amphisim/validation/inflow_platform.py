"""R12 external advance ratio and independent two-blade geometric samples."""
import json
from pathlib import Path
import numpy as np

from amphisim.core.frames import rotation_WB
from amphisim.propeller.disk import DiskGrid
from amphisim.propeller.disk_shallow import targets
from .platform_checks import baseline, ROOT, native, inflow, passages, save, output, windows
from .wave_platform import controlled, WAVE


def clearance(x,t,kind):
    z = .025*np.cos(4*np.pi*t/.3)
    if kind=="tilt":
        return z[:,None,None]+.25*x
    if kind=="crest":
        return z[:,None,None]-.03*np.exp(-((x-.05)/.015)**2)
    return np.full_like(x,{"dry":.1,"deep":-.2,"symmetric":-.02}[kind])


def phase(model, rpm, count, kind):
    grid = model.wet_step.grid
    params = model.propeller_map.params
    vehicle = json.loads(Path("configs/vehicles/quad_x_1400.json").read_text())
    spin = np.array([r["spin"] for r in vehicle["rotors"]])
    t = np.arange(601)*.0005
    radial = np.linalg.norm(grid.offset_B[:,::grid.sectors],axis=-1)
    weights = np.repeat(grid.load_weights[:,::grid.sectors],2,axis=1)*grid.sectors/2
    air,water = [model.propeller_map.lookup(np.full(4,rpm),m) for m in ("air","water")]
    disks = []
    for scale in (1,2):
        sample = DiskGrid.build(grid.axis_B,grid.radius_m,params.hubR,rings=4*scale,sectors=12*scale)
        x = np.broadcast_to(sample.offset_B[...,0],(len(t),4,48*scale**2))
        disks.append(targets(clearance(x,t,kind),sample.load_weights,params.band_m,grid.radius_m)[0][:-1].mean(0))
    for index in range(count):
        theta = index*np.pi/count + t[:,None]*spin*rpm*np.pi/30
        x = (np.cos(theta[...,None,None]+np.array([0,np.pi]))*radial[None,:,:,None]).reshape(len(t),4,-1)
        h = clearance(x,t,kind)
        w = targets(h,weights,params.band_m,grid.radius_m)[0]
        for j,rotor in enumerate(model.geometry.rotor_ids):
            for c,k in enumerate(("T_N","Q_Nm")):
                low,high = getattr(air,k)[j],getattr(water,k)[j]
                load = low+w[:-1,j,c]*(high-low)
                yield dict(case=kind,rpm=rpm,count=count,index=index,rotor=rotor,channel=k,
                    disk48=low+disks[0][j,c]*(high-low),disk192=low+disks[1][j,c]*(high-low),
                    contact_s=(h[:-1,j].min(-1)<0).sum()*.0005,mean=load.mean(),impulse=load.sum()*.0005)


def run():
    folder = output(12)
    flows,counts,sweep = [],[],[]
    for seed in (15,17):
        model = controlled(seed)
        surface = model.wet_step.water.surface
        _,h = native(baseline(WAVE,seed))
        t = h["t"]
        rotation = np.array([rotation_WB(q) for q in h["quaternion_wxyz"]])
        axes = rotation@model.wet_step.grid.axis_B.T
        velocity = h["velocity_world_mps"][:,None,:]+np.cross(h["omega_body_radps"][:,None,:],
                   model.geometry.hub_arm_B)@rotation.transpose(0,2,1)
        fluid = np.array([surface.sample(p,s).velocity_W for s,p in zip(t,h["rotor_position_world_m"])])
        relative = velocity-np.where(h["height_background_m"][...,None]<0,fluid,0.)
        axis = axes.transpose(0,2,1)
        j,trans = inflow(relative,axis,h["rpm"],model.propeller_map.params.D)
        axial = (relative*axis).sum(-1)
        for i,rotor in enumerate(model.geometry.rotor_ids):
            for k,time in enumerate(t):
                flows.append(dict(seed=seed,rotor=rotor,t=time,rpm=h["rpm"][k,i],axis_W=axis[k,i].tolist(),
                    axial_mps=axial[k,i],transverse_mps=trans[k,i],J=j[k,i],low=h["rpm"][k,i]<300,
                    fluid="wave" if h["height_background_m"][k,i]<0 else "still_air"))
            for a,b in windows(h["disk_sample_min_clearance_m"][:-1,i]<0):
                counts.append(dict(case=seed,rotor=rotor,start=t[a],end=t[b],
                    passages=passages(t[a:b+1],h["rpm"][a:b+1,i],2)))
    for rpm in (120,300,1000,5000):
        for duration in (.001,1.):
            counts.append(dict(case=rpm,rotor="all",start=0,end=duration,passages=passages([0,duration],[rpm]*2,2)))
        for kind in ("dry","deep","symmetric","tilt","crest"):
            for count in (8,16):
                sweep.extend(phase(model,rpm,count,kind))
    save(folder/"inflow.csv",flows)
    save(folder/"blade-passage.csv",counts)
    save(folder/"phase-sweep.csv",sweep)


if __name__ == "__main__":
    run()
