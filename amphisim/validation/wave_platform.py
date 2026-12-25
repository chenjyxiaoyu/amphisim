"""R14 background derivatives, single-factor moving-grid response, native events."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from amphisim.core.types import relax
from amphisim.environment.spectrum import generate
from amphisim.environment.water_surface import LinearWaves, StillWater
from amphisim.environment.wake_grid import WakeGrid, depression
from .platform_checks import baseline, output, save, native, ROOT, windows
from .contact_closed import make_model, WAVE
from .paired_trials import write


def controlled(seed):
    return make_model(Path.cwd(),WAVE,"W",.001,1,seed)


def derivatives(surface):
    p = np.array([[.1,-.2,-.04]])
    v = np.array([.35,.1,0])
    eps = 1e-6
    t = .43
    base = surface.sample(p,t)
    def change(direction,rate):
        plus = surface.sample(p+eps*direction,t+eps*rate)
        minus = surface.sample(p-eps*direction,t-eps*rate)
        return (plus.eta_m-minus.eta_m)/(2*eps)
    slope = np.array([change(d,0)[0] for d in np.eye(3)[:2]])
    acceleration = (surface.sample(p,t+eps).velocity_W-surface.sample(p,t-eps).velocity_W)/(2*eps)
    return dict(eta_m=base.eta_m[0],velocity=base.velocity_W.tolist(),acceleration=base.acceleration_W.tolist(),
        slope_error=abs(slope-base.slope).max(),fixed_error=abs(change(0,1)-base.eta_rate_mps).max(),
        moving_error=abs(change(v,1)-base.eta_rate_mps-base.slope@v[:2]).max(),
        acceleration_error=abs(acceleration-base.acceleration_W).max())


def impulse(grid,hubs,count,stride,mode):
    center = np.zeros(2)
    frame = grid.initialize(center)
    width = np.full(4,.09)
    history = []
    depth = np.zeros(4)
    for k in range(1200):
        head = .01*(np.arange(4)<count)*(k<200)
        if mode=="grid":
            value = grid.sample(frame,hubs,(k-frame.step)*.0005)[0]
            frame = grid.advance(frame,next_step=k+1,stride=stride,dt_s=.0005,
                center=np.array([.25 if k>=800 else 0.,0.]),hubs=hubs,width=width,head=head)
        elif mode=="analytic":
            value = depression(hubs,hubs,np.zeros_like(hubs),width,0.,depth,0.)[0]
            depth = relax(depth,head,.0005,np.sqrt(width/9.80665))
        else:
            value = np.zeros(4)
        history.append(value)
    return np.asarray(history),frame


def run():
    folder = output(14)
    model = controlled(15)
    wave = model.wet_step.water.surface.components
    surfaces = {"still":StillWater(),"zero":LinearWaves(replace(wave,amplitude_m=wave.amplitude_m*0)),
        "regular":LinearWaves(generate("travel",period_s=1.5,amplitude_m=.03,depth_m=2.)),
        "15":LinearWaves(wave),"17":controlled(17).wet_step.water.surface,
        "amplitude":LinearWaves(replace(wave,amplitude_m=wave.amplitude_m*1.2)),
        "direction":LinearWaves(replace(wave,wavevector_radpm=wave.wavevector_radpm@np.array([[0,1],[-1,0]])))}
    write(folder/"waves.json",{key:vars_for_wave(s.components) for key,s in surfaces.items() if key!="still"})
    checks = [dict(case=key,**derivatives(s)) for key,s in surfaces.items()]
    save(folder/"surface-checks.csv",checks)
    rows = []
    hubs = model.geometry.hub_arm_B[:,:2]
    t = np.arange(1200)*.0005
    points = np.column_stack((hubs,np.zeros(4)))
    background = np.array([surfaces["15"].sample(points,time).eta_m for time in t])
    vortex = np.array([depression(hubs,hubs,np.zeros_like(hubs),.045,0.,
                       np.full(4,.002 if .05<=time<.15 else 0.),0.)[0] for time in t])
    for mode,scale,stride in (("off",1,2),("analytic",1,2),("grid",1,2),("grid",2,2),("grid",1,1)):
        grid = WakeGrid.build(model.wet_step.grid.radius_m,.2,model.dry_body.gravity_mps2,refinement=scale)
        for count in (0,1,2,4):
            history,frame = impulse(grid,hubs,count,stride,mode)
            for j,rotor in enumerate(model.geometry.rotor_ids):
                y = history[:,j]
                detect = background[:,j]+y
                local = detect+vortex[:,j] if mode!="off" and count else detect
                active = np.flatnonzero(abs(y[200:])>1e-4)
                rows.append(dict(mode=mode,dx=grid.dx,period_s=stride*.0005,sources=count,rotor=rotor,
                    background_peak_m=background[:,j].max(),detection_peak_m=detect.max(),
                    local_peak_m=local.max(),vortex_m=abs(local-detect).max(),
                    crossings=int(np.count_nonzero(np.diff(local>=0))),peak_m=y.min(),neighbor_or_self_m=abs(y).max(),recovery_s=None if len(active) and
                    active[-1]==999 else (active[-1]+1)*.0005 if len(active) else 0.,
                    remap_m=frame.center_m.tolist(),outside=bool(np.any(abs(hubs-frame.center_m)>grid.half_cells*grid.dx))))
    save(folder/"wake-response.csv",rows)
    events = []
    for seed in (15,17):
        _,h = native(baseline(WAVE,seed))
        for j,rotor in enumerate(model.geometry.rotor_ids):
            for layer in ("height_background_m","height_detection_m","height_local_m","disk_sample_min_clearance_m"):
                for a,b in windows(h[layer][:-1,j]<0):
                    s = slice(a,b)
                    events.append(dict(seed=seed,rotor=rotor,layer=layer,start=h["t"][a],end=h["t"][b],
                        impulse_Ns=np.diff(h["t"])[s]@h["T"][s,j],
                        wake_m=abs(h["height_background_m"][s,j]-h["height_detection_m"][s,j]).max(),
                        vortex_m=abs(h["height_detection_m"][s,j]-h["height_local_m"][s,j]).max()))
    save(folder/"wave-events.csv",events)


def vars_for_wave(wave):
    return {k:getattr(wave,k) for k in wave.__slots__}


if __name__ == "__main__":
    run()
