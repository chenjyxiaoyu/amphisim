"""Seed 17 joint derating. Hold recorded disk trajectory, vortex and applied head fixed."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from amphisim.core.frames import rotation_WB
from amphisim.environment.wake_grid import WakeGrid,depression
from .platform_checks import baseline,native,windows,output,save
from .wave_platform import controlled,WAVE
from .sensor_platform import paired


def replay(mode):
    model = controlled(17)
    water = model.wet_step.water
    _,h = native(baseline(WAVE,17,"joint"))
    base = water.grid
    grid = WakeGrid.from_spacing(base.dx/2,base.half_cells*2,base.speed) if mode=="space" else base
    frame = grid.initialize(h["wake_frame_center_m"][0])
    stride = 1 if mode=="time" else 2
    clearances = []
    for i in range(5600):
        hubs = h["rotor_position_world_m"][i]
        centers = hubs[:,:2]
        if i>=5000:
            points = hubs[:,None,:]+model.wet_step.grid.offset_B@rotation_WB(h["quaternion_wxyz"][i]).T
            xy = points.reshape(-1,3)
            eta = water.surface.sample(xy,h["t"][i]).eta_m
            wake = grid.sample(frame,xy)[0]
            vortex = depression(xy,centers,np.zeros((4,2)),.5*model.wet_step.grid.radius_m,0.,
                                h["vortex_depth_m"][i],0.)[0]
            if np.any(abs(xy[:,:2]-frame.center_m)>grid.half_cells*grid.dx):
                raise ValueError(("outside",i))
            levels = [eta,eta+wake,eta+wake+vortex]
            distances = np.array([(xy[:,2]-z).reshape(4,-1).min(1) for z in levels])
            if mode=="base":
                np.testing.assert_allclose(distances[-1],h["disk_sample_min_clearance_m"][i],rtol=1e-12,atol=1e-12)
            clearances.append(distances)
        for sub in (1,2):
            frame = grid.advance(frame,next_step=2*i+sub,stride=stride,dt_s=.0005,center=h["position_world_m"][i,:2],
                hubs=centers,width=h["wake_width_m"][i],head=h["wake_head_m"][i])
    data = np.asarray(clearances)
    rows = []
    for layer,name in enumerate(("background","detection","local")):
        for j,rotor in enumerate(model.geometry.rotor_ids):
            spans = windows(data[:,layer,j]<0)
            for a,b in spans or [(0,0)]:
                s = slice(5000+a,5000+b)
                rows.append(dict(mode=mode,layer=name,rotor=rotor,start_s=5+a*.001 if spans else None,
                    end_s=5+b*.001 if spans else None,min_m=data[:,layer,j].min(),
                    native_T_Ns=.001*h["T"][s,j].sum(),native_Q_Nms=.001*h["Q"][s,j].sum()))
    return rows


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(replay,mode) for mode in ("base","space","time")]
        sensors = [pool.submit(paired,(WAVE,17,arm,"joint")) for arm in ("baseline","delay2","delay5")]
        save(output(14)/"joint-reentry.csv",[row for job in jobs for row in job.result()])
        results = [job.result() for job in sensors]
    save(output(15)/"joint-observations.csv",[row for times,_ in results for row in times if 5<=row["used_s"]<5.6])
    save(output(15)/"joint-estimator.csv",[row for _,stats in results for row in stats])
