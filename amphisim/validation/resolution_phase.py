"""Replay local free-surface geometry at fixed body, shaft and wake inputs."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from amphisim.core.frames import rotation_WB
from amphisim.environment.wake_grid import depression
from amphisim.propeller.disk import DiskGrid
from .resolution_replay import CASES, DEST, history, model, save


def phase(name):
    info,h = history(name)
    m = model(info['job'])
    water = m.wet_step.water
    grid = water.grid
    disk = m.wet_step.grid
    frame = grid.initialize(h['wake_frame_center_m'][0])
    layouts = [(scale,offset,DiskGrid.build(disk.axis_B,disk.radius_m,rings=4*scale,
                sectors=12*scale,phase_cells=offset)) for scale in (1,2,4) for offset in (0,.25,.5)]
    np.testing.assert_allclose(layouts[0][2].offset_B,disk.offset_B,atol=1e-12)
    peak,rotor = np.unravel_index(abs(h['T']).argmax(),h['T'].shape)
    targets = [(peak,rotor),(4427,0) if 'seed15' in name else (5320,2)]
    rows = []
    for i in range(max(t for t,j in targets)+6):
        hubs = h['rotor_position_world_m'][i]
        for t,j in targets:
            if abs(i-t)>5:
                continue
            for scale,offset,layout in layouts:
                xyz = hubs[j]+layout.offset_B[j]@rotation_WB(h['quaternion_wxyz'][i]).T
                bg = water.surface.sample(xyz,h['t'][i],geometry_only=slice(None)).eta_m
                pit = depression(xyz,hubs[:,:2],0.,disk.radius_m/2,0.,h['vortex_depth_m'][i],0.)[0]
                z = xyz[:,2]-bg-grid.sample(frame,xyz)[0]-pit
                if scale==1 and offset==0:
                    np.testing.assert_allclose(z.min(),h['disk_min_clearance_m'][i,j],atol=1e-10,rtol=0)
                rows.append(dict(name=name,center=t,index=i,rotor=j+1,points=len(z),offset=offset,
                                 minimum=z.min(),wet=np.clip((.005-z)/.01,0,1).mean()))
        frame = grid.advance(frame,next_step=i+1,stride=1,dt_s=.001,center=h['position_world_m'][i,:2],
                             hubs=hubs[:,:2],width=h['wake_width_m'][i],head=h['wake_head_m'][i])
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        save(DEST/'phase.csv',[row for rows in pool.map(phase,CASES) for row in rows])
