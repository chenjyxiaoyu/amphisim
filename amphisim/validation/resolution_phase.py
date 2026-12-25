"""Replay local free-surface geometry at fixed body, shaft and wake inputs."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from amphisim.core.frames import rotation_WB
from amphisim.environment.wake_grid import depression
from amphisim.propeller.disk import DiskGrid
from amphisim.propeller.transition import DirectionState, classify, evaluate
from amphisim.results.schema import REGIME_CODE
from .resolution_replay import CASES, DEST, history, verified_model, save


def decision(previous,h,i,j,radius,wet,lo,hi):
    # The reference rpm and wake history are explicitly frozen. Only the direction is used.
    return classify(previous,time_s=h['t'][i],clearance_m=h['height_local_m'][i,j],
        clearance_rate_mps=h['clearance_rate_mps'][i,j],wet_fraction=wet,
        min_local_m=lo,max_local_m=hi,max_background_m=0.,rpm=h['rpm'][i,j],
        radius_m=radius,band_m=.005)


def loads(m,h,i,j,wet,regime,previous):
    binding = m.wet_step
    water = binding.water
    names = {v:k for k,v in REGIME_CODE.items()}
    regimes = [names[n] for n in h['regime'][i]]
    regimes[j] = regime
    fraction = h['disk_wet_fraction'][i].copy()
    fraction[j] = wet
    return evaluate(m.propeller_map,binding.curve,h['rpm'][i],h['wet_reference_rpm'][i],
        regimes,h['height_local_m'][i],.001,gravity_mps2=m.dry_body.gravity_mps2,
        strategy=binding.depth_law,previous_weight=previous,memory_scale=water.memory_scale,
        coupled=water.coupled,background_clearance_m=h['height_background_m'][i],
        vortex_reference_m=h['vortex_reference_depth_m'][i],ventilation=binding.ventilation,
        disk_wet_fraction=fraction,contact=binding.contact)


def phase(name):
    info,h = history(name)
    m = verified_model(name,info)
    water = m.wet_step.water
    grid = water.grid
    disk = m.wet_step.grid
    frame = grid.initialize(h['wake_frame_center_m'][0])
    layouts = [(scale,offset,DiskGrid.build(disk.axis_B,disk.radius_m,rings=4*scale,
                sectors=12*scale,phase_cells=offset)) for scale in (1,2,4) for offset in (0,.25,.5)]
    np.testing.assert_allclose(layouts[0][2].offset_B,disk.offset_B,atol=1e-12)
    peak,rotor = np.unravel_index(abs(h['T']).argmax(),h['T'].shape)
    targets = [(peak,rotor),(4427,0) if 'seed15' in name else (5320,2)]
    j = targets[1][1]
    free = h['disk_min_clearance_m'][:,j]>=.005
    boundaries = np.flatnonzero(free[1:]!=free[:-1])+1
    for i in boundaries:
        if 5<i<len(free)-6 and all(abs(i-t)>10 or j!=r for t,r in targets):
            targets.append((int(i),j))
    rows = []
    directions = {j:DirectionState() for t,j in targets}
    memory = {}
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
                key = (t,j,scale,offset)
                wet = np.clip((.005-z)/.01,0,1).mean()
                previous,weights = memory.get(key,(directions[j],h['weight_next'][i-1]))
                sample = decision(previous,h,i,j,disk.radius_m,wet,z.min(),z.max())
                result = loads(m,h,i,j,wet,sample.regime,weights)
                memory[key] = sample.candidate,result.next_weight
                if scale==1 and offset==0:
                    np.testing.assert_allclose(result.used[j],h['weight_used'][i,j],atol=1e-10,rtol=0)
                    np.testing.assert_allclose(z.min(),h['disk_min_clearance_m'][i,j],atol=1e-10,rtol=0)
                rows.append(dict(name=name,center=t,index=i,rotor=j+1,points=len(z),offset=offset,
                                 minimum=z.min(),wet=wet,T=result.T_N[j],Q=result.Q_Nm[j],
                                 regime=sample.regime))
        for j,previous in directions.items():
            directions[j] = decision(previous,h,i,j,disk.radius_m,h['disk_wet_fraction'][i,j],
                h['disk_min_clearance_m'][i,j],h['disk_max_clearance_m'][i,j]).candidate
        frame = grid.advance(frame,next_step=i+1,stride=1,dt_s=.001,center=h['position_world_m'][i,:2],
                             hubs=hubs[:,:2],width=h['wake_width_m'][i],head=h['wake_head_m'][i])
    return rows


if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:
        save(DEST/'phase.csv',[row for rows in pool.map(phase,CASES) for row in rows])
