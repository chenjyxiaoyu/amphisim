"""R21 frozen geometry, R22 replay with the original body and duty."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
from amphisim.core.frames import rotation_WB
from amphisim.core.types import BodyState
from amphisim.environment.wake_grid import depression
from amphisim.propeller.disk_shallow import targets,apply_memory,memory_rates
from amphisim.propeller.contact_release import contact_weights
from amphisim.propeller.release_study import external,bounded
from amphisim.propeller.near_water import evaluate
from amphisim.propeller import blade_film
from amphisim.results.schema import REGIME_CODE
from amphisim.simulation.build import prepare_replay_plant
from amphisim.simulation.step import Workspace, bind_plant_step
from amphisim.simulation.initialize import initialize
from amphisim.simulation.checkpoint import Checkpoint,restore
from .system_evidence import history
from .shallow_shaft import simulate_shafts
from .transfer_jobs import ROOT,LAWS,setup,CURVES,read

FIELDS = ('position_world_m','velocity_world_mps','quaternion_wxyz','omega_body_radps')


def frozen(seed):
    return history('seed15' if seed==15 else 'trim-')[1]


def geometry(m,h):
    water = m.wet_step.water
    grid = water.grid
    disk = m.wet_step.grid
    frame = grid.initialize(h['wake_frame_center_m'][0])
    for i,t in enumerate(h['t']):
        hubs = h['rotor_position_world_m'][i]
        xyz = (hubs[:,None,:]+disk.offset_B@rotation_WB(h['quaternion_wxyz'][i]).T).reshape(-1,3)
        bg = water.surface.sample(xyz,t,geometry_only=slice(None)).eta_m
        pit = depression(xyz,hubs[:,:2],0.,disk.radius_m/2,0.,h['vortex_depth_m'][i],0.)[0]
        yield (xyz[:,2]-bg-grid.sample(frame,xyz)[0]-pit).reshape(4,-1)
        frame = grid.advance(frame,next_step=i+1,stride=1,dt_s=.001,center=h['position_world_m'][i,:2],
                             hubs=hubs[:,:2],width=h['wake_width_m'][i],head=h['wake_head_m'][i])


def prepare(seed):
    h = frozen(seed)
    m = setup(seed,'hub')
    disk = m.wet_step.grid
    z = np.array(list(geometry(m,h)))
    np.testing.assert_allclose(z.min(-1),h['disk_min_clearance_m'],atol=1e-12,rtol=1e-12)
    np.save(ROOT/f'R21/{seed}-geometry.npy',z)
    R,g = disk.radius_m,m.dry_body.gravity_mps2
    a,b,c = targets(z,disk.load_weights,.005,R)
    rates = memory_rates(.001,R,g,1.)
    other = external(h['weight_target'],np.where(h['regime']==REGIME_CODE['exiting'],'exiting',''),
                     h['height_local_m']-h['vortex_reference_depth_m'],h['wet_reference_rpm'],R,g,read(CURVES))
    for law in LAWS:
        used = np.empty_like(a)
        previous = h['weight_used'][0]
        for i,hub in enumerate(h['height_local_m']):
            target = (other if law in ('joint','curve') else h['weight_target'])[i]
            args = hub,R,g,.001,1.
            if law=='disk':
                used[i],previous = apply_memory(a[i],b[i],c[i],previous,rates)
            elif law in ('joint','boundary'):
                _,used[i],previous = bounded(target,previous,z[i].min(-1),*args)
            else:
                used[i],previous = contact_weights(target,previous,*args)
        if law=='hub':
            np.testing.assert_allclose(used,h['weight_used'],atol=1e-12,rtol=1e-12)
        np.save(ROOT/f'R21/{seed}-{law}-weights.npy',used)


def feedback(m,h):
    state,_ = initialize(m)
    m = prepare_replay_plant(m)
    advance = bind_plant_step(m)
    workspace = Workspace()
    out = []
    for i,t in enumerate(h['t']):
        body = BodyState(*(h[k][i] for k in FIELDS))
        state = replace(state,body=body)
        if i==4427:
            state = restore(m,Checkpoint(m.model_digest,state))
        view,state = advance(state,None,workspace,advance=i<len(h['t'])-1,issued_duty=h['duty'][i])
        np.testing.assert_array_equal(view.duty,h['duty'][i])
        out.append([view.propeller.T_N,view.propeller.Q_Nm,view.current.shaft_speed_radps*30/np.pi])
    return dict(zip(('T','Q','rpm'),np.array(out).transpose(1,0,2)))


def replay(item):
    seed,law = item
    h = frozen(seed)
    m = setup(seed,law)
    prefix = ROOT/('R21' if law in LAWS else 'R22')/f'{seed}-{law}'
    if law=='no_near':
        np.savez(str(prefix)+'-feedback.npz',**feedback(m,h))
    w = np.load(ROOT/f"R21/{seed}-{'hub' if law=='no_near' else law}-weights.npy")
    prop = m.propeller_map
    air,wet = [prop.lookup(h['rpm'].ravel(),k) for k in ('air','water')]
    ta,qa,tw,qw = [x.reshape(h['rpm'].shape) for x in (air.T_N,air.Q_Nm,wet.T_N,wet.Q_Nm)]
    near = evaluate(m.wet_step.water.near,background_clearance_m=h['height_background_m'],
        radius_m=prop.params.D/2,air_thrust_N=ta,air_torque_Nm=qa,thrust_water_weight=w[:,:,0],
        torque_water_weight=w[:,:,1],wet_fraction=h['disk_wet_fraction'],
        up_cosine=np.array([max(0.,rotation_WB(q)[2,2]) for q in h['quaternion_wxyz']])[:,None])
    blade = m.wet_step.water.blade
    film = blade_film.evaluate(blade,h['blade_film_wetness'],h['disk_wet_fraction'],
        h['rpm']*np.pi/30,h['height_local_m'],w[:,:,1],qa,near.torque_increment_Nm,
        radius=prop.params.D/2,band=prop.params.band_m,density=m.wet_step.hull.water_density_kg_m3,
        dt_s=m.clock.dt_s).torque_Nm
    direct = w[:,:,0]*(tw-ta)
    torque = w[:,:,1]*(qw-qa)
    fixed = dict(T=ta+direct+near.thrust_increment_N,Q=qa+torque+near.torque_increment_Nm+film,
                 rpm=h['rpm'],direct_T=direct,direct_Q=torque,near_T=near.thrust_increment_N,
                 near_Q=near.torque_increment_Nm,film_Q=film)
    released = simulate_shafts(m,h,w,near=law!='no_near',film=True)
    for stage,data in [('fixed',fixed),('shaft',released)]:
        if law=='hub':
            for k in ('T','Q','rpm'):
                np.testing.assert_allclose(data[k],h[k],atol=1e-12,rtol=1e-12)
        np.savez(str(prefix)+'-'+stage+'.npz',**{k:data[k] for k in fixed})


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(prepare,[15,17]))
        list(pool.map(replay,[(s,k) for k in ('no_near',*LAWS) for s in (15,17)]))
