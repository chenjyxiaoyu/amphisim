"""Check native provenance, restart and injected audit failures."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
from amphisim.hydrodynamics.added_inertia import Sectional
from amphisim.simulation.checkpoint import Checkpoint,restore
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace,step
from .hull_platform import immersion,pose
from .film_platform import cycle,impact
from .transfer_report import B,N,load,setup,LAWS
from .surface_transfer import check_signal
from .rotor_transfer import ROOT,OUT,rows,write,sha256,save
from .transfer_replay import frozen


def restart(law):
    m = setup(15,law)
    state,_ = initialize(m)
    ws = Workspace()
    ref = load(15,law)
    for i in range(4434):
        if i==4425:
            state = restore(m,Checkpoint(m.model_digest,state))
        view,state = step(m,state,None,ws,advance=True)
        if i>=4425:
            check_signal('restart T',view.propeller.T_N,ref['T'][i])
            check_signal('restart Q',view.propeller.Q_Nm,ref['Q'][i])
            check_signal('restart duty',view.duty,ref['duty'][i])
    return dict(law=law,start=4425,end=4433)


def partition(m,n):
    geo = m.displacement
    volume = geo.volume_m3
    centers = geo.centers_B
    # Divide longest principal axis, keep integral volume and first moment.
    values,axes = np.linalg.eigh(geo.shape_B_m2)
    major = axes[:,:,-1]
    along = major*np.sqrt(values[:,-1:])
    shift = (2*np.arange(n)+1)/n-1
    child = centers[:,None]+along[:,None]*shift[:,None]
    shape = geo.shape_B_m2-(1-1/n**2)*along[:,:,None]*along[:,None,:]
    g = replace(geo,section_ids=tuple(f'{k}-{i}' for k in geo.section_ids for i in range(n)),
                centers_B=child.reshape(-1,3),volume_m3=np.repeat(volume/n,n),
                shape_B_m2=np.repeat(shape,n,axis=0))
    check_signal('volume',g.volume_m3.sum(),volume.sum())
    check_signal('first',g.volume_m3@g.centers_B,volume@centers)
    b = m.wet_step.hull
    sectional = Sectional.build(g,b.water_density_kg_m3,b.water_area_m2,1.,1.,'ellipsoid')
    R,wet = immersion(g,pose(-1.,0.))
    z = np.zeros_like(g.centers_B)
    matrix,_ = sectional.evaluate(wet,g.section_ids,R,np.zeros(3),np.zeros(3),z,z,None,.001)
    dry = np.zeros((6,6))
    dry[:3,:3] = np.eye(3)*m.dry_body.mass_kg
    dry[3:,3:] = m.dry_body.inertia_B
    np.linalg.cholesky(dry+matrix)
    return dict(count=n,volume=g.volume_m3.sum(),first=g.volume_m3@g.centers_B,added=matrix,
                min_eigen=np.linalg.eigvalsh(dry+matrix).min())


def faults(m):
    h = frozen(17)
    changed = load(17,'no_near')
    log = {}
    def reject(name,x,y):
        try:
            check_signal(name,x,y)
        except ValueError as exc:
            log[name] = str(exc)
        else:
            raise AssertionError(name)
    reject('phase',h['height_background_m'],frozen(15)['height_background_m'])
    reject('duplicate_near',h['T']+h['near_thrust_N'],h['T'])
    reject('duplicate_vortex',2*h['height_local_m']-h['height_detection_m'],h['height_local_m'])
    reject('outside',np.zeros_like(h['near_outside']),h['near_outside'])
    reject('stale_impulse',np.cumsum(h['T'][:-1],axis=0)*.001,np.cumsum(changed['T'][:-1],axis=0)*.001)
    wet = list(cycle(m,1.,1.,True,True,True))
    a,b,c,d = [np.array([r[k] for r in wet]) for k in ('initial_kg','pickup_kg','drain_or_reimmersion_kg','remaining_kg')]
    check_signal('budget',a+b-c,d)
    reject('duplicate_flux',a+2*b-c,d)
    reject('missing_drain',a+b,d)
    blade,pick,drain = [np.array([r[k] for r in wet]) for k in ('blade_kg','blade_pickup_kg','blade_drain_kg')]
    check_signal('blade',blade[1:],(blade+pick-drain)[:-1])
    reject('film_clock',blade[:-1],(blade+pick-drain)[:-1])
    growth = []
    impacts = list(impact(m,1.,.25,.001,transport_trace=growth))
    growth = np.array([r[False,True][0]-r[False,False][0] for r in growth])
    actual = np.cumsum(growth)*.001
    independent = impacts[1]['impulse_Ns']-impacts[0]['impulse_Ns']
    check_signal('growth total',actual[-1],independent)
    reject('duplicate_growth',actual+np.cumsum(growth)*.001,actual)
    data = rows(OUT/'partitions.csv')
    for name,key in [('speed_swap','speed'),('missing_Q','torque'),('wrong_units','rpm')]:
        expected = np.array([float(r[key]) for r in data])
        x = expected.copy()
        x[0] = expected.max() if name=='speed_swap' else np.nan if name=='missing_Q' else x[0]/60
        reject(name,x,expected)
    reject('removed_failure',[r['first'] for r in data if r['reason']!='speed_deviation'],
           [r['first'] for r in data])
    return log


if __name__=='__main__':
    m = setup(15,'hub')
    write(ROOT/'faults.json',faults(m))
    write(ROOT/'R23/entities.json',[partition(m,n) for n in (1,2,4)])
    save(B/'P03.csv',[dict(depth_mm=x,normalized_T=((1.3e-6/1.5e-9)**((x+50)/150)-1)/
        (1.3e-6/1.5e-9-1)) for x in range(-50,101,5)])
    with ProcessPoolExecutor(5) as pool:
        save(B/'restart.csv',list(pool.map(restart,LAWS)))
