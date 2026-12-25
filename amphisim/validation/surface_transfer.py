"""R22 coefficient audit, independent surface data and axial inflow diagnostics."""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np
from amphisim.propeller.near_water import NearWaterTable
from amphisim.core.frames import rotation_WB
from .transfer_replay import frozen
from .transfer_jobs import setup,read,ROOT
from .platform_checks import save
from .wave_platform import impulse,StillWater,LinearWaves,generate

DEST = ROOT/'R22'


def check_signal(name,actual,expected):
    if np.shape(actual)!=np.shape(expected):
        raise ValueError(name+' shape')
    hit = np.argwhere(~np.isclose(actual,expected,rtol=1e-12,atol=1e-12))
    if len(hit):
        raise ValueError(f'{name} first {hit[0].tolist()}')


def near():
    source = read(Path('configs/calibrations/near_water_bai_v1.json'))
    h = np.array(source['height_over_radius'])
    for label,p in source['profiles'].items():
        r = p['radius_m']
        t,q = [np.array(p[k+'_coefficient']) for k in ('thrust','torque')]
        table = NearWaterTable.from_coefficients(h,p['rpm'],r,t,q)
        for i,n in enumerate(p['rpm']):
            factor = 1.225*np.pi*r**4*(n*np.pi/30)**2
            load = t[i,-1]*factor/(np.pi*r*r)
            gain = table.interpolate(h,np.full_like(h,load))
            check_signal(label,gain,np.column_stack((t[i]/t[i,-1],q[i]/q[i,-1]))-1)
            for j,z in enumerate(h):
                yield dict(profile=label,R=r,rpm=n,height_R=z,CT=t[i,j],CQ=q[i,j],
                    T_N=factor*t[i,j],Q_Nm=factor*r*q[i,j],reference_Pa=load,
                    gain_T=gain[j,0],gain_Q=gain[j,1],diameter_ratio=.1778/(2*r))


def profile():
    with ZipFile('../paper/data/CombinedCSVs_SurfaceProfile.xlsx') as book:
        sheets = ET.fromstring(book.read('xl/workbook.xml')).find('.//{*}sheets')
        for i,sheet in enumerate(sheets,1):
            root = ET.fromstring(book.read(f'xl/worksheets/sheet{i}.xml'))
            trial = 0
            for row in root.find('.//{*}sheetData'):
                # Style 5 in this workbook has yellow fill 4 (D01 contact marker).
                if not len(row) or row[0].get('s')!='5':
                    continue
                data = [float(c.findtext('{*}v')) for c in row[:37]]
                trial += 1
                x,y = np.array(data[1:]).reshape(18,2).T
                depth = y[0]-y.min()
                yield dict(sheet=sheet.get('name'),row=row.get('r'),marker=trial,time=data[0],n=len(y),
                           edge_minus_min=depth,normalized_x=((x-x[0])/np.ptp(x)).tolist(),
                           normalized_y=((y-y[0])/depth).tolist() if depth else None)


def waves():
    m = setup(15,'hub')
    xy = m.geometry.hub_arm_B[:,:2]
    xyz = np.column_stack((xy,np.zeros(4)))
    pulse,_ = impulse(m.wet_step.water.grid,xy,1,2,'grid')
    for key,s in [('still',StillWater()),('regular',LinearWaves(generate('travel',period_s=1.5,
        amplitude_m=.03,depth_m=2.))),('15',m.wet_step.water.surface),('17',setup(17,'hub').wet_step.water.surface)]:
        eta = np.array([s.sample(xyz,t).eta_m for t in np.arange(1200)*.0005])
        for j in range(4):
            hit = np.flatnonzero(abs(pulse[:,j])>1e-6)
            yield dict(case=key,rotor=j+1,eta0=eta[0,j],crest_s=eta[:,j].argmax()*.0005,
                delay_s=hit[0]*.0005 if len(hit) else None,pit=pulse[:,j].min())


def inflow(seed):
    m = setup(seed,'hub')
    h = frozen(seed)
    surface = m.wet_step.water.surface
    rot = np.array([rotation_WB(q) for q in h['quaternion_wxyz']])
    axis = (rot@m.wet_step.grid.axis_B.T).transpose(0,2,1)
    velocity = h['velocity_world_mps'][:,None,:]+np.cross(h['omega_body_radps'][:,None,:],
               m.geometry.hub_arm_B)@rot.transpose(0,2,1)
    samples = [surface.sample(p,t) for p,t in zip(h['rotor_position_world_m'],h['t'])]
    fluid = np.array([s.velocity_W for s in samples])
    bg = h['rotor_position_world_m'][:,:,2]-np.array([s.eta_m for s in samples])
    check_signal('phase',bg,h['height_background_m'])
    body = (velocity*axis).sum(-1)
    water = (fluid*axis).sum(-1)
    u = body-np.where(bg<0,water,0.)
    speed = h['rpm']*.1778/60
    J = np.divide(u,speed,out=np.full_like(u,np.nan),where=speed>0)
    # Bound only an incremental perturbation. No extra static disk flow.
    du = .25*np.clip(u,-.18,.18)
    for i,t in enumerate(h['t']):
        for j in range(4):
            n = speed[i,j]
            yield dict(seed=seed,time=t,rotor=j+1,body=body[i,j],water=water[i,j],
                J=J[i,j],delta_u=du[i,j],delta_J=du[i,j]/n if n else None,
                stopped=n==0,low=h['rpm'][i,j]<300,
                compatible=bg[i,j]<0 and .01<=J[i,j]<=.17 and .02<=u[i,j]<=.18,
                outside=h['near_outside'][i,j],background=bg[i,j],
                detect=h['height_detection_m'][i,j],local=h['height_local_m'][i,j])


if __name__=='__main__':
    save(DEST/'near-domain.csv',list(near()))
    save(DEST/'profile.csv',list(profile()))
    save(DEST/'waves.csv',list(waves()))
    save(DEST/'inflow-bounds.csv',[r for seed in (15,17) for r in inflow(seed)])
