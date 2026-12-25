"""Compare native samples with fixed windows. SI, signed impulses, COM lever arms."""
from pathlib import Path
import numpy as np
from .transfer_jobs import ROOT,setup,LAWS,CASES,read,sha256,verify
from .transfer_replay import frozen
from .rotor_transfer import save
from .platform_checks import windows
from .inflow_platform import phase,targets

B = ROOT/'R21'
N = ROOT/'R22'


def load(seed,law,stage='closed'):
    folder = B if law in LAWS else N
    suffix = '' if stage=='closed' else '-'+stage
    path = folder/f'{seed}-{law}{suffix}.npz'
    if not suffix:
        verify(read(path.with_suffix('.json'))['sha'],sha256(path))
    with np.load(path) as d:
        return dict(d)


def phases(seed,m,h):
    disk = m.wet_step.grid
    z = np.load(B/f'{seed}-geometry.npy').reshape(-1,4,4,12)
    spin = np.array([r['spin'] for r in read(Path('configs/vehicles/quad_x_1400.json'))['rotors']])
    rpm = h['rpm']
    revolutions = np.cumsum(np.vstack([np.zeros(4),(rpm[1:]+rpm[:-1])/120000]),axis=0)
    weights = np.repeat(disk.load_weights[:,::12],2,axis=1)*6
    base = targets(z.reshape(-1,4,48),disk.load_weights,.005,disk.radius_m)[0]
    endpoints = [m.propeller_map.lookup(rpm.ravel(),k) for k in ('air','water')]
    for count in (8,16):
        for p in range(count):
            sector = (12*spin*revolutions+6*p/count-.5)[:,:,None,None]+np.array([0,6])
            cell = np.floor(sector).astype(int)
            left = np.take_along_axis(z,cell%12,axis=3)
            right = np.take_along_axis(z,(cell+1)%12,axis=3)
            local = (left+(right-left)*(sector-cell)).reshape(-1,4,8)
            blade = targets(local,weights,.005,disk.radius_m)[0]
            for j in range(4):
                for c,k in enumerate(('T_N','Q_Nm')):
                    a,b = [getattr(e,k).reshape(rpm.shape)[:,j] for e in endpoints]
                    for lo,hi in [(0,10000),(3700,5000),(5265,5465)]:
                        s = slice(lo,hi)
                        miss = (z[s,j].min((1,2))<0)&(local[s,j].min(1)>=0)
                        delta = (blade[s,j,c]-base[s,j,c])*(b[s]-a[s])
                        yield dict(seed=seed,j=j+1,channel=k,start=lo,end=hi,count=count,index=p,
                                   passages=2*(revolutions[hi,j]-revolutions[lo,j]),miss_ms=miss.sum(),
                                   low_miss_ms=(miss&(rpm[s,j]<300)).sum(),max_abs=abs(delta).max(),
                                   impulse_delta=delta.sum()*.001)


def release(seed,law,m,h):
    for j in range(4):
        for a,b in windows(h['disk_min_clearance_m'][:,j]>=.005):
            if a==0:
                continue
            if law in ('joint','disk','boundary'):
                for key in ('weight_used','weight_next'):
                    if np.any(h[key][a:b,j]):
                        raise ValueError((seed,law,key,a))
            for c,k in enumerate(('T_N','Q_Nm')):
                low,high = [getattr(m.propeller_map.lookup(h['rpm'][a-1:b,j],x),k) for x in ('air','water')]
                direct = h['weight_used'][a-1:b,j,c]*(high-low)
                s = slice(a,min(b,len(h['t'])-1))
                y = direct[1:1+s.stop-a]
                yield dict(seed=seed,law=law,rotor=j+1,channel=k,start=a,end=b,ms=len(y),active_ms=np.count_nonzero(y),
                           jump=direct[1]-direct[0],peak=abs(direct[1:]).max(),impulse=.001*y.sum(),
                           near=.001*h['near_torque_Nm' if c else 'near_thrust_N'][s,j].sum(),
                           film=.001*h['blade_film_torque_Nm'][s,j].sum() if c else 0.)


def channels(h,m):
    t = h['T']
    arm = m.geometry.hub_arm_B
    return dict(T=t,Q=h['Q'],rpm=h['rpm'],roll=t*arm[:,1],pitch=-t*arm[:,0])


def compare(seed,law,stage,m,h,ref):
    base = channels(ref,m)
    for k,x in channels(h,m).items():
        for j in range(4):
            intervals = [(0,10000),(3700,5000),(3820,3934),(5265,5465)]
            for field in ('height_local_m','height_background_m'):
                y = ref[field][:,j]
                intervals.extend((max(i-100,0),min(i+100,10000)) for i in np.flatnonzero(np.diff(y<0))+1)
            for a,b in sorted(set(intervals)):
                v = x[a:b,j]
                delta = v-base[k][a:b,j]
                hit = np.flatnonzero(abs(delta)>1e-12)
                yield dict(seed=seed,law=law,stage=stage,channel=k,rotor=j+1,start=a,end=b,
                    first_ms=a+hit[0] if len(hit) else None,peak=v[abs(v).argmax()],peak_ms=a+abs(v).argmax(),
                    jump=abs(np.diff(v)).max(),impulse=v.sum()*.001,absolute=abs(v).sum()*.001,
                    trapezoid=(v.sum()+.5*(x[b,j]-v[0]))*.001,delta_impulse=delta.sum()*.001,
                    max_delta=abs(delta).max(),resolution='native_only')


def run():
    contact,near,tails,angles,surface = [],[],[],[],[]
    for seed in (15,17):
        m = setup(seed,'hub')
        ref = frozen(seed)
        angles.extend(phases(seed,m,ref))
        values = {}
        for law in LAWS+CASES:
            closed = load(seed,law)
            if law=='hub':
                for k in ('rpm','T','Q','height_background_m'):
                    np.testing.assert_allclose(closed[k],ref[k],rtol=1e-12,atol=1e-12)
            if law in LAWS:
                tails.extend(release(seed,law,m,closed))
            stages = ['closed']
            if law in LAWS or law=='no_near':
                stages += ['fixed','shaft']
            if law=='no_near':
                stages.append('feedback')
            for stage in stages:
                data = closed if stage=='closed' else load(seed,law,stage)
                (contact if law in LAWS else near).extend(compare(seed,law,stage,m,data,ref))
                values[law,stage] = data['T']
            for j in range(4):
                bg,det,loc = [closed[k][:,j] for k in ('height_background_m','height_detection_m','height_local_m')]
                surface.append(dict(seed=seed,law=law,rotor=j+1,wake=abs(bg-det).max(),pit=abs(det-loc).max(),
                    near_outside=closed['near_outside'][:,j].sum(),global_T=closed['T'].max(),
                    global_Q=closed['Q'].max(),M3_window=closed['T'][5265:5465,2].max()))
        for a,b,j in [(5265,5465,2),(0,10000,2)]:
            seq = [ref['T']]+[values['no_near',k] for k in ('fixed','shaft','feedback','closed')]
            s = slice(a,b)
            for x,y,xy in [('no_near','no_film','NF'),('no_wake','S','WS')]:
                interaction = values[xy,'closed']-values[x,'closed']-values[y,'closed']+ref['T']
                for i,k in enumerate(('direct','shaft','wake_feedback','trajectory_control')):
                    d = seq[i+1]-seq[i]
                    yield dict(seed=seed,start=a,end=b,pair=xy,stage=k,global_peak=seq[i+1].max(),
                               M3_peak=seq[i+1][s,j].max(),M3_delta_Ns=d[s,j].sum()*.001,
                               M3_interaction_Ns=interaction[s,j].sum()*.001)
    save(B/'release-windows.csv',tails)
    save(B/'load-ablation.csv',contact)
    save(B/'blade-phase.csv',angles)
    save(N/'ablation.csv',near)
    save(N/'surface-response.csv',surface)


if __name__=='__main__':
    save(N/'feedback.csv',list(run()))
    m = setup(15,'hub')
    save(B/'prescribed.csv',[r for rpm in (120,1500,5000) for count in (8,16)
        for kind in ('deep','dry','tilt','crest') for r in phase(m,rpm,count,kind)])
