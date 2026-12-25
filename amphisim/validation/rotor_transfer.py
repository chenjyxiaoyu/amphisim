"""R20 isolated-traverse shape study. Never install these curves as static maps."""
from pathlib import Path
import csv
import hashlib
from collections import defaultdict
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt
from amphisim.propeller.hub_curve import density_target
from .external_audit import OUT, ROTORS, G
from .system_evidence import sha256, write, read, verify
from .system_scope import model
from .platform_checks import save

ROOT = OUT.parents[1]/'transfer-v1'
PIN = '3ee8ec0b289024f99898b7dc89f5d4c7fc2e705561874fb5b516729e18123634'
GRID = np.linspace(-2, 3, 101)


def normalize(y, wet, dry):
    if not np.isfinite([wet, dry]).all() or abs(wet-dry) < 1e-6:
        raise ValueError('invalid endpoint span')
    return (y-dry)/(wet-dry)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def trial(r):
    rotor = int(r['rotor'])
    R = ROTORS[rotor][0]/1000
    with np.load(OUT/f"{rotor}-{r['first']}.npz") as d:
        a,b = d['clock']
        raw = d['raw']
        verify(r['sha256'], hashlib.sha256(raw[:,1:].tobytes()).hexdigest())
        _,t,h,n,T,Q = raw[a:b+1].T
        z = 2*h
        valid = d['candidate']
    sign = 1 if rotor==5 else -1
    n = n*sign
    spinning = (n>.1*np.median(n)) & (t>.075)
    water = spinning & (z < -1.6)
    air = spinning & (z > 2.6)
    if not water.any() or not air.any():
        raise ValueError('missing reference')
    nw = np.median(n[water])
    fr = nw/60*np.sqrt(R/G)
    direction = r['direction']
    valid &= spinning
    for channel,y in [('T',T),('sensorQ',sign*Q)]:
        wet,dry = np.median(y[water]),np.median(y[air])
        meta = dict(key=r['sha256'],rotor=rotor,split=r['split'],speed=r['speed'],
                    direction=direction,level=r['level'],repeat=r['trial'],channel=channel,
                    mm_s=r['speed_actual'],R=R,Fr=fr,water_rpm=nw,air_rpm=np.median(n[air]),
                    wet=wet,dry=dry,reverse=int((n<0).sum()),stopped=int((n==0).sum()),
                    valid=int(valid.sum()),reason=r['reason'])
        if not valid.any() or abs(wet-dry)<1e-6:
            if valid.any():
                meta.update(reason='small_span',valid=0)
            yield meta,None
            continue
        j = float(r['speed_actual'])*.001*30/(R*n[valid])
        meta.update(J_min=j.min(),J_max=j.max())
        yield meta,(t,z,n,y,valid,normalize(y,wet,dry))


def coordinate(z, direction, fr):
    return z/fr if direction=='WA' else z


def fit(records):
    groups = defaultdict(list)
    for r in records:
        if r['split']!='development':
            continue
        for m,data in trial(r):
            if data is None:
                continue
            _,z,_,_,valid,u = data
            x = coordinate(z[valid],m['direction'],m['Fr'])
            order = np.argsort(x)
            groups[m['direction']+m['channel']].append(
                np.interp(GRID,x[order],u[valid][order],left=np.nan,right=np.nan))
    curves = {}
    for k,g in groups.items():
        ok = np.isfinite(g).sum(0)>=len(g)*.8
        values = np.nanmedian(np.asarray(g)[:,ok],axis=0)
        curves[k] = dict(x=GRID[ok],y=np.minimum.accumulate(np.clip(values,0,1)),count=len(g))
    return curves


def onset(t,z,y,direction):
    # First sustained signed fractional change per radius on a uniform spatial grid.
    x = z if direction=='WA' else -z
    order = np.argsort(x)
    grid = np.arange(-1.49,1.49,.02)
    values = np.interp(grid,x[order],y[order],left=np.nan,right=np.nan)
    slope = np.diff(values)/.02 * (-1 if direction=='WA' else 1)
    hit = np.flatnonzero(np.convolve((slope>.5).astype(int),np.ones(4),'valid')==4)
    return (grid[hit[0]] if direction=='WA' else -grid[hit[0]]) if len(hit) else np.nan


def score(m,data,curves,curve):
    t,z,n,y,valid,u = data
    direction,R = m['direction'],m['R']
    f = curves[direction+m['channel']]
    x = coordinate(z,direction,m['Fr'])
    pred = np.interp(x,f['x'],f['y'])
    inside = (x>=f['x'][0])&(x<=f['x'][-1])
    if direction=='WA':
        w,_,outside = curve.target(z*R,m['water_rpm'],radius_m=R,gravity_mps2=G,band_m=.005,strategy='linear')
        base = w[:,int(m['channel']=='sensorQ')]
    else:
        base,outside = density_target(z*R,R,.005,1.225,1000.)
    mask = valid & inside
    dt = np.diff(t,append=t[-1])*mask*np.r_[mask[1:],False]
    sos = butter(2,20,fs=400,output='sos')
    for law,w in [('original',base),('development',pred)]:
        # Shape-only sensor proxy, rpm-square scaling is a separate sensitivity.
        ratio = (np.maximum(n,0)/m['water_rpm'])**2
        for mode,p in [('raw',w),('zero20',sosfiltfilt(sos,w)),('lag20',sosfilt(sos,w)),
                       ('rpm10',w*ratio)]:
            sy = m['dry']+p*(m['wet']-m['dry'])
            err = sy-y
            i = np.flatnonzero(mask)
            a,b = i[y[i].argmax()],i[sy[i].argmax()]
            observed = onset(t[i],z[i],u[i],direction)
            estimated = onset(t[i],z[i],p[i],direction)
            yield dict(**m,law=law,mode=mode,used=len(i),outside=int((mask&outside).sum()),
                onset_R=observed,pred_R=estimated,delta_R=estimated-observed,
                peak=y[a],peak_s=t[a],pred_peak=sy[b],pred_s=t[b],bias=err[i].mean(),
                rmse=np.sqrt(np.mean(err[i]**2)),impulse_error=dt@err,duration=dt.sum())


def run():
    dest = ROOT/'R20'
    dest.mkdir(parents=True,exist_ok=True)
    source = OUT/'partitions.csv'
    verify(PIN,sha256(source))
    records = rows(source)
    plan = dict(input=PIN,keys=[r['sha256'] for r in records],endpoint_R=[-1.6,2.6],
                onset=[.02,.5,4],grid=GRID,filter_Hz=[20,10],coverage=.8)
    write(dest/'transfer-plan.json',plan)
    path = dest/'external-curves.json'
    write(path,fit(records))
    lock = dict(candidate=sha256(path),plan=sha256(dest/'transfer-plan.json'),
                evaluator=sha256(Path(__file__)))
    ledger = dest/'holdout.json'
    if ledger.exists():
        verify(read(ledger),lock)
    else:
        write(ledger,lock)
    curves = read(path)
    curve = model(dict(arm='')).wet_step.curve
    scores,refs = [],[]
    for r in records:
        for m,data in trial(r):
            refs.append(m)
            if data is not None:
                scores.extend(score(m,data,curves,curve))
    save(dest/'references.csv',refs)
    save(dest/'trial-errors.csv',scores)
    groups = defaultdict(list)
    for s in scores:
        key = tuple(s[k] for k in ('rotor','direction','level','speed','channel','law','mode'))
        groups[key].append(s)
    save(dest/'scatter.csv',[dict(group=str(k),n=len(g),**{field:np.std([s[field] for s in g])
        for field in ('rmse','peak','impulse_error')}) for k,g in groups.items()])
    depth = []
    for r in rows(OUT/'contact-depth.csv'):
        ref = [m['Fr'] for m in refs if m['rotor']==int(r['rotor']) and m['direction']=='WA'
               and m['channel']=='T' and float(m['level'])==float(r['level_raw'])
               and abs(float(m['speed'])-float(r['speed_mm_s']))<.1 and m['valid']]
        depth.append(dict(**r,deep_Fr=np.mean(ref) if ref else None,repeats=len(ref)))
    save(dest/'depth-reproduction.csv',depth)
    slopes = []
    for blades,paper in enumerate([-.60,-.74,-.83],2):
        for proxy in ('Fr_proxy','deep_Fr'):
            pairs = [(float(r[proxy]),float(r['z_R'])) for r in depth if int(r['blades'])==blades and r[proxy]]
            if pairs:
                x,y = np.array(pairs).T
                slopes.append(dict(blades=blades,method=proxy,n=len(x),paper=paper,slope=x@y/(x@x)))
    save(dest/'slopes.csv',slopes)


if __name__=='__main__':
    run()
