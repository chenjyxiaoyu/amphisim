"""R25 observer replay. Truth labels are joined only after sampling."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import csv
import numpy as np

from amphisim.core.types import BodyState
from amphisim.control.observations import ObservationTimeout
from amphisim.simulation.sensors import SensorState
from amphisim.control.load_aware import EstimateState
from .clock_trials import setup, OUT, ARMS, sha256
from .system_evidence import read, verify, history
from .platform_checks import save, windows

FIELDS = ('position_world_m','velocity_world_mps','quaternion_wxyz','omega_body_radps')
TIMING = ['mode','arm','channel','capture_s','arrival_s','consume_s','age_s','state']


def first(mask,t):
    return t[np.argmax(mask)] if mask.any() else 'none'


def measures(h,m,mode,name,t,idx,est,wet,rpm):
    rows,errors = [],[]
    for label,lo,hi in [('full',0,11),('reentry',5.265,5.465)]:
        use = (t>=lo)&(t<hi)
        if not use.any():
            continue
        k = idx[use]
        ts = t[use]
        for j,axis in enumerate(m.geometry.rotor_ids):
            key = dict(mode=mode,arm=name,window=label,rotor=axis,frames=len(k))
            def negative(field):
                return h[field][k,j]<0
            expected = negative('height_detection_m')
            disk = negative('disk_min_clearance_m')
            seen = wet[use,j]
            def events(mask):
                return [(float(ts[a]),float(ts[b-1]+.001)) for a,b in windows(mask)]
            rows.append(dict(**key,fp=sum(seen&~expected),fn=sum(~seen&expected),
                wrong_s=.001*sum(seen!=expected),geometry=sum(expected!=disk),
                background=events(negative('height_background_m')),local=events(negative('height_local_m')),
                detection=events(expected),mount=events(expected),disk=events(disk),observed=events(seen),
                first_wet_s=first(seen,ts)))
            truth = h['weight_used'][k,j]
            prediction = est[use,j]
            bias = prediction-truth
            released = truth[:,1]<.01
            delay = []
            for a,b in windows(released):
                if a==0:
                    continue
                hits = np.flatnonzero(prediction[a:b,1]<.01)
                delay.append(int(hits[0]) if hits.size else 'miss')
            errors.append(dict(**key,unload_delay_ms=delay,mae_TQ=abs(bias).mean(0).tolist(),
                first_dry_estimate_s=first(prediction[:,1]<.01,ts),
                inverse_shift_rpm=np.mean(rpm[use,j]),max_abs_shift_rpm=max(abs(rpm[use,j]))))
    return rows,errors


def replay(job):
    mode,name = job
    m = setup(name)
    parent = 'ideal' if mode=='fixed' else name
    status = 'complete'
    if mode=='fixed_VG':
        _,h = history('trim-VG')
    else:
        path = OUT/(parent+'.npz')
        meta = read(OUT/'closed.json')[parent]
        verify(meta['sha'],sha256(path))
        status = meta.get('timeout','complete')
        with np.load(path) as f:
            h = dict(f)
    sensor = m.sensor
    state = SensorState()
    estimate = EstimateState().issue(0.,h['duty'][0])
    records,previous = [],{}
    with (OUT/f'{mode}-{name}.csv').open('w') as out:
        writer = csv.writer(out)
        for i,t in enumerate(h['t']):
            body = BodyState(*(h[key][i] for key in FIELDS))
            speed = h['rpm'][i]*np.pi/30
            height = h['height_detection_m'][i]
            if name=='ideal':
                state = sensor.sample(state,i,.001,body,speed,height<0,m.wet_detection_alpha)
                packets = [('all',t,t)]
            else:
                try:
                    state = sensor.sample_clearance(state,i,.001,body,speed,height,m.wet_detection_alpha)
                except ObservationTimeout as exc:
                    if name not in ('expiry','loss18'):
                        raise
                    status = str(exc)
                    break
                packets = [(p.channel,p.stamp,p.arrival) for p in state.latest]
            frame = state.available
            if frame is not None:
                for ch,stamp,arrival in packets:
                    writer.writerow([mode,name,ch,stamp,arrival,t,t-stamp,
                                     'hold' if previous.get(ch)==stamp else 'new'])
                    previous[ch] = stamp
                obs = frame.observation
                w,estimate,_ = m.load_estimator.update(estimate,t,frame.time_s,obs,.001)
                if mode=='closed' or name=='ideal':
                    if not np.allclose(w,h['command_curve_weights'][i],atol=1e-12,rtol=1e-12):
                        raise ValueError((job,i,'weights'))
                req = h['requested_wrench'][i]
                demand = SimpleNamespace(thrust_N=req[0],moment_B=req[1:])
                def inverse(weights):
                    return m.priority_command.compute(demand,obs.shaft_speed_radps,weights).rpm
                shift = inverse(w)-inverse(h['weight_used'][i])
                records.append((i,w,frame.wet_switch,shift))
            estimate = estimate.issue(t,h['duty'][i])
    idx,est,wet,rpm = map(np.asarray,zip(*records))
    return status,measures(h,m,mode,name,h['t'][idx],idx,est,wet,rpm)


def run():
    jobs = [(mode,name) for mode in ('fixed_VG','fixed','closed') for name in ARMS]
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(replay,jobs))
    with (OUT/'sample-times.csv').open('w') as out:
        csv.writer(out).writerow(TIMING)
        for mode,name in jobs:
            part = OUT/f'{mode}-{name}.csv'
            out.write(part.read_text())
            part.unlink()
    save(OUT/'timeouts.csv',[dict(mode=a,arm=b,status=s) for (a,b),(s,_) in zip(jobs,results)])
    for i,file in enumerate(['switch-errors','estimate-delay']):
        rows = [row for _,pair in results for row in pair[i]]
        save(OUT/(file+'.csv'),rows)
        if i==0:
            ref = next(r for r in rows if r['mode']=='fixed_VG' and r['arm']=='ideal' and r['window']=='reentry' and r['rotor']=='M3')
            verify([200,74,0,0],[int(ref[k]) for k in ('frames','geometry','fp','fn')])


if __name__=='__main__':
    run()
