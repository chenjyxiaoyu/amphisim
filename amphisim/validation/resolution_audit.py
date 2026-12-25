"""R19. Compare checked native histories on independent axes."""
import csv
import numpy as np
from .resolution_replay import DEST, OUT, verify, read, sha256, verified_model, save
from .system_refinement import divergence, loads, levels, extra_levels, escalation
from .system_evidence import metrics
from .paired_trials import write
from .joint_analysis import align
from .divergence import investigate
from .system_scope import plan
from .joint import clocks, WAVE, WINDOWS
from .resolution_jobs import JOBS, PARENTS, prepare
from .recovery_motion import measure
from types import SimpleNamespace

CROSS = 'DA250x192'
JOB = dict(arm='DA',dt=.00025,scale=2)


def check_clock(t,dt):
    if len(t)<2 or not np.allclose(np.diff(t),dt,atol=1e-12,rtol=0):
        raise ValueError('step mismatch')


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def native(name):
    base = (DEST if name==CROSS or name in JOBS else OUT)/name
    info = read(base/'trial.json')
    verify(info['sha'],sha256(base/'history.npz'))
    if name in JOBS:
        job = JOBS[name]
        m,identity = prepare(job)
        verify(identity,info['identity'])
    else:
        job = (plan()|levels()|extra_levels()|escalation()|{CROSS:JOB})[name.removeprefix('feedback-')]
        verify(info['job'],job)
        m = verified_model(name,info)
    dt = job.get('dt',.001)
    verify(m.clock.dt_s,dt)
    verify(m.wet_step.grid.offset_B.shape[1],48*job.get('scale',1)**2)
    verify(m.load_estimator.offsets_B.shape[1],48)
    with np.load(base/'history.npz') as src:
        h = {k:src[k] for k in ('t T Q rpm force_world_N torque_body_Nm omega_body_radps position_world_m '
            'quaternion_wxyz disk_min_clearance_m control_updated observation_time_s wake_frame_step').split()}
    check_clock(h['t'],dt)
    verify(len(h['t']),m.clock.intervals+1)
    if h['t'][0]!=0:
        raise ValueError('nonzero start')
    off = 'W' in job.get('arm','')
    if off:
        np.testing.assert_array_equal(h['wake_frame_step'],-1)
    clocks(SimpleNamespace(us=round(dt*1e6),scene=None if off else WAVE,delay_ms=0),h)
    return info['acceptance'],h


def sequences(a,h,j):
    for face in ('background','local'):
        yield face,a['crossings'][face][f'M{j+1}']
    for face,edge in [('wet',0.),('band',.005)]:
        dry = h['disk_min_clearance_m'][:,j]>=edge
        yield face,[dict(direction='exit' if dry[i] else 'entry',time_s=float(h['t'][i]))
                    for i in np.flatnonzero(dry[1:]!=dry[:-1])+1]


def compare(left,right,loader=native):
    a,x = loader(left)
    b,y = loader(right)
    key = dict(left=left,right=right)
    position = np.linalg.norm(x['position_world_m'][-1]-y['position_world_m'][-1])
    tilt = abs(metrics(x)['tilt_deg']-metrics(y)['tilt_deg'])
    state = dict(**key,**divergence(x,y),position=position,position_ok=position<=.005,
                 tilt=tilt,tilt_ok=tilt<=.5,hold_a=a['checks']['stable_final_second'],
                 hold_b=b['checks']['stable_final_second'],mission_flip=a['passed']!=b['passed'])
    events,values = [],[]
    for j in range(4):
        seq = dict(sequences(b,y,j))
        for face,old in sequences(a,x,j):
            events.append(dict(**key,rotor=j+1,face=face,**align(old,seq[face])))
    for k in 'TQ':
        for label,old,new in zip(('peak','impulse'),loads(x,k),loads(y,k),strict=True):
            for j in range(4):
                result = investigate(old[j],new[j],k,.05 if label=='peak' else .02)
                samples = {}
                for tag,h in [('a',x),('b',y)]:
                    signal = h[k][:,j]
                    i = abs(signal).argmax()
                    samples[tag] = (float(h['t'][i]),signal[max(0,i-1):i+2].tolist())
                values.append(dict(**key,rotor=j+1,channel=k,metric=label,**result,
                    ratio=abs(result['delta'])/result['threshold'],peak_samples=samples,
                    leader_change=abs(old).argmax()!=abs(new).argmax()))
    windows = []
    for label,interval in dict(WINDOWS,seed15=(4.427,4.519),reentry=(5.242,5.402)).items():
        for k in 'TQ':
            for j in range(4):
                coarse,fine = [measure(h['t'],h[k][:,j],*interval) for h in (x,y)]
                for field in ('peak','impulse','trapezoid'):
                    delta = investigate(coarse[field],fine[field],k,.05 if field=='peak' else .02)
                    windows.append(dict(**key,window=label,channel=k,rotor=j+1,metric=field,
                        **delta,peak_change_s=fine['peak_s']-coarse['peak_s'],a=coarse,b=fine))
    return state,events,values,windows


def report():
    manifest = read(OUT/'manifest.json')['files']
    for path,expected in manifest.items():
        verify(expected,sha256(OUT/path))
    prior = table(OUT/'refinement.csv')
    pairs = [(r['coarse'],r['fine']) for r in prior]+[('DA250',CROSS),(CROSS,'DAcross')]
    for arm in ('N','NF'):
        for prev in ('250','768'):
            pairs.append((arm+prev,arm+'cross'))
    for parent in PARENTS:
        for mid,end in [('500','250'),('192','768')]:
            pairs.extend([(parent,parent+'_'+mid),(parent+'_'+mid,parent+'_'+end)])
    root = OUT.parent/'followup/acceptance/final'
    verify(read(root/'manifest.json')['R06/coverage.csv'],sha256(root/'R06/coverage.csv'))
    coverage = table(root/'R06/coverage.csv')
    reuse = {r['name']:r['key'] for r in table(OUT/'prior-refinement.csv')}
    for record in coverage:
        record['r16'] = [name for name,key in reuse.items() if key==record['key']]
        record['unresolved'] = [field for field in ('critical','total_over','state_over','flip')
                                if record[field]=='True']
        record['next'] = 'retain unresolved, local event replay' if record['unresolved'] else 'prior only'
    save(DEST/'coverage.csv',coverage)
    index = {r['name']:dict(prior=reuse.get(r['name']),comparisons=[p for p in pairs
              if p[0]==r['name']]) for r in table(OUT/'system-coverage.csv')}
    for name in PARENTS:
        index.setdefault(name,dict(prior=None))['comparisons'] = [p for p in pairs if p[0]==name]
    for name,record in index.items():
        record['next'] = ('compare per metric' if record['comparisons'] else
                          'see R06' if record['prior'] else 'pending independent dt and disk axes')
    write(DEST/'resolution-plan.json',dict(index=index,pairs=pairs,new={CROSS:JOB,**JOBS},
        remaining='unresolved unless directly compared or exact prior identity'))
    states,events,values,windows = [],[],[],[]
    for left,right in pairs:
        state,seq,data,local = compare(left,right)
        windows.extend(local)
        states.append(state)
        events.extend(seq)
        values.extend(data)
    save(DEST/'window-metrics.csv',windows)
    save(DEST/'first-difference.csv',states)
    save(DEST/'event-matches.csv',events)
    save(DEST/'resolution-by-metric.csv',values)


if __name__=='__main__':
    report()
