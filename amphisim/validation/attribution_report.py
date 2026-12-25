"""Paired R27 attribution. Offline feasibility never enters the simulated command."""
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from types import SimpleNamespace
import numpy as np

from .attribution import BASE, ROOT, JOBS, PLAN, design, candidate, setup
from .integrated_report import (FROZEN, OUT, read, verify, sha256, write, lock,
                                table, save, check_pairs, reopen, compare, DEST)
from .integrated_audit import load, evaluate
from .system_evidence import audit_history
from .drive_dynamics import validate_drive, point
from .resolution_jobs import JOBS as PRIOR, prepare
from .joint import WAVE, clocks


def guard(base,m,key):
    validate_drive(m)
    for f in fields(base):
        if f.name not in ('priority','priority_command','sensor','model_digest'):
            if getattr(m,f.name) is not getattr(base,f.name):
                raise ValueError(f.name)
    verify((.7,key=='inverse',2. if key=='integral' else 1.,.005 if key=='delay' else 0.),
           (m.priority_command.speed_feedback,m.priority_command.loaded_feedforward,
            m.priority.args[0].integral_limit,getattr(m.sensor,'delay_s',None)))
    expected = candidate(base,key)
    verify(expected.sensor,m.sensor)
    verify(expected.priority.args,m.priority.args)
    if expected.priority.func is not m.priority.func:
        raise ValueError('law')
    for f in fields(m.priority_command):
        if f.name not in ('loaded_feedforward','coordinate_grid'):
            if getattr(base.priority_command,f.name) is not getattr(m.priority_command,f.name):
                raise ValueError(f.name)


def population(passes,failures):
    verify(sorted(n for n,v in passes.items() if not v),sorted(failures))


def reassess(m,h,original,trim=None):
    a = evaluate(m,h,trim=trim)
    for key in ('passed','checks','crossings','first_failure'):
        verify(original[key],a[key])
    return a


def gaps(name,m,a,h):
    t = h['t']
    requested,allocated = h['requested_wrench'],h['allocated_wrench']
    rotor = m.priority_command.allocation
    actual = np.column_stack((h['T'].sum(1),rotor.arm_m*(h['T']@rotor.roll_pitch_sign),
                              h['Q']@rotor.yaw_sign))
    pos = h['position_world_m']-h['reference_position_world_m']
    limit = m.priority.args[0].integral_limit
    for label,lo,hi in [('full',0,t[-1]),('last',t[-1]-1,t[-1]),('reentry',5.242,5.402)]:
        idx = (t>=lo)&(t<=hi)
        if not idx.any():
            yield dict(name=name,window=label,samples=0)
            continue
        def rms(x):
            return np.sqrt(np.mean(x[idx]**2))
        counts = {}
        for face in ('background','local'):
            for direction in ('entry','exit'):
                counts[face+'_'+direction] = sum(lo<=e['time_s']<=hi and e['direction']==direction
                    for seq in a['crossings'][face].values() for e in seq)
        row = dict(name=name,window=label,samples=idx.sum(),**counts,
                   recovery_frames=h['recovering'][idx].sum(),xy_rms_m=rms(np.linalg.norm(pos[:,:2],axis=1)),
                   dz_m=pos[idx,2][-1],z_rms_m=rms(pos[:,2]),rpm_rms=rms(h['command_target_rpm']-h['rpm']),
                   min_duty_margin=1-h['duty'][idx].max(),command_limited=h['command_limited'][idx].any(1).sum(),
                   integral_limit=limit,integral_hits=(abs(h['priority_integrals_m_s'][idx,2])>=limit-1e-12).sum(),
                   actual_current_hits=h['current_limited'][idx].any(1).sum())
        for stage,x in [('request_alloc',requested-allocated),('alloc_actual',allocated-actual)]:
            row[stage+'_N'] = x[idx,0].mean()
            for j,axis in enumerate('xyz',1):
                row[stage+'_'+axis+'_rms_Nm'] = rms(x[:,j])
        yield row


def archive(folder,identity):
    i = read(folder/'trial.json')
    verify(identity,i['identity'])
    verify(i['sha'],sha256(folder/'history.npz'))
    with np.load(folder/'history.npz') as raw:
        return i,dict(raw)


def pair_inputs(h,b,delay):
    for k in ('t','reference_position_world_m','reference_velocity_world_mps'):
        np.testing.assert_array_equal(h[k],b[k])
    for k in ('rpm','position_world_m','velocity_world_mps','quaternion_wxyz','omega_body_radps'):
        np.testing.assert_array_equal(h[k][0],b[k][0])
    if not delay:
        np.testing.assert_array_equal(h['observation_time_s'],b['observation_time_s'])


def entries():
    pairs = table(OUT/'controller-pairs.csv')
    check_pairs(pairs)
    verify(16,len(pairs))
    for r in pairs:
        name,parent = r['name'],r['pair']
        base,_,_ = reopen(parent)
        m,i,h = load(name)
        verify(r['sha'],i['sha'])
        verify(base.configuration,m.configuration)
        verify(float(r['gain']),m.priority_command.speed_feedback)
        if name!=parent:
            pair_inputs(h,load(parent)[2],False)
        yield name,parent,base.model_digest,m,i,h,OUT/name
    for p in BASE:
        for level in ('native','500','250','192','768'):
            parent = p if level=='native' else p+'_'+level
            if level=='native':
                base,_,b = load(p)
            else:
                base,identity = prepare(PRIOR[parent])
                i,b = archive(DEST/parent,identity)
                yield parent,parent,base.model_digest,base,i,b,DEST/parent
            for key in ('inverse','integral','delay'):
                name = f'{p}_{key}_{level}'
                m,identity = setup(name,audit=guard)
                verify(base.model_digest,identity['base'])
                i,h = archive(ROOT/name,identity)
                pair_inputs(h,b,key=='delay')
                clocks(SimpleNamespace(us=round(m.clock.dt_s*1e6),scene=WAVE,
                                       delay_ms=5 if key=='delay' else 0),h)
                yield name,parent,base.model_digest,m,i,h,ROOT/name


def feasibility(name,m,h):
    validate_drive(m)
    for k in range(9000,10001,250):
        if h['disk_min_clearance_m'][k].min()<=.005:
            raise ValueError('offline dry approximation in contact')
        gap,rows = point(m,h,k,name)
        for r in rows:
            yield dict(r,requested=gap['requested'],actual_N=gap['actual_N'],logged=gap['logged'])


def summarize():
    rows,stats,failures,passes = [],[],{},{}
    for name,parent,digest,m,i,h,folder in entries():
        a = reassess(m,h,i['acceptance'])
        passes[name] = a['passed']
        if not a['passed']:
            failures[name] = dict(path=str(folder/'history.npz'),sha=i['sha'],failure=a['first_failure'])
        if len(passes)==16:
            population(passes,read(OUT/'failures.json'))
            verify(6,len(failures))
        diagnostics = list(gaps(name,m,a,h))
        stats.extend(diagnostics)
        info = dict(config=m.configuration,acceptance=a)
        ledger = audit_history(name,info,h,m)
        verify([],sorted(set(json.loads(ledger['first_s']))-{'dry_memory'}))
        rows.append(dict(name=name,parent=parent,environment=digest,sha=i['sha'],
                    gain=m.priority_command.speed_feedback,delay=m.sensor.delay_s,
                    loaded=m.priority_command.loaded_feedforward,limit=m.priority.args[0].integral_limit,
                    passed=a['passed'],hold=a['checks']['stable_final_second'],
                    recovery_s=a['metrics']['recovery_after_last_crossing_s'],
                    dz_mm=1000*diagnostics[1]['dz_m'],gap_N=diagnostics[1]['alloc_actual_N'],
                    dry_frames=ledger['dry_rotor_frames'],energy=ledger['energy'],numerical=ledger['numerical']))
    verify(54,len(passes))
    population(passes,failures)
    save(ROOT/'pairs.csv',rows)
    save(ROOT/'tracking-gaps.csv',stats)
    write(ROOT/'failures.json',failures)
    return rows


def offline(name):
    m,identity = setup(name,audit=guard)
    _,h = archive(ROOT/name,identity)
    return list(feasibility(name,m,h))


def resolutions():
    def native(name):
        _,identity = setup(name,audit=guard)
        i,h = archive(ROOT/name,identity)
        return i['acceptance'],h

    groups = [[],[],[],[]]
    for name,(_,_,level) in JOBS.items():
        if level!='native':
            continue
        prefix = name.removesuffix(level)
        for l,r in (('native','500'),('500','250'),('native','192'),('192','768')):
            state,*arrays = compare(prefix+l,prefix+r,native)
            groups[0].append(state)
            for group,rows in zip(groups[1:],arrays,strict=True):
                group.extend(rows)
    for label,rows in zip(('state','events','loads','windows'),groups,strict=True):
        save(ROOT/(label+'.csv'),rows)
    states,events,loads,windows = groups
    return dict(comparisons=len(states),flips=sum(s['mission_flip'] for s in states),
                state_over=sum(not (s['position_ok'] and s['tilt_ok']) for s in states),
                events_unresolved=sum(not r['resolved'] for r in events),
                load_over=sum(not r['stable'] for r in loads),
                window_over=sum(not r['stable'] for r in windows))


def report():
    verify(design(),read(PLAN))
    verify(read(FROZEN.parent/'system-plan-v2.json')['inputs'],lock())
    replay = read(ROOT/'held.json')
    verify(sorted(BASE),sorted(replay))
    if not all(0<=v<=1e-8 for v in replay.values()):
        raise ValueError('replay')
    drive = OUT.parent/'drive-clocks-v1'
    prior = table(drive/'R24/feasible-commands.csv')
    verify(680,len(prior))
    with ProcessPoolExecutor(6) as pool:
        jobs = [n for n,(_,_,level) in JOBS.items() if level=='native']
        pending = [pool.submit(offline,n) for n in jobs]
        rows = summarize()
        current = [r for task in pending for r in task.result()]
    verify(510,len(current))
    cols = prior[0].keys()
    save(ROOT/'feasibility.csv',prior+[{k:r[k] for k in cols} for r in current])
    summary = dict(resolution=resolutions(),runs=len(rows),passed=sum(r['passed'] for r in rows),
                   clock_isolation={k:v['dz_m'] for k,v in read(drive/'R25/isolation.json').items()})
    write(ROOT/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    report()
