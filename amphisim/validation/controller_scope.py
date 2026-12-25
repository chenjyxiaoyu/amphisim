"""R17. Single-factor feedback pairs on checked, immutable R16 environments."""
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace

import numpy as np

from amphisim.simulation.run import simulate
from .contact_baseline import sha256
from .paired_trials import write
from .platform_checks import save
from .system_evidence import checked_start, history, read, verify
from .system_scope import OUT, SOURCE

LOCK = OUT/'frozen-environment.json'


def intervention(model,gain):
    scenario = model.configuration['scenario']
    verify(('load_aware','limited',.7,.35),(scenario['control_mode'],scenario['observation_mode'],
                                            model.priority_command.speed_feedback,gain))
    return replace(model,priority_command=replace(model.priority_command,speed_feedback=gain),
                   model_digest=None)


def check_lock():
    lock = read(LOCK)
    verify(lock['platform'],sha256(SOURCE/'manifest.json'))
    verify(lock['plan'],sha256(OUT/'system-plan.json'))
    design = read(OUT/'system-plan.json')
    verify(lock['controls'],design['controls'])
    verify(lock['diagnostic'],design['diagnostic'])
    verify(lock['bias'],sha256(OUT/'bias-plan.json'))
    jobs = design['jobs'] | read(OUT/'bias-plan.json')
    verify(lock['inputs'],{n:sha256(OUT/n/'trial.json') for n in jobs})
    for name in lock['inputs']:
        verify(read(OUT/name/'trial.json')['sha'],sha256(OUT/name/'history.npz'))
    return lock


def diagnostic(name):
    info,h = history(name)
    model = checked_start(info)
    verify(False,info['job'].get('common',False))
    lock = read(LOCK)
    changed = intervention(model,lock['diagnostic'])
    result = simulate(changed)
    dest = OUT/('feedback-'+name)
    dest.mkdir(exist_ok=True)
    raw = dest/'history.npz'
    np.savez(raw,**result.history.arrays)
    write(dest/'trial.json',dict(job=info['job'],config=info['config'],override=lock['diagnostic'],
          frozen=sha256(LOCK),parent=sha256(OUT/name/'trial.json'),sha=sha256(raw),
          status=result.status,acceptance=result.report.acceptance,
          failure=asdict(result.report.failure) if result.report.failure else None))
    return name


def tracking(name,info,h):
    report = info['acceptance']
    limit = info['config']['scenario']['control']['integral_limit_m_s']
    for window,start in [('full',0),('last_second',h['t'][-1]-1)]:
        idx = h['t']>=start
        dz = h['position_world_m'][idx,2]-h['reference_position_world_m'][idx,2]
        q = h['quaternion_wxyz'][idx]
        tilt = np.rad2deg(np.arccos(np.clip(1-2*(q[:,1:3]**2).sum(1),-1,1)))
        gap = h['command_target_thrust_N'][idx]-h['T'][idx]
        speed = h['command_target_rpm'][idx]-h['rpm'][idx]
        events = [e for rotor in report['crossings']['local'].values() for e in rotor if e['time_s']>=start]
        yield dict(name=name,window=window,samples=len(dz),local_exits=sum(e['direction']=='exit' for e in events),
                   local_entries=sum(e['direction']=='entry' for e in events),
                   rms_z_m=np.sqrt(np.mean(dz**2)),final_z_error_m=dz[-1],tilt_deg=max(tilt),
                   gap_mean_N=gap.sum(1).mean(),gap_max_N=gap.sum(1).max(),
                   demand_minus_allocated_N=(h['requested_wrench'][idx,0]-h['allocated_wrench'][idx,0]).max(),
                   speed_rms_rpm=np.sqrt(np.mean(speed**2)),integral_limit_frames=int(
                       (abs(h['priority_integrals_m_s'][idx,2])>=limit-1e-12).sum()),
                   duty_max=h['duty'][idx].max(),command_limit_frames=h['command_limited'][idx].any(1).sum(),
                   current_limit_frames=h['current_limited'][idx].any(1).sum())


def supporting(h):
    with (SOURCE/'R10/tracking.csv').open() as f:
        drive = list(csv.DictReader(f))
    for row in drive:
        i = np.flatnonzero(h['t']==float(row['t'])).item()
        np.testing.assert_allclose([h['requested_wrench'][i,0],h['T'][i].sum()],
            [float(row['requested_N']),float(row['actual_N'])],rtol=1e-12,atol=1e-12)
    with (SOURCE/'R15/joint-estimator.csv').open() as f:
        sensor = [r for r in csv.DictReader(f) if r['rotor']=='M3' and r['window']=='reentry']
    if not drive or not sensor:
        raise ValueError('missing R10/R15 evidence')
    write(OUT/'controller-evidence.json',dict(drive=drive,sensor=sensor,scope='trim-VG baseline only'))


def report():
    lock = check_lock()
    rows,stats,failures = [],[],{}
    for name in lock['controls']:
        ref,h = history(name)
        checked_start(ref)
        candidate,c = history('feedback-'+name)
        verify(candidate['frozen'],sha256(LOCK))
        verify(candidate['parent'],lock['inputs'][name])
        verify(candidate['config'],ref['config'])
        verify(candidate['override'],lock['diagnostic'])
        for k in ('t','reference_position_world_m','reference_velocity_world_mps','observation_time_s'):
            np.testing.assert_array_equal(c[k],h[k])
        for k in ('rpm','position_world_m','velocity_world_mps','quaternion_wxyz','omega_body_radps'):
            np.testing.assert_array_equal(c[k][0],h[k][0])
        if name=='trim-VG':
            supporting(h)
        for label,r,data in [(name,ref,h),('feedback-'+name,candidate,c)]:
            a = r['acceptance']
            mission = a['evaluation']['mission']['status']
            if mission!='passed' or not a['passed']:
                failures[label] = dict(path=label+'/history.npz',sha=r['sha'],failure=a['first_failure'])
            rows.append(dict(pair=name,name=label,gain=r.get('override',.7),mission=mission,
                        background=a['checks']['background_crossing'],local=a['checks']['local_crossing'],
                        hold=a['checks']['stable_final_second'],recovery_s=a['metrics']['recovery_after_last_crossing_s'],
                        environment=lock['inputs'][name],sha=r['sha']))
            stats.extend(tracking(label,r,data))
    save(OUT/'controller-pairs.csv',rows)
    save(OUT/'tracking-diagnostics.csv',stats)
    write(OUT/'failures.json',failures)


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(diagnostic,check_lock()['controls']))
    report()
