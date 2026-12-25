"""R17. Single-factor feedback pairs on checked, immutable R16 environments."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from dataclasses import asdict, replace

import numpy as np

from amphisim.simulation.run import simulate
from .contact_baseline import sha256
from .paired_trials import write
from .platform_checks import save
from .system_evidence import checked_start, history, read, verify, tilt_degrees
from .system_scope import OUT, SOURCE, NOMINAL_GAIN, TEST_GAIN

LOCK = OUT/'frozen-environment.json'


def permissions(model):
    obs = model.manifest()['observations']
    verify('simulated_timestamped_sensor',obs['body_and_shaft'])
    verify('filtered_simulated_wet_switch',obs['medium'])
    verify('observed_pose_and_shaft_speed_past_duty',obs['command_weights']['inputs'])
    verify(model.configuration['scenario']['limited_sensor'],asdict(model.sensor))
    return obs


def intervention(model,gain):
    permissions(model)
    scenario = model.configuration['scenario']
    verify(('load_aware','limited',NOMINAL_GAIN,TEST_GAIN),(scenario['control_mode'],scenario['observation_mode'],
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
    info,_ = history(name)
    model = checked_start(info)
    verify(False,info['job'].get('common',False))
    lock = read(LOCK)
    changed = intervention(model,lock['diagnostic'])
    result = simulate(changed)
    dest = OUT/('feedback-'+name)
    dest.mkdir(exist_ok=True)
    raw = dest/'history.npz'
    np.savez(raw,**result.history.arrays)
    write(dest/'trial.json',dict(job=info['job'],config=changed.configuration,override=changed.priority_command.speed_feedback,
          permissions=permissions(changed),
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
        tilt = tilt_degrees(q)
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
    with (SOURCE/'R10/attitude-slice.csv').open() as f:
        trials = list(csv.DictReader(f))
    for row in drive:
        i = np.flatnonzero(h['t']==float(row['t'])).item()
        np.testing.assert_allclose([h['requested_wrench'][i,0],h['T'][i].sum()],
            [float(row['requested_N']),float(row['actual_N'])],rtol=1e-12,atol=1e-12)
        matched = [x for x in trials if x['t']==row['t'] and float(x['sample_N'])==float(row['requested_N'])]
        if len(matched)!=1 or h['disk_min_clearance_m'][i].min()<=0:
            raise ValueError('R10 steady dry slice mismatch')
        sample = matched[0]
        verify(row['steady_air'],sample['reachable'])
        row.update(demand_sample_reachable=sample['reachable']=='True',
                   rpm_inverse_max_error=float(max(abs(h['command_target_rpm'][i]-json.loads(sample['rpm'])))),
                   feedforward_minus_command_duty=float(np.mean(json.loads(sample['duty'])-h['duty'][i])),
                   finite_gap_N=float(row['requested_N'])-float(row['predicted_30ms_N']),
                   z_integral_m_s=float(h['priority_integrals_m_s'][i,2]))
    with (SOURCE/'R15/joint-estimator.csv').open() as f:
        sensor = [r for r in csv.DictReader(f) if r['rotor']=='M3' and r['window']=='reentry']
    base = [r for r in sensor if '-baseline-' in r['id']]
    if len(base)!=1 or float(base[0]['baseline_difference'])>1e-12 or len(drive)!=5:
        raise ValueError('unverified R10/R15 replay')
    if not drive or not sensor:
        raise ValueError('missing R10/R15 evidence')
    write(OUT/'controller-evidence.json',dict(drive=drive,sensor=sensor,scope='trim-VG baseline only'))


def report():
    lock = check_lock()
    rows,stats,failures = [],[],{}
    for name in lock['controls']:
        ref,h = history(name)
        original = checked_start(ref)
        candidate,c = history('feedback-'+name)
        verify(candidate['frozen'],sha256(LOCK))
        verify(candidate['parent'],lock['inputs'][name])
        verify(candidate['job'],ref['job'])
        verify(candidate['config'],ref['config'])
        verify(candidate['permissions'],permissions(original))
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
            rows.append(dict(pair=name,name=label,gain=r.get('override',NOMINAL_GAIN),mission=mission,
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
