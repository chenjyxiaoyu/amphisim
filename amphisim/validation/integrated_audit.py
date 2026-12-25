"""Reassess actual histories, never fill gaps with prior verdicts."""
from dataclasses import asdict
from itertools import count
import json
import numpy as np

from amphisim.results.assessment import assess
from amphisim.simulation.run import simulate
from .integrated_jobs import OUT, ROOT, NEW, read, verify, sha256, check_samples, write, start
from .system_evidence import audit_history, checked_start
from .controller_scope import permissions
from .integrated_signs import EXTRA
from .resolution_replay import verified_model
from .resolution_audit import compare, save
from .joint import clocks, WAVE
from types import SimpleNamespace


def record(name):
    return (ROOT if name in NEW or name in EXTRA else OUT)/name/'trial.json'


def load(name):
    path = record(name)
    info = read(path)
    raw = path.with_name('history.npz')
    verify(info['sha'],sha256(raw))
    m = verified_model(name,info)
    if name.startswith('feedback-'):
        info['clock'] = asdict(m.clock)
    with np.load(raw) as f:
        h = dict(f)
    check_samples(info,h)
    return m,info,h


def evaluate(m,h,height=.025,trim=None):
    cfg = dict(m.manifest(),rotor_ids=list(m.geometry.rotor_ids))
    meta = dict(status='complete',resolved_config=cfg,runtime=dict(asdict(m.clock),first_sample_step=0),
                last_valid_step=m.clock.intervals,failure=None,trim=trim)
    return assess(h,meta,dict(height_m=height))


def ledger(name):
    m,i,h = load(name)
    report = evaluate(m,h,trim=i.get('trim'))
    for key in ('passed','crossings','checks'):
        verify(i['acceptance'][key],report[key])
    row = audit_history(name,dict(i,acceptance=report),h,m)
    if name=='trim-':
        strict = evaluate(m,h,1e-6)['evaluation']
        verify(strict['physics'],report['evaluation']['physics'])
        if strict['mission']['status']==row['mission']:
            raise ValueError('mission negative control did not flip')
    if m.load_estimator is not None:
        if "limited_sensor" in m.configuration["scenario"]:
            permissions(m)
        else:
            obs = m.manifest()["observations"]
            verify("observed_pose_and_shaft_speed_past_duty",obs["command_weights"]["inputs"])
            verify("simulated_timestamped_sensor",obs["body_and_shaft"])
        if np.any(h['observation_time_s']>h['t']+1e-12):
            raise ValueError('future evidence')
    if name in NEW or name in EXTRA:
        verify((NEW|EXTRA)[name],i['job'])
        clocks(SimpleNamespace(us=round(m.clock.dt_s*1e6),scene=WAVE,delay_ms=0),h)
        verify(48,m.load_estimator.offsets_B.shape[1])
        verify(48*i['job']['scale']**2,m.wet_step.grid.offset_B.shape[1])
    mass = drain = pickup = None
    if 'hull_film_mass_sections_kg' in h:
        x = h['hull_film_mass_sections_kg']
        incoming = h['hull_pickup_kg'][1:]
        outgoing = incoming-np.diff(x,axis=0)
        np.testing.assert_allclose(x.sum(1),h['carried_water_kg'],atol=1e-12,rtol=0)
        if min(x.min(),incoming.min(),outgoing.min(),h['blade_film_mass_kg'].min()) < -1e-12:
            raise ValueError('negative water budget: '+name)
        mass,pickup,drain = x.sum(1).max(),incoming.sum(),outgoing.sum()
    failures = set(json.loads(row['first_s']))-{'dry_memory'}
    healthy = not failures and all(row[k]=='passed' for k in ('energy','numerical','bounds'))
    def outside(key):
        return report['domains'].get(key,{}).get('all_rotors',{}).get('outside_s')
    peak = np.unravel_index(abs(h['T']).argmax(),h['T'].shape)
    outside_domain = any(outside(k) for k in ('near_water','exit_fr'))
    scope = 'isolate' if not healthy else 'domain_stress_only' if outside_domain else 'simulation_only'
    return dict(row,scope=scope,fr_outside_s=outside('exit_fr'),near_outside_s=outside('near_water'),
                contact_seen=bool((h['disk_min_clearance_m']<0).any()) if m.wet_step else False,sha=i['sha'],peak_carried_kg=mass,pickup_kg=pickup,inferred_release_kg=drain,
                observed=m.sensor is not None,eligible=healthy,first_peak_s=h['t'][peak[0]],
                peak_rotor=m.geometry.rotor_ids[peak[1]],
                background=report['checks'].get('background_crossing'),local=report['checks'].get('local_crossing'))


def native(name):
    m,i,h = load(name)
    return i['acceptance'],h


def refine():
    groups = [[],[],[],[]]
    for parent in ('NS','S15'):
        for axis in [('500','250'),('192','768')]:
            for left,right in zip(('',axis[0]),axis):
                state,*arrays = compare(parent+left,parent+right,native)
                groups[0].append(state)
                for group,rows in zip(groups[1:],arrays,strict=True):
                    group.extend(rows)
    for label,rows in zip(('state','events','loads','windows'),groups):
        save(ROOT/(label+'.csv'),rows)
    return groups


def restart():
    m,_,h = load('NS')
    index = count()
    run = simulate(m,cancelled=lambda:next(index)==5265)
    verify('cancelled',run.status)
    tail = simulate(m,resume=run.checkpoint)
    verify('complete',tail.status)
    for k,v in h.items():
        np.testing.assert_array_equal(np.concatenate((run.history[k],tail.history[k])),v)
    write(ROOT/'restart.json',dict(case='NS',fields=len(h),step=5265,sha=sha256(ROOT/'NS/history.npz')))


if __name__=='__main__':
    restart()
