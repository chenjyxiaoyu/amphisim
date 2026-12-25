"""Rebuild the R16 physical ledger and lock each eligible controller input."""
import json
from dataclasses import asdict

import numpy as np

from amphisim.results.six_dof import json_ready
from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
from .contact_baseline import sha256
from .drive_energy import audit_energy
from .paired_trials import write
from .platform_checks import save
from .system_scope import OUT, SOURCE, PAIRS, interaction, start, plan


def verify(expected, actual):
    if json_ready(expected) != json_ready(actual):
        raise ValueError("frozen trial identity or population mismatch")


def read(path):
    return json.loads(path.read_text())


def history(name):
    folder = OUT/name
    info = read(folder/'trial.json')
    path = folder/'history.npz'
    verify(info['sha'],sha256(path))
    with np.load(path) as data:
        return info,dict(data)


def checked_start(info):
    model,state,_ = start(info['job'])
    verify(info['config'],model.configuration)
    verify(info['clock'],asdict(model.clock))
    if not model.model_digest:
        verify(info['initial'],asdict(state))
    if model.model_digest:
        verify(info['initial'],checkpoint_snapshot(Checkpoint(model.model_digest,state)))
    return model


def tilt_degrees(h):
    return np.rad2deg(np.arccos(np.clip(1-2*(h[:,1:3]**2).sum(1),-1,1)))


def metrics(h):
    dt = np.diff(h['t'])
    tilt = tilt_degrees(h['quaternion_wxyz'])
    return dict(final_z_m=h['position_world_m'][-1,2],tilt_deg=max(tilt),
                peak_N=h['T'].max(), peak_Nm=h['Q'].max(),
                impulse_Ns=dt@h['T'][:-1].sum(1), impulse_Nms=dt@h['Q'][:-1].sum(1))


def audit(name):
    info,h = history(name)
    m = checked_start(info)
    return audit_history(name,info,h,m)


def audit_history(name,info,h,m):
    dt = m.clock.dt_s
    t = h['t']
    np.testing.assert_allclose(t,np.arange(m.clock.intervals+1)*dt,rtol=0,atol=1e-12)
    force = h['force_terms_world_N'].sum(1)-h['force_world_N']
    moment = h['moment_terms_body_Nm'].sum(1)-h['torque_body_Nm']
    w = h['omega_body_radps']
    acc = np.column_stack((h['acceleration_world_mps2'][:-1],np.diff(w,axis=0)/dt))
    lhs = np.einsum('nij,nj->ni',h['effective_inertia'][:-1,3:],acc)
    gyro = np.cross(w[:-1],w[:-1]@m.inertia_com_kg_m2.T)
    angular = lhs+gyro-h['torque_body_Nm'][:-1]
    energy = audit_energy(h,m.powertrain)
    reasons = {}
    for key,res in [('force',force),('moment',moment),('angular',angular)]:
        bad = np.flatnonzero(abs(res).max(1)>1e-10)
        if len(bad):
            reasons[key] = t[bad[0]]
    for k,row in energy.get('channels',{}).items():
        if row['first_failure'] is not None:
            reasons[k] = t[row['first_failure'][0]]
    tails = None
    if m.wet_step:
        dry = h['disk_min_clearance_m']>m.propeller_map.params.band_m
        residual = dry & (abs(h['weight_used']).max(-1)>1e-12)
        tails = int(residual.sum())
        if tails:
            reasons['dry_memory'] = t[np.nonzero(residual)[0][0]]
    e = info['acceptance']['evaluation']
    return dict(name=name,controller=info['config']['scenario']['control_mode'],
                contact_active=m.wet_step is not None,mission=e['mission']['status'],
                bounds=e['physics']['status'],numerical=e['numerical']['status'],
                force_N=abs(force).max(),moment_Nm=abs(moment).max(),angular_Nm=abs(angular).max(),
                solve=h['solve_residual'].max(),energy=energy['status'],
                source_J=energy['source_J'].sum() if 'source_J' in energy else None,
                film_exchange_J=abs(energy['unresolved_film_energy_J']).sum() if 'source_J' in energy else None,
                dry_rotor_frames=tails,first_s=json.dumps(json_ready(reasons)),**metrics(h))


def protocol(info):
    c = info['config']
    s = c['scenario']
    return [c['controller'],c['environment'],s['control'],s['reference'],s['limited_sensor'],
            s['observation_mode'],info['clock']]


def contrasts(rows):
    for prefix in ('common-','trim-'):
        for a,b in PAIRS:
            names = [prefix+x for x in ('',a,b,a+b)]
            if any(n not in rows for n in names):
                yield dict(group=prefix+a+b,metric='uncovered',sources='|'.join(names))
                continue
            records = [read(OUT/n/'trial.json') for n in names]
            for r in records[1:]:
                verify(protocol(records[0]),protocol(r))
                if prefix=='common-':
                    for k in ('body','shaft_speed_radps','duty','previous_bus_V'):
                        verify(records[0]['initial']['state'][k],r['initial']['state'][k])
            for key in ('final_z_m','tilt_deg','peak_N','peak_Nm','impulse_Ns','impulse_Nms','source_J'):
                values = [rows[n][key] for n in names]
                yield dict(group=prefix+a+b,metric=key,base=values[0],left=values[1],right=values[2],
                           joint=values[3],interaction=interaction(values),low=min(values),high=max(values),
                           sources='|'.join(names))


def freeze():
    manifest = read(SOURCE/'manifest.json')
    for path,digest in manifest['outputs'].items():
        verify(digest,sha256(SOURCE/path))
    design = read(OUT/'system-plan.json')
    verify(design['jobs'],plan())
    extra = read(OUT/'bias-plan.json')
    verify(extra,{'bias':dict(arm='',bias=.001)})
    jobs = design['jobs'] | extra
    rows,blocked = {},{}
    for name,job in jobs.items():
        path = OUT/name/'trial.json'
        if not path.exists() and (OUT/name/'error.json').exists():
            failure = read(OUT/name/'error.json')
            verify(job,failure['job'])
            blocked[name] = failure['error']
            continue
        verify(job,read(path)['job'])
        rows[name] = audit(name)
    coverage = list(rows.values())+[dict(name=k,mission='unavailable',first_s=v) for k,v in blocked.items()]
    save(OUT/'system-coverage.csv',coverage)
    save(OUT/'interactions.csv',sorted(contrasts(rows),key=lambda r:r['metric']=='uncovered'))
    if blocked:
        write(OUT/'blocked.json',blocked)
        raise ValueError('unavailable conditions retained, cannot freeze complete population')
    frozen = dict(bias=sha256(OUT/'bias-plan.json'),platform=sha256(SOURCE/'manifest.json'),plan=sha256(OUT/'system-plan.json'),
                  inputs={n:sha256(OUT/n/'trial.json') for n in rows},controls=design['controls'],
                  diagnostic=design['diagnostic'])
    write(OUT/'frozen-environment.json',frozen)


if __name__=='__main__':
    freeze()
