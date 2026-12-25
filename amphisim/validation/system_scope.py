"""R16 pre-registered system trials and R17 isolated feedback intervention."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from .contact_closed import make_model, WAVE
from .contact_baseline import sha256
from .paired_trials import write
from .platform_checks import ROOT

OUT = ROOT/'system-v1'
SOURCE = ROOT/'platform-v2'
TILT = 'attitude_priority_inclined_exit'
HUB, DISK = 'hub_curve', 'disk_shallow'
PAIRS = [('V','G'), ('J','Q'), ('D','A'), ('N','F'), ('W','S')]
FACTORS = dict(V=('open_circuit_voltage_V',.9), G=('esc_gain',.9),
               J=('shaft_inertia_kg_m2',1.3), Q=('torque_water_Nm',1.1))
PATCH = dict(D=dict(hydro_drag_scale=1.2), A=dict(added_mass_scale=1.2),
             N=dict(near_water_model='off'), F=dict(blade_film_inertia=False,blade_film_torque=False),
             W=dict(wake_model='off'))


def interaction(values):
    base, left, right, joint = values
    return None if None in values else joint-left-right+base


def plan():
    jobs = {}
    for path in sorted(Path('configs/scenarios').glob('*.json')):
        for contact in (HUB,DISK):
            jobs[path.stem+'-'+contact] = dict(scene=path.stem,contact=contact)
    for a,b in PAIRS:
        for arm in ('',a,b,a+b):
            jobs['common-'+arm] = dict(arm=arm,common=True)
            jobs['trim-'+arm] = dict(arm=arm)
    jobs.update(seed15=dict(seed=15,arm=''), tilt=dict(scene=TILT,arm=''), delay=dict(delay=.005,arm=''))
    return jobs


def model(job):
    root = Path.cwd()
    if 'contact' in job:
        config = ScenarioResolver(root).resolve(job['scene'],overrides=dict(
            contact_model=job['contact'],recording=dict(level='full',plots=False)))
        return prepare(config,root)
    arm = job['arm']
    requests = [dict(factor=FACTORS[x][0],multiplier=FACTORS[x][1]) for x in arm if x in FACTORS]
    patch = {k:v for x in arm for k,v in PATCH.get(x,{}).items()}
    if 'bias' in job:
        patch['limited_sensor'] = dict(period_s=.001,delay_s=0.,max_age_s=.008,
                                       noise_std=0.,bias=job['bias'],seed=0)
    return make_model(root,job.get('scene',WAVE),'W',job.get('dt',.001),job.get('scale',1),
                      job.get('seed',17),delay=job.get('delay',0.),overrides=patch,
                      contact_model=DISK if 'S' in arm else HUB,
                      plant=dict(components=requests) if len(requests)>1 else next(iter(requests),None))


def start(job):
    m = model(job)
    state,trim = initialize(m)
    if job.get('common'):
        ref,_ = initialize(model(dict(arm='',dt=job.get('dt',.001),scale=job.get('scale',1))))
        state = replace(state,body=ref.body,shaft_speed_radps=ref.shaft_speed_radps,
                        duty=ref.duty,previous_bus_V=ref.previous_bus_V)
    return m,state,trim


def run(item):
    name,job = item
    dest = OUT/name
    dest.mkdir(exist_ok=True)
    record = dest/'trial.json'
    raw = dest/'history.npz'
    if record.exists():
        old = json.loads(record.read_text())
        if old['job']!=job or old['sha']!=sha256(raw):
            raise ValueError(name)
        return name
    try:
        m,state,trim = start(job)
    except (ValueError, RuntimeError) as exc:
        write(dest/'error.json',dict(job=job,error=str(exc)))
        return (name,str(exc))
    initial = Checkpoint(m.model_digest,state) if m.model_digest else None
    result = simulate(m,resume=initial if job.get('common') else None)
    np.savez(raw,**result.history.arrays)
    write(record,dict(job=job,sha=sha256(raw),config=m.configuration,clock=asdict(m.clock),
          initial=checkpoint_snapshot(initial) if initial else asdict(state),trim=asdict(trim),
          status=result.status,failure=asdict(result.report.failure) if result.report.failure else None,acceptance=result.report.acceptance))
    return name


def batch(jobs):
    with ProcessPoolExecutor(12) as pool:
        for name in pool.map(run,jobs.items()):
            print(name,flush=True)


def supplement():
    jobs = {'bias':dict(arm='',bias=.001)}
    write(OUT/'bias-plan.json',jobs)
    return run(next(iter(jobs.items())))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    jobs = plan()
    write(OUT/'system-plan.json',dict(jobs=jobs,factors=FACTORS,patch=PATCH,pairs=PAIRS,
         diagnostic=.35,controls=['tilt','seed15','trim-','trim-V','trim-G','trim-VG','delay','trim-S']))
    batch(jobs)
    supplement()
