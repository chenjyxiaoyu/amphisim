"""Restartable independent refinements with immutable R17 parent locks."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import shutil
import numpy as np
from .resolution_replay import DEST,OUT,model,read,verify,sha256
from amphisim.simulation.run import simulate
from .controller_scope import intervention
from .paired_trials import write
from .system_scope import plan

PARENTS = ['seed15','trim-','trim-V','trim-G','trim-VG']
PARENTS += ['feedback-'+p for p in PARENTS]
AXES = {'500':(.0005,1),'250':(.00025,1),'192':(.001,2),'768':(.001,4)}
JOBS = {p+'_'+k:dict(parent=p,dt=dt,scale=s) for p in PARENTS for k,(dt,s) in AXES.items()}


JOBS.update({arm+'cross':dict(parent='trim-'+arm,dt=.00025,scale=4)
             for arm in ('N','NF')})


def prepare(job):
    parent = job['parent']
    source = OUT/parent/'trial.json'
    record = read(source)
    base = plan()[parent.removeprefix('feedback-')]
    verify(record['job'],base)
    m = model(dict(base,dt=job['dt'],scale=job['scale']))
    if parent.startswith('feedback-'):
        verify(record['override'],.35)
        m = intervention(m,.35)
    return m,dict(job=job,parent_sha=sha256(source),clock=asdict(m.clock),config=m.configuration)


def run(name):
    folder = DEST/name
    folder.mkdir(exist_ok=True)
    m,identity = prepare(JOBS[name])
    record = folder/'trial.json'
    raw = folder/'history.npz'
    if record.exists():
        old = read(record)
        verify(identity,old['identity'])
        verify(old['sha'],sha256(raw))
        return name
    result = simulate(m)
    if result.status!='complete':
        raise RuntimeError(name)
    np.savez(raw,**result.history.arrays)
    write(folder/'pending.json',dict(identity=identity,sha=sha256(raw),acceptance=result.report.acceptance))
    (folder/'pending.json').replace(record)
    return name


def cross_checks():
    from . import system_scope
    system_scope.run(('DA250x192',dict(arm='DA',dt=.00025,scale=2)),output=DEST)
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(run,['Ncross','NFcross'])))


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    free = shutil.disk_usage(DEST).free
    budget = 280000000 + sum(int(70e6*.001/job['dt']) for name,job in JOBS.items() if not (DEST/name/'trial.json').exists())
    if free<budget+2e9:
        raise RuntimeError('disk budget')
    if not (DEST/'jobs.json').exists():
        write(DEST/'jobs.json',dict(free=free,budget=budget,jobs=JOBS))
    cross_checks()
    with ProcessPoolExecutor(12) as pool:
        for key in pool.map(run,sorted(JOBS,key=lambda key:JOBS[key]['dt'])):
            print(key,flush=True)
