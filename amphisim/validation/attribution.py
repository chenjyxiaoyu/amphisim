"""R27. Held-command replay precedes explicit single-factor controller trials."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
import shutil
import numpy as np

from amphisim.simulation.run import simulate
from amphisim.simulation.step import Workspace, step
from .controller_scope import permissions
from .integrated_report import FROZEN, OUT, read, reopen, sha256, verify, write
from .resolution_jobs import AXES
from .system_scope import model
from .system_evidence import history

ROOT = OUT.parent/'attribution-v1/R27'
PLAN = ROOT/'interventions.json'
BASE = ('trim-', 'trim-VG')
LEVELS = {'native': (.001, 1), **AXES}
JOBS = {f'{p}_{k}_{l}': (p,k,l) for l in ('250','768','500','192','native')
        for p in BASE for k in ('inverse','integral','delay')}


def candidate(m, key):
    permissions(m)
    verify(.7,m.priority_command.speed_feedback)
    if key == 'inverse':
        change = dict(priority_command=replace(m.priority_command,loaded_feedforward=True))
    elif key == 'integral':
        law = replace(m.priority.args[0],integral_limit=2.)
        change = dict(priority=partial(m.priority.func,law))
    elif key == 'delay':
        change = dict(sensor=replace(m.sensor,delay_s=.005))
    else:
        raise ValueError(key)
    return replace(m,**change,model_digest=None)


def held(name):
    m,s,_ = reopen(name)
    _,h = history(name)
    m = replace(m,priority=None,sensor=None,load_estimator=None)
    w = Workspace()
    rows = []
    for i,duty in enumerate(h['duty']):
        view,s = step(m,replace(s,duty=duty),None,w,advance=i<m.clock.intervals)
        rows.append(np.r_[view.current.body.position_W,view.current.shaft_speed_radps*30/np.pi,
                          view.propeller.T_N,view.propeller.Q_Nm])
    ref = np.column_stack([h[k] for k in ('position_world_m','rpm','T','Q')])
    np.testing.assert_allclose(rows,ref,atol=1e-12,rtol=1e-12)
    return float(np.max(abs(rows-ref)))


def setup(name, *, audit=None):
    parent,key,level = JOBS[name]
    base,_,_ = reopen(parent)
    dt,scale = LEVELS[level]
    if level != 'native':
        base = model(dict(read(FROZEN)['cases'][parent]['job'],dt=dt,scale=scale))
    m = candidate(base,key)
    if audit is not None:
        audit(base,m,key)
    return m,dict(parent=parent,key=key,level=level,base=base.model_digest,
                                    plan=sha256(PLAN))


def protocol_snapshot():
    """One source and threshold lock per batch, including already completed jobs."""
    files = [p for p in Path('amphisim').rglob('*.py') if 'validation' not in p.parts]
    files.extend(Path(__file__).with_name(k+'.py').relative_to(Path.cwd())
                 for k in ('attribution','system_scope','joint'))
    protocol = dict(plan=sha256(PLAN),source={str(p):sha256(p) for p in sorted(files)},
                    fork='independent trim at t=0, identical pre-command state',
                    replay=dict(rtol=1e-12,atol=1e-12,fields='position m, rpm, T N, Q Nm'),
                    tracking='signed dz mm, horizontal RMS m, wrench N/Nm, speed rpm, limits in frames',
                    rules='unchanged mission height 25 mm; R19 position 5 mm, tilt 0.5 deg, peak 5%, impulse 2%',
                    basis='R17 controller pairs, R19 numerical investigation, R24 dry constant duty')
    return protocol


def verify_protocol():
    path = ROOT/'protocol.json'
    protocol = protocol_snapshot()
    if path.exists():
        verify(protocol,read(path))
    elif any(ROOT.glob('*/trial.json')):
        raise ValueError('missing protocol for cached trajectory')
    else:
        write(path,protocol)


def run(name):
    m,identity = setup(name)
    folder = ROOT/name
    folder.mkdir(exist_ok=True)
    raw = folder/'history.npz'
    path = folder/'trial.json'
    if path.exists():
        data = read(path)
        verify(identity,data['identity'])
        verify(data['sha'],sha256(raw))
        return name
    result = simulate(m)
    if result.status!='complete':
        raise RuntimeError(name,result.report.failure)
    np.savez(raw,**result.history.arrays)
    write(folder/'pending.json',dict(identity=identity,sha=sha256(raw),acceptance=result.report.acceptance))
    (folder/'pending.json').replace(path)
    return name


def design():
    return dict(frozen=sha256(FROZEN),jobs=JOBS,levels=LEVELS,fork_s=0,gain=.7,
                factors=dict(inverse='loaded_feedforward',integral=2.,delay=.005),
                thresholds='unchanged mission + R19',exclude='identity or incomplete only',
                budget_GiB=5,reuse='plan, parent and trajectory SHA',historical_pairs=8)


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        verify(design(),read(PLAN))
    else:
        if shutil.disk_usage(ROOT).free<5*1024**3:
            raise ValueError('need 5 GiB')
        write(PLAN,design())
    verify_protocol()
    with ProcessPoolExecutor(12) as pool:
        write(ROOT/'held.json',dict(zip(BASE,pool.map(held,BASE),strict=True)))
        for name in pool.map(run,JOBS):
            print(name,flush=True)
