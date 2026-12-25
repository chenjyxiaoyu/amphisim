"""Closed-loop interventions, always isolated from the default configuration."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
import hashlib
from amphisim.simulation.run import simulate
from .system_evidence import read, sha256, write, verify
from .platform_checks import ROOT as STUDIES

from .system_scope import model, make_model, WAVE

ROOT = STUDIES/'transfer-v1'
LAWS = ('hub','boundary','curve','joint','disk')
CASES = ('fine_wake','slow_wake','no_vortex','no_near','no_film','no_wake','NF','WS','S')
CURVES = ROOT/'R20/external-curves.json'


def arm_for(law):
    return dict(no_near="N",no_film="F",no_wake="W",NF="NF",WS="WS",S="S",disk="S").get(law,"")


def setup(seed,law):
    if law=='no_vortex':
        return make_model(Path.cwd(),WAVE,'W',.001,1,seed,delay=0.,overrides=dict(rotor_vortex=False))
    arm = arm_for(law)
    m = model(dict(arm=arm,seed=seed))
    b = m.wet_step
    if law=='fine_wake':
        g = b.water.grid
        fine = g.from_spacing(g.dx/2,g.half_cells*2,g.speed)
        b = replace(b,water=replace(b.water,grid=fine))
    elif law=='slow_wake':
        m = replace(m,clock=replace(m.clock,wake_stride=2))
    elif law in ('boundary','curve','joint'):
        from amphisim.propeller.release_study import ReleaseStudy
        curves = read(CURVES) if law!='boundary' else None
        b = replace(b,contact=ReleaseStudy(law!='curve',curves))
    elif law not in LAWS+CASES:
        raise ValueError(law)
    identity = law+str(m.model_digest)
    if law in ("curve","joint"):
        identity = sha256(CURVES)+identity
    return replace(m,wet_step=b,model_digest=hashlib.sha256(identity.encode()).hexdigest())


def job(item):
    seed,law = item
    dest = ROOT/('R21' if law in LAWS else 'R22')
    dest.mkdir(exist_ok=True)
    path = dest/f'{seed}-{law}.npz'
    record = path.with_suffix('.json')
    m = setup(seed,law)
    if record.exists():
        old = read(record)
        verify(old['sha'],sha256(path))
        if old['identity']!=m.model_digest and law not in ('curve','joint'):
            # The initial archive included the full batch hash for unrelated arms.
            group = read(ROOT/'R21/contact-candidates.json')['curve']
            arm = arm_for(law)
            parent = model(dict(arm=arm,seed=seed))
            verify(old['identity'],hashlib.sha256((group+law+str(parent.model_digest)).encode()).hexdigest())
        else:
            verify(old['identity'],m.model_digest)
        return path.name
    run = simulate(m)
    if run.status!='complete':
        raise ValueError(run.report.failure)
    h = run.history.arrays
    np.savez(path,**h)
    write(record,dict(seed=seed,law=law,identity=m.model_digest,sha=sha256(path),
                      config=m.configuration,dx=getattr(m.wet_step.water.grid,"dx",None),stride=m.clock.wake_stride,
                      acceptance=run.report.acceptance))
    return path.name


if __name__=='__main__':
    verify(read(CURVES.parent/'holdout.json')['candidate'],sha256(CURVES))
    jobs = [(seed,k) for seed in (15,17) for k in LAWS+CASES]
    (ROOT/'R21').mkdir(exist_ok=True)
    write(ROOT/'R21/contact-candidates.json',dict(jobs=jobs,version=1,curve=sha256(CURVES),
          controls='load_aware',dt=.001,band=.005,phases=[8,16],wake=['dx/2','stride=2']))
    with ProcessPoolExecutor(10) as pool:
        for result in pool.map(job,jobs):
            print(result,flush=True)
