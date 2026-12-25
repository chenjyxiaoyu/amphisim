"""Matched four-corner rechecks. Never cross initialization or clock strata."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from .integrated_jobs import ROOT,AXES,write,run,read,verify

EXTRA = {arm+k:dict(arm=arm,dt=dt,scale=scale)
         for arm in 'JQDAF' for k,(dt,scale) in AXES.items() if k in ('500','192')}


if __name__=='__main__':
    path = ROOT/'sign-plan.json'
    design = dict(extra=EXTRA,scope='independent trim only, 500us and 192 points',
                  trigger='four-corner sign changes, reversal retained if any axis disagrees',
                  limits='R19; no inference to untested finer grids',budget_GiB=2)
    if path.exists():
        verify(design,read(path))
    else:
        write(path,design)
    with ProcessPoolExecutor(10) as pool:
        for name in pool.map(partial(run,output=ROOT),EXTRA.items()):
            print(name,flush=True)
