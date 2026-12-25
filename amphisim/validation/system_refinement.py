"""R06 independent axes for R09 seed 17 high-peak near-water ablation."""
import numpy as np

from .system_scope import OUT, batch
from .system_evidence import history, metrics
from .paired_trials import write
from .platform_checks import save


def levels():
    return {key:dict(arm='N',dt=dt,scale=scale) for key,dt,scale in
            [('N500',.0005,1),('N250',.00025,1),('N192',.001,2),('N768',.001,4)]}


def report():
    rows = []
    for axis,names in [('dt',['trim-N','N500','N250']),('disk',['trim-N','N192','N768'])]:
        last = None
        for name in names:
            info,h = history(name)
            values = metrics(h)
            mission = info['acceptance']['evaluation']['mission']['status']
            if last:
                old,m,previous = last
                row = dict(axis=axis,coarse=old,fine=name,mission_change=m!=mission,
                           final_position_m=np.linalg.norm(h['position_world_m'][-1]-previous['position_world_m'][-1]),
                           tilt_deg=abs(values['tilt_deg']-metrics(previous)['tilt_deg']))
                for k,floor in [('T',1e-4),('Q',1e-6)]:
                    for stat,tol in [('peak',.05),('impulse',.02)]:
                        def extract(data):
                            return abs(data[k]).max(0) if stat=='peak' else np.diff(data['t'])@data[k][:-1]
                        fine = extract(h)
                        row[k+'_'+stat+'_ratio_to_limit'] = max(abs(fine-extract(previous))/np.maximum(floor,tol*abs(fine)))
                rows.append(row)
            last = name,mission,h
    save(OUT/'refinement.csv',rows)


if __name__=='__main__':
    write(OUT/'refine-plan.json',levels())
    batch(levels())
