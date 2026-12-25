"""R06 independent axes for R09 seed 17 high-peak near-water ablation."""
import numpy as np

from .system_scope import OUT, batch
from .system_evidence import history, metrics, checked_start, verify, read
from .paired_trials import write
from .platform_checks import save


def levels():
    return {key:dict(arm='N',dt=dt,scale=scale) for key,dt,scale in
            [('N500',.0005,1),('N250',.00025,1),('N192',.001,2),('N768',.001,4)]}


def extra_levels():
    result = {}
    for arm in ('NF','W','WS','DA','JQ','S'):
        for key,job in levels().items():
            if key in ('N500','N192') or arm in ('NF','W'):
                result[arm+key[1:]] = dict(job,arm=arm)
    return result


def extra():
    write(OUT/'refine-extra.json',extra_levels())
    batch(extra_levels())


def escalation():
    return {'DA250':dict(arm='DA',dt=.00025,scale=1),
            'DA768':dict(arm='DA',dt=.001,scale=4),
            'DAcross':dict(arm='DA',dt=.00025,scale=4)}


def escalate():
    write(OUT/'refine-escalation.json',escalation())
    batch(escalation())


def report():
    verify(read(OUT/'refine-escalation.json'),escalation())
    verify(read(OUT/'refine-plan.json'),levels())
    verify(read(OUT/'refine-extra.json'),extra_levels())
    rows = []
    for arm in ('N','NF','W','WS','DA','JQ','S'):
        for axis,suffixes in [('dt',['500','250']),('disk',['192','768'])]:
            names = ['trim-'+arm]+[arm+s for s in suffixes if arm+s in (levels() | extra_levels() | escalation())]
            rows.extend(comparisons(axis,names))
    rows.extend(comparisons('cross-disk',['DA250','DAcross']))
    rows.extend(comparisons('cross-dt',['DA768','DAcross']))
    save(OUT/'refinement.csv',rows)


def divergence(coarse, fine):
    stride = (len(fine['t'])-1)//(len(coarse['t'])-1)
    np.testing.assert_allclose(coarse['t'],fine['t'][::stride],atol=1e-12,rtol=0)
    first = {}
    for field,limit in [('rpm',1.),('force_world_N',.01),('torque_body_Nm',.001),
                        ('omega_body_radps',.01),('position_world_m',.005)]:
        delta = np.linalg.norm(fine[field][::stride]-coarse[field],axis=1)
        hits = np.flatnonzero(delta>limit)
        first[field+'_first_s'] = coarse['t'][hits[0]] if len(hits) else None
    return first


def loads(data,key):
    return abs(data[key]).max(0), np.diff(data['t'])@data[key][:-1]


def comparisons(axis,names):
    rows = []
    old = names[0]
    record,previous = history(old)
    for name in names[1:]:
        info,h = history(name)
        expected = (levels() | extra_levels() | escalation())[name]
        verify(info['job'],expected)
        model = checked_start(info)
        verify(model.wet_step.grid.offset_B.shape[1],48*expected['scale']**2)
        verify(model.clock.dt_s,expected['dt'])
        before = record['acceptance']
        after = info['acceptance']
        row = dict(axis=axis,coarse=old,fine=name,
                   mission_change=before['evaluation']['mission']['status']!=after['evaluation']['mission']['status'],
                   coarse_hold=before['checks']['stable_final_second'],fine_hold=after['checks']['stable_final_second'],
                   final_position_m=np.linalg.norm(h['position_world_m'][-1]-previous['position_world_m'][-1]),
                   tilt_deg=abs(metrics(h)['tilt_deg']-metrics(previous)['tilt_deg']),
                   **divergence(previous,h))
        for k,floor in [('T',1e-4),('Q',1e-6)]:
            for (stat,tol),coarse,fine in zip([('peak',.05),('impulse',.02)],loads(previous,k),loads(h,k),strict=True):
                row[k+'_'+stat+'_ratio_to_limit'] = max(abs(fine-coarse)/np.maximum(floor,tol*abs(fine)))
        rows.append(row)
        old,record,previous = name,info,h
    return rows


if __name__=='__main__':
    write(OUT/'refine-plan.json',levels())
    batch(levels())
