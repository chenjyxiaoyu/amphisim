"""R26. Conditional evidence only. Freeze baseline identities separately from outcomes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .integrated_signs import EXTRA
import numpy as np
from dataclasses import asdict
from amphisim.simulation.step import Workspace,step

from .integrated_jobs import (OUT,ROOT,NEW,PAIRS,matching,lock,read,verify,sha256,write,
                              plan,start,external,FACTORS)
from .integrated_audit import record,ledger,refine
from .system_scope import interaction
from .system_evidence import metrics
from .resolution_audit import compare
from .integrated_audit import native as local_native
from .system_evidence import checked_start
from .system_report import check_pairs
from .resolution_audit import table,save,DEST,native


PLAN = ROOT/'system-plan-v2.json'
FROZEN = ROOT/'frozen-environment-v2.json'
METRICS = ('final_z_m','tilt_deg','peak_N','peak_Nm','impulse_Ns','impulse_Nms','source_J')
SCOPE = {
    'static':('original','BEMT air/water static T,Q','theory within lookup domain'),
    'R20':('external_rotor','D01/P01','trend only; no transfer of calibration'),
    'R21':('assumption','hub_curve / disk_shallow','contact sensitivity only; no external curve'),
    'R22':('analogy','P02 near water, flow and wake','ablation only; no universal gain'),
    'R23':('analogy','P08/P09 film and impact','conditional exchange; no added impulse'),
    'R24':('assumption','P04-P06 drive','offline dynamics only; no extra lag'),
    'R25':('analogy','P07 rates','stress only; do not mix clocks'),
    'hardware':('unmeasured','own rotor, drive, IMU, impact','no independent errors'),
}


def sources():
    for n in ('transfer-v1','drive-clocks-v1'):
        for file,digest in read(OUT.parent/n/'manifest.json')['inputs'].items():
            verify(digest,sha256(Path(file)))
    for source in read(DEST.parent/'R18/sources.json')['sources']:
        verify(source['sha256'],sha256(Path('../paper')/source['file']))
    transfer = OUT.parent/'transfer-v1'
    drive = OUT.parent/'drive-clocks-v1'
    verify(read(transfer/'R20/holdout.json')['candidate'],sha256(transfer/'R20/external-curves.json'))
    verify(500,len(table(DEST.parent/'R18/partitions.csv')))
    verify(88,len(table(transfer/'R22/near-domain.csv')))
    verify(40,len(table(drive/'R24/inverse-gap.csv')))
    verify(30,len(table(drive/'R25/timeouts.csv')))
    verify(70,len(table(DEST/'first-difference.csv')))
    return {k:dict(category=a,source=b,permitted=c) for k,(a,b,c) in SCOPE.items()}


def forced():
    files = read(ROOT/'forced.json')
    rows = []
    for arm in ['base']+FACTORS+['NS']:
        path = ROOT/f'forced-{arm}.npy'
        verify(files[path.name],sha256(path))
        y = np.load(path)
        if y.shape!=(10001,18) or not np.isfinite(y).all():
            raise ValueError(path)
        if arm=='base':
            ref = y
        rows.append(dict(arm=arm,peak_N=y[:,:4].max(),peak_Nm=y[:,4:8].max(),
                    **{k:abs(y[:,a:b]-ref[:,a:b]).max() for k,a,b in
                       [('dT_N',0,4),('dQ_Nm',4,8),('drpm',8,12),('dF_N',12,15),('dM_Nm',15,18)]}))
    save(ROOT/'same-command.csv',rows)


def four(rows,group,names,records=None):
    if records is None:
        records = [read(record(n)) for n in names]
    for info in records[1:]:
        matching(records[0],info,group.startswith('common'))
    for key in METRICS:
        values = [rows[n][key] for n in names]
        a,b,c,d = values
        yield dict(group=group,metric=key,base=a,left=b,right=c,joint=d,interaction=interaction(values),
                   low=min(values),high=max(values),sign_change=(b-a)*(d-c)<0 or (c-a)*(d-b)<0,
                   mission_flip=len({rows[n]['mission'] for n in names})>1,sources='|'.join(names))


def contrasts(rows):
    for prefix in ('common-','trim-'):
        for a,b in PAIRS+[('N','S')]:
            names = [prefix+x for x in ('',a,b,a+b)]
            if a+b=='NS':
                names[-1]='NS'
            yield from four(rows,prefix+a+b,names)


def equivalent_start(arm,suffix):
    # Deterministic continuation is shared only after both the initial output
    # and complete committed next state coincide.
    job = dict(arm=arm,dt=.0005 if suffix=='500' else .001,scale=2 if suffix=='192' else 1)
    outputs = []
    for common in (False,True):
        m,s,_ = start(dict(job,common=common))
        v,nxt = step(m,s,None,Workspace(),advance=True)
        outputs.append([m.model_digest,asdict(nxt),v.duty,v.propeller.T_N,v.propeller.Q_Nm,
                        v.loads.force_W,v.loads.moment_B,v.electrical.bus.pack_A,s.shaft_speed_radps,asdict(s.body)])
    verify(*outputs)
    return asdict(s)


def corner(arm,suffix):
    name = arm+suffix
    if arm in ('','V','G','VG'):
        name = 'trim-'+arm+'_'+suffix
        path = DEST/name/'trial.json'
        item = read(path)['identity']
    else:
        path = record(name)
        item = read(path)
    if name in EXTRA or name in NEW:
        acceptance,h = local_native(name)
    else:
        acceptance,h = native(name)
        with np.load(path.with_name('history.npz')) as src:
            h['Ibat'] = src['Ibat']
    voltage = start(dict(arm=arm))[0].powertrain.battery.open_circuit_voltage_V
    value = dict(metrics(h),mission=acceptance['passed'],
                 source_J=(np.diff(h['t'])*h['Ibat'][:-1]*voltage).sum())
    return name,item,value


def recheck(effects):
    comparisons = []
    for suffix in ('500','192'):
        values,meta = {},{}
        for arm in ['',*FACTORS,*[a+b for a,b in PAIRS],'NS']:
            name,item,value = corner(arm,suffix)
            values[name] = value
            meta[arm] = name,dict(item,initial=equivalent_start(arm,suffix))
        for a,b in PAIRS+[('N','S')]:
            names,records = zip(*(meta[k] for k in ('',a,b,a+b)))
            for prefix in ('common-','trim-'):
                for r in four(values,prefix+a+b,names,records):
                    base = next(x for x in effects if (x['group'],x['metric'])==(r['group'],r['metric']))
                    comparisons.append(dict(r,axis=suffix,reversal_changed=base['sign_change']!=r['sign_change'],
                        interaction_sign_changed=r['interaction']*base['interaction']<0))
    save(ROOT/'sign-check.csv',comparisons)
    checks = [compare('trim-'+name[0],name,local_native) for name in EXTRA]
    for idx,label in enumerate(('state','events','loads','windows')):
        data = [x for group in checks for x in ([group[0]] if idx==0 else group[idx])]
        save(ROOT/('sign-'+label+'.csv'),data)
    return comparisons


def pair_models(rows):
    pairs = [(n,n.replace('hub_curve','disk_shallow')) for n in rows if n.endswith('-hub_curve')]
    verify(16,len(pairs))
    for a,b in pairs+[('seed15','S15'),('trim-','trim-S')]:
        matching(read(record(a)),read(record(b)),True)
        yield dict(a=a,b=b,independent_trim=True,common_external=True,
                   controller=rows[a]['controller'],active=rows[a]['contact_seen'],active_b=rows[b]['contact_seen'],
                   **{k:rows[b][k]-rows[a][k] for k in METRICS})


def freeze_item(name):
    path = record(name)
    info = read(path)
    m = checked_start(info)
    cfg = m.manifest()
    return dict(job=info['job'],record=str(path),record_sha=sha256(path),raw_sha=info['sha'],
                clock=info['clock'],model=m.model_digest,initial=info['initial'],
                sides=cfg['propulsion_sides'],environment=cfg['environment'],
                reference=cfg['scenario']['reference'],observations=cfg['observations'],
                controller=cfg['controller'],contact=cfg['contact_model'],grade='simulation_only')


def reopen(name):
    frozen = read(FROZEN)
    verify(frozen['plan'],sha256(PLAN))
    for file,digest in frozen['results'].items():
        verify(digest,sha256(ROOT/file))
    item = frozen['cases'][name]
    verify(item,freeze_item(name))
    verify(item['raw_sha'],sha256(record(name).with_name('history.npz')))
    return start(item['job'])


def publish():
    design = read(PLAN)
    if FROZEN.exists():
        FROZEN.replace(ROOT/'prior-freeze.bak')
    verify(design['inputs'],lock())
    verify(design['archive'],plan()|{'bias':dict(arm='',bias=.001)})
    verify(design['new'],NEW)
    verify(read(ROOT/'sign-plan.json')['extra'],EXTRA)
    provenance = sources()
    forced()
    verify(read(ROOT/'restart.json')['sha'],sha256(ROOT/'NS/history.npz'))
    controls = table(OUT/'controller-pairs.csv')
    check_pairs(controls)
    verify(16,len(controls))
    names = list(design['archive'])+[r['name'] for r in controls if r['name'].startswith('feedback-')]+list(NEW)+list(EXTRA)
    for name,job in design['archive'].items():
        verify(job,read(record(name))['job'])
    with ProcessPoolExecutor(4) as pool:
        rows = dict(zip(names,pool.map(ledger,names),strict=True))
    for r in controls:
        verify([r['sha'],r['mission']],[rows[r['name']]['sha'],rows[r['name']]['mission']])
    verify(96,len(rows))
    save(ROOT/'physical-ranges.csv',list(rows.values()))
    failures = {k:dict(mission=r['mission'],first=read(record(k))['acceptance'].get('first_failure'),ledger_first=r['first_s'],record=str(record(k)),sha=r['sha'])
                for k,r in rows.items() if r['mission']!='passed' or not r['eligible']}
    write(ROOT/'failures.json',failures)
    if not all(r['eligible'] for r in rows.values()):
        raise ValueError('isolated ledger failure; publication blocked')
    save(ROOT/'paired-models.csv',list(pair_models(rows)))
    effects = list(contrasts(rows))
    save(ROOT/'interactions.csv',effects)
    signs = recheck(effects)
    levels,events,loads,windows = refine()
    old = read(DEST/'summary.json')
    summary = dict(previous=old,event_unresolved=sum(not x['resolved'] for x in events),
                   load_over=sum(not x['stable'] for x in loads),window_over=sum(not x['stable'] for x in windows),
                   state_over=sum(not (x['position_ok'] and x['tilt_ok']) for x in levels),
                   flips=[x for x in levels if x['mission_flip']],reversals=[x for x in effects if x['sign_change']])
    write(ROOT/'resolution.json',summary)
    rerun = {n:dict(record=str(record(n)),job=read(record(n))['job'],sha=r['sha'],
                    reason='failed' if n in failures else 'reference',dry_first=r['first_s'])
             for n,r in rows.items()}
    write(ROOT/'rerun.json',rerun)
    changed = sorted({x['group']+'/'+x['metric'] for x in signs if x['interaction_sign_changed']})
    text = ['# R26 限域冻结','',
        f"{len(rows)} 条归档记录，任务失败 {len(failures)} 条。失败保留于 failures.json。",
        f"新增 8 对中状态超线 {summary['state_over']}，任务翻转 {len(summary['flips'])}。",
        f"事件未分辨 {summary['event_unresolved']}/128，全程载荷超线 {summary['load_over']}/128，局部超线 {summary['window_over']}/{len(windows)}。",
        '交互差变号，禁止推断效应方向。涉及 '+', '.join(changed),
        '四角两档见 sign-check.csv。共同初值组复用前检查首帧物理量和全部下一步状态相等。',
        '各单因素首差、临界事件及峰值见 sign-state、sign-events、sign-loads、sign-windows 表。域外记录只作压力试验。',
        '逐项见 state、events、loads、windows 表。历史 R19 逐项见 ../../external-resolution-v1/R19/。',
        '未细化的键仅报告原生值。交互差和变号须结合各角分辨率使用，不能作为概率或硬件误差。',
        '离水记忆、近水修正、携水排出功、驱动参数与实际观测时钟仍未标定。限制见冻结表 sources。']
    (ROOT/'unresolved.md').write_text('\n'.join(text)+'\n')
    selected = read(OUT/'system-plan.json')['controls']+['NS','S15']
    write(FROZEN,dict(version=2,plan=sha256(PLAN),scope='restricted baseline; diagnostic arms only',
        sources=provenance,cases={n:freeze_item(n) for n in selected},default_change=False,
        results={p.name:sha256(p) for p in ROOT.iterdir() if p.is_file() and p!=FROZEN and p.suffix in ('.csv','.json','.md')}))
    for name in selected:
        reopen(name)


if __name__=='__main__':
    publish()
