"""Verify provenance and close the partitions independently of extraction."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .external_audit import OUT, PAPER, validate



def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(path, algorithm='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f,algorithm).hexdigest()


def provenance():
    for line in (PAPER/'SHA256SUMS').read_text().splitlines():
        expected,name = line.split(maxsplit=1)
        if digest(PAPER/name)!=expected:
            raise ValueError(name)
    sources = rows(PAPER/'sources.csv')
    for row in sources:
        path = PAPER/row['file']
        if digest(path)!=row['sha256'] or path.stat().st_size!=int(row['bytes']):
            raise ValueError(path)
        if row['dataverse_md5'] and digest(path,'md5')!=row['dataverse_md5']:
            raise ValueError(path)
    return sources


def check_partition(trials):
    seen = set()
    content = set()
    for row in trials:
        key = tuple(row[k] for k in 'rotor trial speed level direction'.split())
        expected = 'source_check' if key[0]=='2' else (
            'reserve_speed' if round(float(key[2])) in (60,140) else 'development')
        if key in seen or row['sha256'] in content or expected!=row['split']:
            raise ValueError(key)
        seen.add(key)
        content.add(row["sha256"])
    if len(seen)!=500 or len({r['sha256'] for r in trials})!=500:
        raise ValueError('missing trial or duplicate content')


def check_figures(partitions):
    names = {'fig2_train','fig3_fast','fig3_slow','fig3_low','fig3_high'}
    if set(partitions)!=names or set(partitions.values())!={'source_check'}:
        raise ValueError('same-source figure leakage')


def report():
    sources = provenance()
    if len(rows(OUT/'quarantine.csv'))!=5710:
        raise ValueError('Rotor 4 and 4a quarantine changed')
    trials = rows(OUT/'trial-audit.csv')
    check_partition(trials)
    if digest(OUT/'contact-depth.csv')!=digest(PAPER/'preview/contact-depth.csv'):
        raise ValueError('depth')
    exclusions = []
    for r,p in zip(trials,rows(PAPER/'preview/trial-index.csv'),strict=True):
        if any(r[k]!=p[v] for k,v in zip('rotor trial level direction first last count split'.split(),
                'rotor trial level_raw direction clock_first clock_last clock_rows split'.split(),strict=True)) or float(r['speed'])!=float(p['speed_mm_s']):
            raise ValueError(r)
        with np.load(OUT/f"{r['rotor']}-{r['first']}.npz") as chunk:
            a,b = chunk['clock']
            raw = chunk['raw']
            if hashlib.sha256(raw[:,1:].tobytes()).hexdigest()!=r['sha256']:
                raise ValueError('chunk')
            s = raw[a:b+1]
            if np.any(abs(np.diff(s[:,1])-.0025)>.000100001) or not np.array_equal(chunk['z_R'],2*s[:,2]):
                raise ValueError('clock or depth')
            validate(s[0,2],chunk['z_R'][0],np.median(s[:,3]),int(r['rotor']))
            validate(s[0,2],chunk['z_R'][0],np.median(s[:,5]),int(r['rotor']))
            if not np.all(np.diff(raw[:,0])==1) or not np.isfinite(raw).all():
                raise ValueError('missing or invalid record')
            mask = chunk['candidate']
            velocity = float(r['speed_actual'])
            nominal = float(r['speed'])*(1 if r['direction']=='WA' else -1)
            expected = ((chunk['z_R'] > -1.5)&(chunk['z_R'] < 2.5)&(s[:,1]>.075)
                        &(abs(s[:,3])>.1*abs(np.median(s[:,3])))&(abs(velocity/nominal-1)<.08))
            if not np.array_equal(mask,expected) or mask.sum()!=int(r['candidate_rows']):
                raise ValueError('candidate count')
            r['reason'] = 'speed_deviation' if not mask.any() else r['split']
            r['head_excluded'] = a
            r['tail_excluded'] = len(raw)-b-1
            r['trend_rows'] = int(mask.sum()) if r['split']=='development' else 0
            r['range_verified'] = False
            r['moving_segments'] = int(np.count_nonzero(mask & ~np.r_[False,mask[:-1]]))
            r['fit_rows'] = 0
            r['rpm_start_s'] = s[np.flatnonzero(abs(s[:,3])>abs(float(r['rpm']))*.1)[0],1]
            # Residual against constant-speed motion, independent of load values.
            z = chunk['z_R']
            interior = (z > -1.5)&(z < 2.5)
            r['motion_drift_R'] = np.ptp(z[interior]-s[interior,1]*float(r['speed_actual'])/(64 if r['rotor']=='2' else 76))
            if not mask.any():
                exclusions.append(r['first'])
    with (OUT/'partitions.csv').open('w') as stream:
        w = csv.DictWriter(stream,fieldnames=list(trials[0]))
        w.writeheader()
        w.writerows(trials)
    volts = np.loadtxt(PAPER/'data/voltage-rpm.csv',delimiter=',',skiprows=1,usecols=(3,4,5,6))
    figures = rows(Path('data/measurements/figure_samples.csv'))
    info = {}
    for name in sorted({r['CaseId'] for r in figures}):
        group = [r for r in figures if r['CaseId']==name]
        info[name] = {k:[len(x),min(x),max(x)] if x else None for k in list(group[0])[1:]
                      for x in [[float(r[k]) for r in group if np.isfinite(float(r[k]))]]}
    counts = {}
    for split in sorted({r['split'] for r in trials}):
        group = [r for r in trials if r['split']==split]
        counts[split] = dict(trials=len(group),clock=sum(int(r['count']) for r in group),
                             moving=sum(int(r['candidate_rows']) for r in group),
                             trend=sum(r['trend_rows'] for r in group),fit=0)
    data = dict(sources=sources,figures=info,counts=counts,speed_excluded_first=exclusions,
                derived={name:'source_check' for name in info},
                overlap=['P01','D01 contact depths','D01 aggregate priors'],
                external_table='BEMT 7x4.5 theoretical only',
                voltage_ratios=(volts[1:]/volts[:-1]).mean(axis=1).tolist())
    check_figures(data['derived'])
    (OUT/'sources.json').write_text(json.dumps(data,indent=2))
    print(counts,data['voltage_ratios'])
    (OUT/'signal-conventions.md').write_text("""D01 V1 与 P01 短等待双向 0.075 s。SS 另卷 WA 1.075 s、AW 0.15 s。
raw 列依次为原行、秒、z/D、有符号 rpm、升力 N、测量轴矩 Nm。clock 为两端含的零基索引。
水上正，z/R=2z/D。WA 上升，AW 下降。Rotor 2 转速中位数负，5 正。原码 53 无百分比映射。
motion_drift_R 为平台内段相对恒速趋势的残差极差。drift 记录相邻 z/R 最大跳变。候选限于连续时钟内起转后、平台内段、速度偏差不超过 8%、轴速超过中值幅值一成。
该筛查为工程假设。缺传感器量程、反力矩符号、惯量和偏置标定，仅可比较测量通道趋势，定量拟合准入为零。
载荷与转速低通 20/10 Hz。Rotor 2 仅复核来源。Rotor 5 预留只查完整性。P01 汇总与接触深度先验均与原试次重叠。
fig2_train 和四组 fig3 均按 P01 出水数字化同源处理，方向依图意，无法逐次对应。坐标 z/R，转速幅值，通道计数和范围见 sources.json。
P02 与 near_water_bai_v1 同源。P04 为异机实测。P03 为 CFD。本桨静态 T/Q 为理论值，过渡参数仍属假设。
""")


if __name__=='__main__':
    report()
