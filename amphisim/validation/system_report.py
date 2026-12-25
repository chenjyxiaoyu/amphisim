"""Publish scopes only from archived pair data and verified upstream evidence."""
import csv

from .contact_baseline import sha256
from .controller_scope import report, LOCK
from .paired_trials import write
from .platform_checks import save, ROOT
from .system_scope import OUT, SOURCE
from .system_evidence import verify, read, checked_start
from .shallow_inputs import source_identity
from .system_replay import compare
from .system_refinement import report as refinement


def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def negative_controls(pairs):
    from copy import deepcopy
    case = read(OUT/'trim-VG/trial.json')
    checked_start(case)
    rejected = []
    for key in ('phase','gain','plant','sensor','missing_failure'):
        candidate = deepcopy(case)
        if key=='phase':
            candidate['config']['environment']['water_surface']['components']['phase_rad'][0] += .1
        elif key=='gain':
            candidate['config']['controller']['speed_feedback'] = .35
        elif key=='plant':
            candidate['job']['arm'] = 'G'
        elif key=='sensor':
            candidate['config']['scenario']['observation_mode'] = 'ideal'
        try:
            if key=='missing_failure':
                failures = [r['name'] for r in pairs if r['mission']=='failed']
                if not failures:
                    raise RuntimeError('no failure available for deletion test')
                check_pairs([r for r in pairs if r['name']!=failures[0]])
            else:
                checked_start(candidate)
        except ValueError:
            rejected.append(key)
        else:
            raise RuntimeError('invalid pair accepted: '+key)
    write(OUT/'negative-controls.json',rejected)


def check_pairs(pairs):
    names = read(LOCK)['controls']
    verify([k for n in names for k in (n,'feedback-'+n)],[r['name'] for r in pairs])
    failures = read(OUT/'failures.json')
    for row in pairs:
        if row['mission']=='failed':
            verify(failures[row['name']]['sha'],row['sha'])


def publish():
    compare()
    refinement()
    report()
    trace = read(OUT/'replay.json')
    coverage = ROOT/'followup/acceptance/final/R06/coverage.csv'
    with coverage.open() as f:
        old = {row['key']:row for row in csv.DictReader(f)}
    save(OUT/'prior-refinement.csv',[dict(name=k,**old[v]) for k,v in trace['matches'].items()])
    system = rows('system-coverage.csv')
    design = read(OUT/'system-plan.json')['jobs']
    standards = [r for r in system if 'contact' in design.get(r['name'],{})]
    checks = rows('refinement.csv')
    upstream = read(SOURCE/'manifest.json')
    for path,digest in upstream['outputs'].items():
        verify(digest,sha256(SOURCE/path))
    notes = [
        '# 整机适用范围',
        f"R09–R15 来源 platform-v2，版本 {upstream['revision']}。逐项依据见 docs/platform-validation.md，原始摘要见 ../platform-v2/summary.json。",
        'R09 干侧记忆与几何分开。R10 只约束已采样驱动。R11 惯量重分配未定。R12 低速叶相敏感，诱导流未知。R13 携水动量未知。R14 波面复核限固定激励。R15 传感误差未标定。',
        f"标准场景双配置 {len(standards)} 次，PID {sum(r['controller']=='pid' for r in standards)} 次，纯空气 {sum(r['contact_active']=='False' for r in standards)} 次。全部为自由运动。无闭环规定输入另见 R12、R13、R14。",
        f"共 {len(system)} 次，能量通过 {sum(r['energy']=='passed' for r in system)} 次，任务通过 {sum(r['mission']=='passed' for r in system)} 次。",
        'system-coverage.csv 给出世界系合力、质心矩、有效惯量角方程的最大绝对残差。first_s 记录各项首次异常与干侧记忆。膜惯量交换单列。',
        'common 固定机体、轴速、占空比和母线初值，trim 独立配平。空后缀为种子 17 桨心名义，S 为桨盘候选。所有差值仅限本组输入。两个初态协议重复的样本不得用于推断概率。',
        'interactions.csv 给出联合减左减右加基准。按全程单桨有符号最大值及四桨合计左端冲量统计。各行范围仅为四点包络。',
        'prior-refinement.csv 关联重放一致的既有调查。refinement.csv 中比值大于 1 标未分辨。仅给出条件化差值，禁止将未细化的交互方向用于选型。',
    ]
    for r in checks:
        flags = [k for k in ('T_peak','Q_peak','T_impulse','Q_impulse')
                 if float(r[k+'_ratio_to_limit'])>1]
        if float(r['final_position_m'])>.005:
            flags.append('末位置')
        if float(r['tilt_deg'])>.5:
            flags.append('倾角')
        status = '、'.join(flags) if flags else '无'
        notes.append(f"- {r['coarse']} → {r['fine']}，T 峰值差与调查线之比 {float(r['T_peak_ratio_to_limit']):.3g}，超线项 {status}，任务变化 {r['mission_change']}。")
    (OUT/'system-evidence.md').write_text('\n\n'.join(notes)+'\n')
    (OUT/'unresolved.md').write_text("""# 未决与禁止外推

- R06 临界事件及超线项按量保留。未单独细化的组合、反向效应、盘点相位和新控制轨迹均无收敛保证。
- 静态表不能确认真实再浸峰值、诱导流、携水质量通量或砰击。优先补测同步 T/Q、浸深、轴速和相位。
- 需要电压、电流、轴速阶跃及传感器时间戳区分反查误差、能力与延时。禁止将任务通过率作为环境精度。
""")
    pairs = rows('controller-pairs.csv')
    check_pairs(pairs)
    negative_controls(pairs)
    stats = {r['name']:r for r in rows('tracking-diagnostics.csv') if r['window']=='last_second'}
    lines = ['# 控制器条件化适用范围','',
             '仅比较受限观测 load_aware 轴速反馈 0.7 与 0.35。PID 只在原场景回归。空恢复时间表示未证实恢复。',
             '', '|试次|反馈|任务|末高度误差 mm|末秒目标减实际推力均值 N|积分触顶帧|实际限流帧|',
             '|---|---|---|---:|---:|---:|---:|']
    for r in pairs:
        s = stats[r['name']]
        lines.append(f"|{r['name']}|{r['gain']}|{r['mission']}|{1000*float(s['final_z_error_m']):.2f}|"
                     f"{float(s['gap_mean_N']):.3f}|{s['integral_limit_frames']}|{s['current_limit_frames']}|")
    lines.extend(['','R10 与 R15 只锚定 trim-VG 原控制。五个稳态空气样本不足以证明动态能力。湿干开关与盘点差异不直接证明误报。积分触顶只说明受限。仅反馈增益干预支持同一对象内的条件化控制差异。保留原默认。'])
    (OUT/'controller-scope.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'manifest.json',dict(lock=sha256(LOCK),source=source_identity(),files={
        str(p.relative_to(OUT)):sha256(p) for p in sorted(OUT.rglob('*'))
        if p.is_file() and p.name!='manifest.json'}))


if __name__=='__main__':
    publish()
