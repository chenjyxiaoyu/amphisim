"""Offline evidence tables. Mission outcome never enters the range calculation."""
from collections import defaultdict
from pathlib import Path
import csv
import argparse

from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_control import read_json
from amphisim.validation.paired_trials import write
from amphisim.validation.shallow_matrix import write_csv, NOMINAL, grid
from amphisim.validation.shallow_closed import Pair, plan
from amphisim.validation.recovery_resolution import resolution


def records(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def ranges(path,stage):
    groups = defaultdict(dict)
    for r in records(path):
        p = (r["law"],float(r["depth"]),float(r["shallow"]))
        if p not in set(grid()):
            continue
        key = tuple(r.get(k,"1") for k in ("history","memory","rotor","channel","kind","window"))
        if p in groups[key]:
            raise ValueError(f"duplicated parameter {key} {p}")
        groups[key][p] = r
    for (history,memory,rotor,c,kind,w),group in groups.items():
        for metric in ("peak","impulse","abs_impulse","trapezoid"):
            data = {p:float(r[metric]) for p,r in group.items() if r[metric]}
            if not data:
                continue
            low,high = min(data.values()),max(data.values())
            yield dict(stage=stage,history=history,memory=memory,rotor=rotor,channel=c,part=kind,
                window=w,metric=metric,nominal=data.get(NOMINAL),valid=len(data),planned=27,
                lower=low,upper=high,argmin=[p for p,v in data.items() if v==low],
                argmax=[p for p,v in data.items() if v==high],source=str(path))


def report(root,batch):
    out = batch/"R07"
    reviewed = list(records(batch/"R05/closed-reviewed.csv"))
    selection = root/"R04-replay/selection-qualified.json"
    chosen = [tuple(x["parameters"]) for x in read_json(selection)["combinations"]]
    keys = {r["key"] for r in reviewed}
    if (len(keys)!=339 or len(reviewed)!=339 or len(set(chosen))!=26 or
            not set(chosen)<=set(grid()) or not {c.label for c in plan(chosen)}<=keys):
        raise ValueError("K or R05 keys differ")
    for r in reviewed:
        folder = root/"R05"/r["key"]
        rec = read_json(folder/"trial.json")
        if (rec["run_identity"]["selection"]!=sha256(selection)
                or Pair(**rec["case"]).label!=r["key"] or rec["native"]!=r["native"]
                or sha256(folder/"native.npz")!=r["native"]):
            raise ValueError(r["key"])
    write_csv(out/"mission_results.csv",reviewed)
    write_csv(out/"ranges.csv",[*ranges(root/"R03-final/fixed.csv","fixed"),
                                *ranges(root/"R04-replay/shaft.csv","free")])
    physics = list(records(batch/"R05/physics.csv"))
    write_csv(out/"physics_checks.csv",physics)
    write_csv(out/"model_domains.csv",[{k:r[k] for k in ("key","policy","fr_outside","near_outside",
              "rpm_clipped","current_limited","numerical_healthy")} for r in reviewed])
    coverage = [dict(stage="R06",**r) for r in records(batch/"R06/coverage.csv")]
    coverage.extend(dict(stage="R05",key=r["key"],available=True,healthy=r["numerical_healthy"],
                         crossing=r["crossing"],mission=r["passed"]) for r in reviewed)
    for stage,source,fields in (
            ("R03",batch/"R03/contact-windows.csv",("history","law","depth","shallow","memory")),
            ("R04",batch/"R04/shaft-audit.csv",("history","law","depth","shallow"))):
        seen = {tuple(r[k] for k in fields) for r in records(source)}
        coverage.extend(dict(stage=stage,key=k,available=True) for k in sorted(seen))
    with (batch/"R06/open/loads.csv").open() as stream:
        probes = {(r["key"],r["arm"]) for r in csv.DictReader(stream)}
    coverage.extend(dict(stage="R06-open",key=k,available=True) for k in sorted(probes))
    write_csv(out/"coverage.csv",coverage)
    gaps = {"contact":"R09 浅浸恢复与离水残余","drive":"R10 电机与母线可达性",
            "hull":"R11 排量与浮心","inflow":"R12 局部入流与叶片相位",
            "film":"R13 携水能量与入水冲击","wave":"R14 波浪和尾流相位",
            "observation":"R15 传感误差","system":"R16 整机预测"}
    write_csv(out/"evidence.csv",[dict(module=k,gap=v,measured="unknown",source="simulation",
              next_step="R08 统一复核",cases="seed15 nominal / seed17 joint") for k,v in gaps.items()])
    write_csv(out/"uncertainty.csv",list(records(root/"R03-final/factor-interactions.csv")))
    status = read_json(batch/"R06/refinement.json")
    tail = [r for r in physics if "exit-15-hub_curve" in r["key"] and "spectrum" in r["key"]
            and r["rotor"]=="M1" and r["channel"]=="T"]
    joint = [r for r in reviewed if r["drive"]=="joint"]
    if (len(tail)!=1 or float(tail[0]["dry_peak"])<=0 or not any(
            r["key"]==tail[0]["key"] and r["passed"]=="True" for r in reviewed)
            or not joint or any(r["passed"]!="False" or r["numerical_healthy"]!="True" for r in joint)):
        raise ValueError("mission/physics counterexamples changed")
    passed = sum(r["passed"]=="True" for r in reviewed)
    (out/"report.md").write_text(f"""# 浅浸复核阶段报告

闭环细化已核验 {status['verified']} / {status['planned']} 个追加档位。尚未完成全矩阵及交叉点判定。
已有 {status['critical']} 个临界事件组，{status['unresolved']} 个指标超调查线。各行包含不同窗口和分项，不能按独立试次解释。

历史闭环 {len(reviewed)} 个试次中，{passed} 个通过，{len(reviewed)-passed} 个失败。种子 15 桨心模型通过，M1 干侧混合推力峰值为 {float(tail[0]['dry_peak']):.6f} N。
种子 17 双降额共 {len(joint)} 个试次，求解健康且均未达任务标准。限流、控制限制和时程同现不能证明因果。

固定与自由轴速范围见 ranges.csv。该范围只描述所列假设，不代表置信区间。历史 H15 仅用于原时钟复核。
保留 hub_curve 默认与 disk_shallow 名义参数。静态理论表不能确定浅浸恢复曲线或实物可达性。
""")
    (out/"recommendations.md").write_text("""# 可选补测

1. 先在同一可稳定保持的转速下比较浸深 0.25R、0.5R、0.75R 的推力与阻矩，优先核对线性和平方恢复差异。0.5R 不能单独区分平滑与线性。
2. 再在相同转速与姿态下比较出水和再浸，记录实际轴速、同步净空与推力阻矩，检查干侧残余。优先复查种子 15 尾段和种子 17 再浸。
3. 每点独立重复至少三次，报告离散度与仪器不确定度。差异落在测量不确定度内时保留未分辨。120 rpm 可作为低速候选，1500 和 5000 rpm 仅作仿真压力输入，均未验证硬件可达。
""")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch",type=Path)
    args = parser.parse_args()
    root = Path("runs/shallow-recovery")
    resolution(root,args.batch/"R06")
    report(root,args.batch)
