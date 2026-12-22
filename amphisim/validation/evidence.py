"""Compile quantity-specific numerical, external-curve, and missing physical evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from amphisim.calibration.fit_exit import external_check


def evidence(baseline, convergence, sensitivity, rebuilt, output):
    output.mkdir(parents=True,exist_ok=False)
    inputs = baseline/"inputs"
    quantities = []
    sources = {}
    def read(path):
        data = path.read_bytes()
        sources[str(path)] = sha256(data).hexdigest()
        return json.loads(data)
    def record(level,quantity,status,source,**extra):
        quantities.append(dict(level=level,quantity=quantity,status=status,source=source,**extra))
    theory = inputs/"configs/calibrations/static_reference_v1.json"
    source_sha = sha256(theory.read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[2]
    for level,quantity,files in (
        ("L1","浸没体积",("test_displacement.py",)), ("L1","桨盘干湿边界",("test_disk.py",)),
        ("L2","解析波面导数",("test_component_waves.py",)), ("L2","刚体各点速度",("test_kinematics.py",)),
        ("L3","固定表正反查",("test_static_map.py",)), ("L3","四路共享母线",("test_motor_bus.py",)),
        ("L3","轴动量平衡",("test_shaft.py",)),
        ("L4","规定运动的入出水状态与载荷",("test_prescribed_crossing.py",))):
        for name in files:
            command = [sys.executable,"-m","unittest","discover","-s","tests","-p",name,"-v"]
            if not (root/"tests"/name).is_file():
                raise FileNotFoundError(name)
            result = subprocess.run(command,cwd=root,text=True,capture_output=True)
            count = sum(line.endswith(" ... ok") for line in result.stderr.splitlines())
            record(level,quantity,"通过" if result.returncode==0 and count else "失败",name,
                   successful_tests=count,result=result.stderr)
    cases = read(baseline/"baseline.json")["cases"]
    for case in cases:
        record("L4",case["case"],"通过" if case["passed"] else "失败","49",
               checks=case["checks"],reason=case["first_failure"])
    convergence_results = read(convergence/"convergence.json")
    for axis,item in convergence_results.items():
        last = item["comparisons"][-1]
        if last.get("status") == "incomplete":
            record("L4",axis,"缺证据","50",reason="incomplete_run")
            continue
        for key in ("position","tilt","unpaired_events"):
            record("L4",axis+"."+key,"失败" if key in item["unresolved"] else "通过","50")
        for name in ("peaks","impulses"):
            for key,delta in last[name].items():
                record("L4",axis+"."+name+"."+key,"缺证据" if delta is None else
                       "失败" if name+"."+key in item["unresolved"] else "通过","50",delta=delta)
        for pair in last["paired"]:
            record("L4",axis+"."+str(pair["key"]),"通过" if abs(pair["difference_s"])<=.002 else "失败",
                   "50",difference_s=pair["difference_s"])
    sens = read(sensitivity/"sensitivity.json")
    record("L4","单因素试验覆盖","通过" if len(sens["trials"])==60 else "缺证据","56",
           count=len(sens["trials"]),ranking=sens["ranking"],
           verdict_flips=[k for k,v in sens["comparisons"].items() if v["flip"]],
           uninterpretable=[k for k,v in sens["comparisons"].items() if not v["interpretable"]])
    for trial,comparison in sens["comparisons"].items():
        for quantity,delta in comparison["signed_delta"].items():
            record("L4",trial+"."+quantity,
                   "通过" if comparison["interpretable"] and delta is not None else "缺证据","56",
                   signed_delta=delta,reason="配对试次的数值差" if delta is not None else "缺事件、有效窗口或可比较试次")
    curve = external_check(inputs)
    fit = curve["fit"]
    passed = ((fit["rows"],len(fit["x"]),fit["wT"]["pairs"],fit["wQ"]["pairs"])==(57,14,56,57)
              and max(abs(fit["fr_difference"]),*np.abs(fit["wT"]["delta"]),*np.abs(fit["wQ"]["delta"]))<1e-12)
    record("L3","外部桨卸载曲线同源复算","通过" if passed else "失败","fig2_train",
           scope="同源复算",nodes=len(fit["x"]))
    for name,case in curve["external_checks"].items():
        for key,item in case["channels"].items():
            record("L3",name+"."+key,"缺证据" if item["rmse"] is None else "不适用",
                   "外部桨图线",reason=item.get("reason","跨桨型误差只作描述，未设本桨预测门槛"),**{
                    k:v for k,v in item.items() if k!="reason"})
    record("L3","固定表逐站残差","缺证据","static_reference_v1",sha256=source_sha)
    if rebuilt:
        build = read(rebuilt/"build_report.json")
        record("L3","独立重建表逐站残差","通过" if build["status"]=="published" else "失败",
               build["id"],failures=len(build["same_grid_failures"]),first=next(iter(build["same_grid_failures"]),None))
    for quantity in ("同桨空气 T/Q","同桨水中 T/Q","电机与供电响应","真实过水冲量","整机轨迹预测"):
        record("L5",quantity,"缺证据","尚无本机独立留出试验",physical_error=None,confidence_interval=None)
    for name in ("configs/calibrations/exit_reference_v1.json","configs/calibrations/near_water_bai_v1.json",
                 "data/measurements/figure_samples.csv"):
        sources[name] = sha256((inputs/name).read_bytes()).hexdigest()
    report = {"static_table_sha256":source_sha,"sources":sources,"external_curves":curve,
              "quantities":quantities,"first_parameter_to_measure":sens["first_measurement"]}
    (output/"evidence.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
    summary = ["# 固定 BEMT 表的验证证据","",f"固定表 SHA-256 为 `{source_sha}`。","",
        f"图 2 的 {len(fit['x'])} 个节点按深水参考转速归一化。推力有效 {fit['wT']['pairs']} 对，扭矩有效 {fit['wQ']['pairs']} 对。图 3 各工况的结果如下。","",
        "| 工况 | 推力有效对 | 无量纲推力 RMSE | 扭矩有效对 |","|---|---:|---:|---:|"]
    for name,case in curve["external_checks"].items():
        t,q = (case["channels"][key] for key in ("wT","wQ"))
        summary.append(f"| {name} | {t['count']} | {t['rmse'] if t['rmse'] is not None else '缺深水参考'} | {q['count']} |")
    summary += ["",f"运行桨半径 {curve['running_radius_m']} m，出水图线参考桨半径 {curve['figure_radius_m']} m。"
                f"Bai 两组半径分别为 {list(curve['bai_reference_radii_m'].values())} m。","",
                f"整机回归 {sum(c['passed'] for c in cases)}/{len(cases)} 通过。配对敏感性包含 {len(sens['trials'])} 次闭环运行。"
                f"按预定排名优先补测 `{sens['first_measurement']}`。","",
                "| 分辨率因素 | 最后两级比较中超线或缺失的量数 |","|---|---:|"]
    summary.extend(f"| {key} | {len(value['unresolved'])} |" for key,value in convergence_results.items())
    summary += ["","固定表没有历史逐叶素残差。独立建表的结果按独立 ID 记录。"
                "L5 缺少本机独立试验，实机误差和置信区间均为空。各量的判定、原因、误差和来源见同目录 evidence.json。"]
    (output/"summary.md").write_text("\n".join(summary)+"\n")
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","convergence","sensitivity","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--rebuilt",type=Path)
    args=parser.parse_args()
    evidence(args.baseline,args.convergence,args.sensitivity,args.rebuilt,args.output)
