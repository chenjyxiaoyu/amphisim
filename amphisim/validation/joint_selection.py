"""S10 validate the evidence chain before emitting conditional conclusions."""
from collections import Counter
from dataclasses import replace, asdict
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_control import INCLINED, read_json
from amphisim.validation.joint import Case, ROOT, WAVE, design
from amphisim.validation.joint_analysis import CELLS, contrasts, finer
from amphisim.validation.paired_trials import write

STAGES = (
    ("s01-s02-final/S01","inputs.json replay.json","4b987d9"),
    ("s01-s02-final/S02-verified","peaks.json samples.npz windows.csv","9399fed"),
    ("s03-s04/S03","release.json component.csv","9155c90"),
    ("s03-s04/S04","fr-effect.json fr.csv","9155c90"),
    ("s05-s06/S05","bounds.json target-matrix.csv","8b62fa4"),
    ("s05-s06/S06","energy.json corrections.json shaft.csv","69ec891"),
    ("s07-s08-verified/S07","observer.json observations.npz","ed3ed71"),
    ("s07-s08-verified/S08","control-pairs.json inclined.json","ed3ed71"),
)


def command(argv):
    if argv[0].endswith(".py"):
        argv = ["python","-B","-m","amphisim.validation."+Path(argv[0]).stem,*argv[1:]]
    return shlex.join(argv)


def verify_previous(files,stages):
    def check(path,expected=None):
        digest = sha256(path)
        if expected is not None and digest!=expected:
            raise ValueError(f"digest mismatch {path}")
        files[str(path)] = digest
        return digest

    data = {}
    for index,(directory,names,commit) in enumerate(STAGES,1):
        folder = ROOT/directory
        for name in names.split():
            path = folder/name
            check(path)
            if path.suffix==".json":
                data[path.stem] = read_json(path)
        main = data[Path(names.split()[0]).stem]
        stages[f"S{index:02}"] = dict(folder=str(folder),files=names.split(),command=command(main["command"]),
            implementation_commit=subprocess.check_output(["git","rev-parse","--verify",commit+"^{commit}"],text=True).strip())
    inputs = data["inputs"]
    ids = inputs["historical"]["rotor_ids"]
    for name,digest in inputs["input_sha256"].items():
        check(Path(name),digest)
    paths = {Path(name).name:Path(name) for name in files}
    references = {"inputs":"inputs.json","replay":"replay.json","samples":"samples.npz","audit":"peaks.json",
        "release":"release.json","fr":"fr-effect.json","matrix":"target-matrix.csv","bounds":"bounds.json",
        "shaft":"shaft.csv","energy":"energy.json","arrays":"observations.npz","observer":"observer.json",
        "inclined":"inclined.json"}
    for name,obj in data.items():
        for key,filename in references.items():
            if key+"_sha256" in obj:
                check(paths[filename],obj[key+"_sha256"])
    check(paths["peaks.json"],data["bounds"]["source_sha256"])
    if set(data["replay"]["trials"])!=set(inputs["plan"]) or data["peaks"]["rotor_ids"]!=ids:
        raise ValueError("S01/S02 identity mismatch")
    for stage,name in (("S01","replay"),("S08","inclined")):
        for label,row in data[name]["trials"].items():
            folder = Path(stages[stage]["folder"])
            if stage=="S08":
                plant,mode,prior,anti = label.split("/")
                folder /= f"{plant}-{mode}-{prior}"+("-antiwindup" if anti=="True" else "")
            else:
                folder /= label
            manifest = row["manifest"]
            timing = manifest["scenario"]["timing"]
            if (manifest["rotor_ids"]!=ids or timing["dt_s"]!=.001 or timing["duration_s"]!=10.
                    or manifest["control_clock"]["period_s"]!=.001):
                raise ValueError(f"clock or rotor identity mismatch {label}")
            if read_json(folder/"trial.json")!=row:
                raise ValueError(f"trial does not match summary {label}")
            check(folder/"trial.json")
            check(folder/"initial.json",row.get("initial_sha256"))
            check(folder/"native.npz",row["native_sha256"])
    observer = data["observer"]
    for name,row in observer["cases"].items():
        if name in data["replay"]["trials"]:
            folder = Path(stages["S01"]["folder"])/name
        else:
            folder = Path("runs/contact-study")/f"{WAVE}-{name[:-2]}-0.001-1-{name[-2:]}"
            if not folder.is_dir():
                folder = Path(observer["command"][-1])/folder.name
        check(folder/"native.npz",row["archive_sha256"])
    if not (data["bounds"]["passed"] and data["energy"]["historical_rpm_reproduced"]
            and observer["gate_passed"] and data["control-pairs"]["passed"]
            and data["replay"]["trials"]["H15"]["comparison"]["status"]=="match"):
        raise ValueError("prior stage gate failed")
    return data


def verify_design(cases, pairs, groups):
    expected_groups = [tuple(replace(case,policy=p,controller=c).label for p,c in CELLS)
                       for case in cases if case.policy=="legacy" and case.controller=="C0"]
    if Counter(expected_groups)!=Counter(tuple(g["cells"]) for g in groups):
        raise ValueError("missing or duplicate factorial comparison")
    expected = [(a.label,b.label,factor) for b in cases for factor,a in contrasts(b)]
    if Counter(expected)!=Counter((p["a"],p["b"],p["factor"]) for p in pairs):
        raise ValueError("missing or duplicate pair")


def verify_joint(folder,files,stages):
    path = folder/"pairs.json"
    pairs = read_json(path)
    source = Path(pairs["source"])
    plan = read_json(source/"plan.json")
    cases = [replace(c,us=us,scale=scale) for us,scale in ((1000,1),(500,1),(1000,2),(250,1))
             for c in design() if scale==1 or c.controller!="PID"]
    if plan["cases"]!={c.label:asdict(c) for c in cases}:
        raise ValueError("incomplete preregistration")
    verify_design(cases,pairs["pairs"],pairs["groups"])
    runner = plan["revision"]
    # The original batch started immediately before its runner was committed.
    if sha256(source/"plan.json")=="adbbd98d33b2d12b4412bcdd0136582524215fae7191939a48c8007b1c2e1bca":
        runner = "a95ccb9"
    runner = subprocess.check_output(["git","rev-parse","--verify",runner+"^{commit}"],text=True).strip()
    tracked = set(subprocess.check_output(
        ["git","ls-tree","-r","--name-only",runner,"amphisim"],text=True).splitlines())
    local = set(map(str,Path("amphisim").rglob("*.py")))
    if set(plan["sources"])!=local or not {p for p in tracked if p.endswith(".py")}<=local:
        raise ValueError("incomplete source inventory")
    for name,digest in plan["sources"].items():
        actual = sha256(Path(name))
        if name in tracked:
            content = subprocess.check_output(["git","show",runner+":"+name])
            actual = hashlib.sha256(content).hexdigest()
        if actual!=digest:
            raise ValueError(f"source mismatch {name}")
    if plan["reused"]:
        previous = Path(plan["command"][-1])/"plan.json"
        if sha256(previous)!=plan["previous_plan"]:
            raise ValueError("changed previous plan")
        files[str(previous)] = plan["previous_plan"]
        for name,digest in plan["reused"].items():
            if pairs["rows"][name]["trial"]!=digest:
                raise ValueError(f"changed reused trial {name}")
    expected = {folder/"events.csv":pairs["events"],folder/"refinement.json":pairs["refinement"],
                source/"plan.json":pairs["plan"]}
    files[str(path)] = sha256(path)
    stages["S09"] = dict(folder=str(folder),command=command(plan["command"]),
                         analysis=command(pairs["command"]),revision=plan["revision"],runner=runner,local_only=sorted(local-tracked))
    for filename,digest in plan["inputs"].items():
        expected[Path(filename)] = digest
    if set(plan["cases"])!=set(pairs["rows"]):
        raise ValueError("incomplete case index")
    for label,row in pairs["rows"].items():
        if row["status"]!="healthy":
            raise ValueError(f"unverified {label}")
        trial = source/label/"trial.json"
        meta = read_json(trial)
        if meta["case"]!=plan["cases"][label] or meta["manifest"]["rotor_ids"]!=meta["ids"]:
            raise ValueError(f"identity mismatch {label}")
        expected[trial] = row["trial"]
        expected[trial.with_name("native.npz")] = row["native"]
        expected[trial.with_name("initial.json")] = meta["initial"]
    refinement = read_json(folder/"refinement.json")
    if set(refinement["comparisons"])!={c.label+"/"+axis for c in cases for axis,_ in finer(c)}:
        raise ValueError("missing refinement comparison")
    for item in refinement["historical_M2"]["inputs"]:
        expected[Path(item["archive"])/"history.npz"] = item["native_sha256"]
    for item,digest in expected.items():
        if sha256(item)!=digest:
            raise ValueError(f"digest mismatch {item}")
        files[str(item)] = digest
    if any(not p["valid"] or p.get("identical") is False for p in pairs["pairs"]) or any(
            g["interaction"] is None for g in pairs["groups"]):
        raise ValueError("invalid pair, negative control or missing factorial cell")
    return pairs,refinement


def conclusions(data,pairs,refinement):
    release = data["release"]["result"]["CW15"]
    fr = data["fr-effect"]["result"]
    impulse = fr["M1"]["common_window"]
    bounds = data["bounds"]
    anchor = data["observer"]["cases"]["joint15"]["anchor"]
    trials = data["inclined"]["trials"]
    rows = pairs["rows"]
    totals = pairs["counts"]
    refs = refinement["comparisons"]
    lines = ["# S10 联合闭环证据与选型","",
        "**建议保留原默认。** 浅浸卸载与受限观测控制仅作为研究候选。静态空气、水中 T/Q 是理论查询表，"
        "无法验证瞬态接触、液膜和驱动参数的实物精度。","","## 证据链","",
        f"- S03 CW15 M2 在 4.789 s 的干侧直接推力增量为 {release['W']['dry_tail']['T']['peak']:.5f} N。"
        f"接触边界使干侧峰值变为 {release['bounded_W']['dry_tail']['T']['peak']} N。近水与液膜单列，见 component.csv 和 S06 corrections.json。",
        f"- S04 H15 出水 Fr 低于曲线范围的逐桨样本有 {fr['counts']['valid_below']} 个，"
        f"其中 {fr['counts']['target_changed']} 个目标改变。M1 在 [3.7,5.0) s 的混合冲量由 "
        f"{impulse['linear']['left']:.6f} 变为 {impulse['edge']['left']:.6f} N·s。"
        f"非出水阶段 W 差值绝对冲量 {fr['W']['M1']['T']['non_exiting']['absolute_impulse']:.6f} N·s，见 fr-effect.json 与 fr.csv。",
        f"- S05 H15 M1 全程浅浸假设扫描的混合峰值范围为 {bounds['sensitivity_peak_min'][0][0]:.2f}–"
        f"{bounds['sensitivity_peak_max'][0][0]:.2f} N，见 target-matrix.csv。该范围描述模型敏感性。",
        f"- S07 joint15 M1 在 [9.900,9.901) s 的名义阻矩估计为 {anchor['torque_Nm']:.6f} N·m，"
        f"对象离散阻矩为 {anchor['true_Qstep_Nm']:.6f} N·m。驱动偏差会被误判为负载，见 observer.json。",
        "- S08 静水倾斜出水 10 s 末高度（m），见 inclined.json。"
        + " ".join(f"{p} C0 {trials[p+'/C0/none/False']['final_height_m']:.5f}，C3 {trials[p+'/C3/disk/False']['final_height_m']:.5f}。"
                   for p in ("quasi","coupled")),"","## S09 数值分辨与任务","",
        f"计划 {totals['planned']}，实跑 {totals['ran']}，健康完成 {totals['healthy']}，任务失败 {totals['task_failed']}。"
        f"可比配对 {totals['comparable']}/{totals['planned_pairs']}。PID 仅回归，空气悬停的接触策略不适用。"
        "种子 16、17 为已知挑战，18、19 为内部留出。","",
        "| 细化 | 项数 | 末位置通过 | 峰值倾角通过 | T/Q 峰值全部通过 | 左端冲量全部通过 | 穿越序列临界 | 任务翻转 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for suffix in ("1000-1/time","500-1/time","1000-1/disk"):
        part = [v for k,v in refs.items() if k.endswith(suffix)]
        wet = [r for r in part if r["events"]]
        counts = [len(part),sum(r["position_ok"] for r in part),sum(r["stable"]["tilt"] for r in part)]
        for method in ("peak","left"):
            counts.append(f'{sum(all(v for k,v in r["stable"].items() if k.endswith("/"+method)) for r in wet)}/{len(wet)}')
        counts.extend([sum(any(not e["resolved"] for e in r["events"].values()) for r in wet),
                       sum(r["task"][0]!=r["task"][1] for r in part)])
        lines.append("| "+suffix+" | "+" | ".join(map(str,counts))+" |")
    lines.extend(["","峰时单列实际差值，缺独立门槛时标未分辨。无事件的序列没有事件时差。"
        "逐量判定见 refinement.json 的 stable、delta 和 events。原始序列见 events.csv。"
        "历史 M2 采用 2 ms 控制和 10 ms 尾流，单列在 historical_M2。","",
        "### 双 0.9 降额，波谱种子 17，M3","",
        "| 对象/控制 | 步长 µs | 盘点倍率 | 全程峰值 N | 峰时 s | [5.265,5.465) 冲量 N·s | 背景/局部再浸 | 末高度 m | 失败项 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for key,row in rows.items():
        if not key.startswith(WAVE+"-17-") or "-joint-" not in key:
            continue
        v = row["values"]
        counts = [sum(e["direction"]=="entry" for e in row["events"]["M3/"+surface][1:])
                  for surface in ("background","local")]
        failures = "、".join(k for k,value in row["checks"].items() if not value)
        lines.append(f"| {key.split('-')[2]}/{key.split('-')[3]} | {key.split('-')[-2]} | {key[-1]} | "
            f"{v['M3/full/T/peak']:.4f} | {v['M3/full/T/time']:.5f} | {v['M3/challenge/T/left']:.6f} | "
            f"{counts[0]}/{counts[1]} | {v['height']:.5f} | {failures or '通过'} |")
    lines.extend(["","### 原 W+C0 的 M3 分项判定","",
        "固定窗为 [5.265,5.465) s。事件按局部面全序列匹配。峰时列出细档减粗档，单位为 ms。",
        "", "| 细化 | 全程推力峰值 | 峰时差 | 固定窗推力冲量 | 穿越 | 再浸次数 | 末位置 | 任务 |",
        "|---|---|---:|---|---|---|---|---|"])
    for us,axis in ((1000,"time"),(500,"time"),(1000,"disk")):
        key = Case(WAVE,17,drive="joint",us=us).label
        comp = refs[key+"/"+axis]
        event = comp["events"]["M3/local"]
        peak = "通过" if comp["stable"]["M3/full/T/peak"] else "未分辨"
        impulse_status = "通过" if comp["stable"]["M3/challenge/T/left"] else "未分辨"
        timing = "通过" if event["resolved"] else "临界"
        task = "/".join("通过" if ok else "失败" for ok in comp["task"])
        lines.append(f"| {us} µs {axis} | {peak} | {1000*comp['delta']['M3/full/T/time']:+.3f} | "
                     f"{impulse_status} | {timing} | {event['reentries']} | "
                     f"{'通过' if comp['position_ok'] else '未分辨'} | {task} |")
    lines.extend(["","### 原 W 配 C3 的受限观测范围","",
        "各格依次给出 1、0.5、0.25 ms 和 1 ms 加密盘点下的任务结果。括号内为末高度绝对误差 mm。"
        "仅在列出的参数点判定，单因素最小降额为 5%。","",
        "| 场景与种子 | 驱动 | 延迟 ms | 结果 |","|---|---|---:|---|"])
    for key in rows:
        if not key.endswith("-1000-1") or "-legacy-C3-" not in key:
            continue
        scene,seed,_,_,drive,delay,*_ = key.split("-")
        label = key.removesuffix("1000-1")
        record = [rows[label+suffix] for suffix in ("1000-1","500-1","250-1","1000-2")]
        result = "，".join(("通过" if r["passed"] else "失败")+f" ({abs(r['values']['height']-.4)*1000:.3f})" for r in record)
        lines.append(f"| {scene} {seed} | {drive} | {delay} | {result} |")
    shallow = [r for k,r in rows.items() if "-shallow-" in k]
    residual = sum(any(x["tail_duration_s"]>0 for x in r["scan"]["rotors"].values()) for r in shallow)
    lines.extend(["","## 适用边界与追溯","",
        f"浅浸试次中 {residual}/{len(shallow)} 个检出干侧直接载荷残留。"
        "这里的干侧指所有采样点净空至少 5 mm。"
        "原生记录保留离散时刻，无法证明真实叶片的接触结束时刻。","",
        "控制器限用带时标机体、轴速、湿干开关、已发指令与名义模型。C3 增加轴系估计与名义母线求解。"
        f"含并行竞争及归档的各试次墙钟合计 {sum(r['seconds'] for r in rows.values()):.1f} s，逐项见 pairs.json 的 seconds。",
        "峰值与冲量的方向只采纳 pairs.json 内 time/disk.direction 有符号的项目。空值表示证据不足。"
        "四格交互为 (浅浸 C3 − 原 W C3) − (浅浸 C0 − 原 W C0)，逐项见 groups。",
        "优先同步测量逐桨转速、桨盘相对水面姿态及 T/Q，再补电压、电流和占空比阶跃。"
        "静态表的 0–40000 rpm 仅表示查询范围。",
        "","按 manifest.json 的 stages 获取路径和命令，复跑时指定新的输出目录。"
        "S09 试次目录名依次包含场景、种子、对象、控制、驱动、延迟 ms、物理步 µs 和盘点倍率。"
        "原始数据见 native.npz，盘点净空只存逐桨最小与最大值。时程窗口和逐项积分见 pairs.json 的 rows。"])
    return "\n".join(lines)+"\n"


def publish(folder,dest):
    dest.mkdir(parents=True)
    files,stages = {},{}
    evidence = dict(stages=stages,files=files,command=command(sys.argv),verified=False)
    try:
        data = verify_previous(files,stages)
        pairs,refinement = verify_joint(folder,files,stages)
        text = conclusions(data,pairs,refinement)
        evidence.update(verified=True,counts=pairs["counts"])
    except (OSError,ValueError,KeyError,IndexError,TypeError,subprocess.CalledProcessError) as exc:
        text = f"# S10 证据未覆盖\n\n撤回选型推荐。核验失败，{exc}。\n"
        evidence["reason"] = str(exc)
    (dest/"report.md").write_text(text)
    evidence["report_sha256"] = sha256(dest/"report.md")
    write(dest/"manifest.json",evidence)
    return evidence["verified"]


if __name__=="__main__":
    sys.exit(0 if publish(Path(sys.argv[1]),Path(sys.argv[2])) else 1)
