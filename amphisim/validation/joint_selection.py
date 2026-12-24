"""S10 validate the evidence chain before emitting conditional conclusions."""
from collections import Counter
from dataclasses import replace, asdict
from pathlib import Path
import shlex
import sys

from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_control import read_json
from amphisim.validation.joint import design, gates
from amphisim.validation.joint_analysis import contrasts, finer
from amphisim.validation.paired_trials import write


def command(argv):
    if argv[0].endswith(".py"):
        argv = ["python","-B","-m","amphisim.validation."+Path(argv[0]).stem,*argv[1:]]
    return shlex.join(argv)


def verify_design(cases, pairs):
    names = {c.label for c in cases}
    for case in cases:
        if case.controller == "load_aware":
            for policy in ("hub_curve", "disk_shallow"):
                if replace(case, policy=policy).label not in names:
                    raise ValueError("missing contact model")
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
    verify_design(cases, pairs["pairs"])
    if gates() != plan["inputs"]:
        raise ValueError("configuration differs from the trial inputs")
    if plan["sources"] != {str(p):sha256(p) for p in Path("amphisim").rglob("*.py")}:
        raise ValueError("source differs from the trial inputs")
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
                         analysis=command(pairs["command"]),revision=plan["revision"])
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
    for item,digest in expected.items():
        if sha256(item)!=digest:
            raise ValueError(f"digest mismatch {item}")
        files[str(item)] = digest
    if any(not p["valid"] or p.get("identical") is False for p in pairs["pairs"]):
        raise ValueError("invalid pair or negative control")
    return pairs, refinement


def publish(folder, dest):
    files, stages = {}, {}
    pairs, refinement = verify_joint(folder, files, stages)
    dest.mkdir(parents=True)
    write(dest / "manifest.json", dict(files=files, stages=stages, counts=pairs["counts"]))
    lines = ["# 过水载荷模型配对验证", "", "固定负载感知控制，对比桨心曲线与桨盘浅浸。独立 PID 场景只作回归。", "",
             "| 试次 | 任务 | 末高度 m | 峰值倾角 ° |", "|---|---|---:|---:|"]
    for name, row in pairs["rows"].items():
        values = row["values"]
        task = "通过" if row["passed"] else "失败"
        lines.append(f"| {name} | {task} | {values['height']:.6f} | {values['tilt']:.4f} |")
    lines += ["", f"完成 {len(refinement['comparisons'])} 组细化对照。逐项判断见 refinement.json。",
              "静态理论表无法验证真实瞬态过水载荷。"]
    (dest / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path(sys.argv[2]))
