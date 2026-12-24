"""Read only completed compact records. Partial coverage is explicit."""
import gzip
import json
from collections import defaultdict
from amphisim.validation.recovery_staged import DEST,OUT,Pair,levels,replace
from amphisim.validation.contact_control import read_json
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.shallow_matrix import write_csv
from amphisim.validation.paired_trials import write


def progress():
    plan = read_json(DEST/"plan.json")
    rows = []
    ranges = defaultdict(list)
    for data in plan["base"]:
        c = Pair(**data)
        path = DEST/(c.label+".json.gz")
        done = path.exists()
        count = 0
        for v in levels(c)+[replace(c,us=250,scale=4)]:
            folder = DEST/v.label
            if not (folder/"summary.json").exists():
                continue
            record = read_json(folder/"summary.json")
            if record["identity"]!=plan["identity"] or record["digest"]!=sha256(folder/"samples.npz"):
                raise ValueError(v.label)
            count += 1
            for (rotor,window,part,channel),metrics in record["loads"]:
                for metric in ("peak","impulse"):
                    key = (v.scene,v.seed,v.drive,v.coupled,v.policy,v.us,v.scale,rotor,window,part,channel,metric)
                    ranges[key].append((metrics[metric],v.label))
        row = dict(key=c.label,completed=done,levels=count)
        if done:
            with gzip.open(path,"rt") as stream:
                checks = json.load(stream)["checks"]
            row.update(critical=sum(not e["resolved"] for _,events,_ in checks for e in events),
                       unresolved=sum(not r["stable"] for rs,_,_ in checks for r in rs),
                       flips=sum(s["coarse_mission"]!=s["fine_mission"] for _,_,s in checks))
        rows.append(row)
    write_csv(OUT/"coverage.csv",rows)
    write_csv(OUT/"ranges.csv",[dict(zip(("scene","seed","drive","coupled","policy","us","scale",
        "rotor","window","part","channel","metric"),k),valid=len(v),low=min(v),high=max(v))
        for k,v in ranges.items()])
    write(OUT/"progress.json",dict(planned=len(rows),completed=sum(r["completed"] for r in rows),
          levels=sum(r["levels"] for r in rows),physical_validation="unknown",selection="unchanged"))


def watch():
    import time
    while True:
        progress()
        status = read_json(OUT/"progress.json")
        completed = status["completed"]
        text = f"""# 补验进度

已汇总 {completed} / {status['planned']} 个闭环工况，已读取 {status['levels']} 份细化记录，包含复用试跑。
范围仅针对实跑子集。任务成功不作为物理筛选条件。
统计按各通道和窗口独立计算。原始 1 ms 基准位于 R05，追加档位保留统计与对齐状态。
全部工况完成后仍需复核排序反转、补跑条件和未分辨量。保留默认模型。
"""
        (OUT/"report.md").write_text(text)
        if completed==status["planned"]:
            return
        time.sleep(180)


if __name__=="__main__":
    import sys
    watch() if "--watch" in sys.argv else progress()
