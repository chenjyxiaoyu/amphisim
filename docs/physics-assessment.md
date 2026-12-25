# R08 单次与批量仿真评价

规则版本为 `physics_assessment_v1`。原 `passed`、`checks`、`rules_version` 和批量 `outcome` 继续使用场景综合判据。新结论见 `assessment.json` 的 `evaluation`。单次命令的 JSON 输出及 `result.report.acceptance` 使用相同字段。修改离线任务阈值只影响 `evaluation.mission`。

## 判读顺序

每个判定提供 `status`、`basis`、`unit`、`scope`、`reason` 和 `first_anomaly`。首异常标明步号、时间 s、通道及可定位的桨号。末态条件在末样本判定。无异常或位置缺失时为 null。按状态区分缺证据 unknown、无适用区间 not_applicable、未做对照 not_assessed、无法判定任务 not_evaluable 和确有记录但没有穿越 no_event。

| 字段 | 单位与范围 | 解读 |
|---|---|---|
| integrity | 样本数 | 运行完成且记录从首步到预期间隔末端，含末样本 |
| numerical | V、无量纲、s | 原时钟、有限性、单位四元数、母线收敛及残差、刚体残差。具体阈值见 checks |
| convergence | 配对 | 单次无独立细化，不能从求解健康推断收敛 |
| physics | rpm、V、A、惯性分块 SI、比例 0–1 | 检查转速、电压、电流、占空比、有效惯性和湿润权重的模型约束。通过仅限所查范围 |
| domains | s | 左端区间累计，末点不延长。全桨按时间并集。逐桨与载荷占比见同份报告顶层 domains。限流、反查裁剪与曲线域外分项解释 |
| sources | rpm、来源标识和摘要 | 静态表网格表示理论查询范围。驱动名义假设与外部曲线另列。same_propeller 和 whole_vehicle 分别要求独立同桨及整机实测 |
| sources.L1–L5 | 证据层级 | 几何、运动学、动力学、耦合、预测各自判定。常规单次不授予层级，缺留出数据时 L5 未知 |
| geometry.background / local | s、桨号、方向 | 两面桨心独立过零。纯空气悬停两面均按静水基准 height，不能推断叶片实际接触 |
| mission | m、布尔 | 悬停全段或过水末高度误差严格小于 0.025 m，另查水平、方向和末秒稳定等场景条件。末秒观测不足时单列可查子项 |
| control | s、控制更新次数、A、rad 或 deg | 限幅、分配不可行、电流及倾角。控制更新只按 control_updated 计，不能从同时发生推断因果 |

## 运行与回读

在子工程根目录使用 amphisim Conda 环境。以下示例要求输出目录尚未占用。

```bash
python -m amphisim.six_dof --scenario hover --output-dir runs/r08-hover
python -m unittest discover -s tests -p test_physics_assessment.py
python -m amphisim.validation.physics_assessment
```

```python
from pathlib import Path
from amphisim.results.assessment import assess
from amphisim.results.reader import open_archive
from amphisim.simulation.batch import run_batch, summarize

a = open_archive("runs/r08-hover")
print(a.assessment["evaluation"]["geometry"])
a.require("diagnostics")
print(assess(a.history, a.config, {"height_m": .01})["evaluation"]["mission"])

root = Path("runs/r08-wave")
summary = run_batch("spectrum_coupled_exit", [15, 17], root, resource_root=Path.cwd())
print(summary["evaluation_counts"])
for i, evidence in enumerate(summary["evaluations"], 1):
    if evidence is not None:
        saved = open_archive(root / f"trial_{i:04d}")
        assert saved.assessment["evaluation"] == evidence
```

批量汇总按试次顺序保存各份评价，每轴每试次计一次。缺结果保留空位。旧归档没有 evaluation 时只在内存重建，保留原综合结果。完整性和结构检查继续拒绝损坏的正式归档。trajectory 和 summary 可以展示归档前计算的评价，不能据此复算缺失的原生通道。旧轻量归档仅按现有字段重建。中断看未完成目录的诊断，不能当作已发布归档打开。

## 兼容性复核

本地记录位于 `runs/shallow-recovery/platform/R08/`。回放命令读取 R07 使用的 R05 原生样本，核验 SHA-256，直接评价后写临时轨迹归档并回读，再调用批量统计。没有重跑闭环或改写历史文件。输入摘要、各轴计数及逐条报告见 replay.json。

| 历史输入 | 任务 | 其他证据 |
|---|---|---|
| 波谱 15，桨心曲线，名义驱动 | 通过 | Fr 域外 1.573 s，近水域外 4.926 s，可能重叠 |
| 波谱 17，桨盘浅浸，双降额，平方恢复 H/R=1.5、浅浸系数 0.01 | 失败 | 求解健康，末高度误差 147.41 mm，近水域外 2.950 s |
| 空中 PID 悬停 | 通过 | 两面均无穿越 |

三例均通过所列物理边界检查。R06 细化证据仍按原试次查阅。单测另查任务阈值、仅单面过零、并发域外去重、缺字段、中断、数值异常和三档归档兼容性。没有新增实测依据。

2026-12-25 在 amphisim 环境运行 `python -m unittest discover -s tests`，254 项通过，其中 R08 专项 6 项。见 tests.log。将高度阈值从 25 mm 改至 10 mm 后，三份输入各 125、125、41 个字段的原始字节摘要保持一致，任务以外的评价完全相同，见 threshold.log。三例任务均未翻转，另用 20 mm 误差的悬停反例验证任务可独立翻转。种子 17 在末秒窗口起点 9.000 s 已超垂向误差限制，该时刻仅代表窗口内的首个违规样本。
