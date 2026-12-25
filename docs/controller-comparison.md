# C06　控制器替换与公平对照

## 运行入口

单次命令行、交互运行的 JSON 配置、串行和并行批量使用同一方案解析和装配。历史预设沿用场景中的历史协议。研究对照固定 `control_protocol=research_v1`，使用 `control_mode` 选择 `pid`、`load_aware` 或最小接入示例 `hold_example`。`contact_model` 分别选择 `hub_curve` 或 `disk_shallow`。

```json
{
  "control_protocol": "research_v1",
  "control_mode": "load_aware",
  "contact_model": "hub_curve",
  "timing": {"dt_s": 0.001, "control_period_s": 0.001},
  "limited_sensor": {"period_s": 0.001, "max_age_s": 0.008, "delay_s": 0.0, "seed": 17}
}
```

```bash
python -m amphisim.six_dof --scenario still_exit --config-overrides research.json --output-dir runs/research-exit
```

交互入口接受同一份覆盖配置。批量归档记录实际算法、状态版本、名义摘要、时钟和归档能力，复用时验证配置、种子、运行源码及归档。已有历史证据仍可读。跨源码版本的旧批次需要另建目录运行。

整套替换的最小例子为 `HoldExample`。其输入是受限帧与自身计数状态，输出四路已发指令。仅替换上层控制律时，继续使用 `LoadAwarePolicy` 原有的估计器、分配和反查组件，参照 `test_load_aware_air_and_upper_law_passthrough` 的透传对照。

## 复现实验

在子工程根目录和 amphisim Conda 环境运行。以冻结的 C01 为原预设参考，输出目录必须是新目录。

```bash
export OPENBLAS_NUM_THREADS=1
python -m amphisim.validation.control_comparison runs/controller-separation/c06-comparison \
  --baseline runs/controller-separation/c01-v1 --workers 8
python -m amphisim.validation.control_comparison_followup \
  runs/controller-separation/c06-comparison/comparison.json runs/controller-separation/c06-extra --workers 8
```

每个场景和接触模型先配平一次对象，两算法从同一首令前对象状态初始化各自的控制状态。比较键包括物理模型、初态、名义资源、参考、激励、桨序和生效时序。首令后允许观测随各自轨迹分化。完整回放用筛选试次原配置，记录级别由 summary 升为 full。复跑归属原样本。

从完整性、数值和物理约束、表域、穿越、控制任务的顺序读报告。每个穿越单列前后 100 ms，也报告合并窗口冲量，重叠区间只计一次。量值缺失、窗口截断和没有穿越各自标记。只有实际计算分配的样本才纳入分配缺口。控制计算耗时已包含在单步耗时内。批处理并发下的每步墙钟时间会随资源竞争变化。

## 验收结果

16 个历史预设与 C01 的原有历史列、穿越事件和原任务判定一致。历史基准中的两条延迟观测失败记录也按原配置复现，均在 50 ms 结束并保留背景面穿越判据失败。

研究矩阵的 8 对试次均满足配对条件。16 个试次各保存 10001 个样本，求解器健康检查全部通过。

| 场景 | hub_curve PID | hub_curve load_aware | disk_shallow PID | disk_shallow load_aware |
|---|---|---|---|---|
| 静水入水 | 通过 | 通过 | 通过 | 通过 |
| 静水出水 | 通过 | 通过 | 通过 | 通过 |
| 倾斜出水 | 背景面穿越未达标 | 通过 | 背景面穿越未达标 | 通过 |
| 波谱出水种子 17 | 通过 | 通过 | 通过 | 通过 |

五个完整归档复核均通过双向回放，其中两例在原任务判据下仍报告失败。以固定观测和控制周期独立使用 0.5 ms 物理步长及 192 点桨盘细化五个相关工况。倾斜出水的任务判定在细化后均保持。对 `hub_curve + PID`，时间细化使末位置变化约 5.65 m，峰值倾角变化约 73.3°，背景面和局部面合计有 8 项逐桨事件序列差异。该失败轨迹和载荷不宜作定量结论。波谱种子 17 的 `disk_shallow + PID` 在基准过水窗中的推力峰值约 9.89 N。两条细化轴的轨迹指标均在线内，部分峰值和冲量超出 R19 调查线，相关载荷指标仍需更细证据。两种接触模型的实桨适用性仍受理论静态表和缺少过水测量的限制。

[历史回归表](../runs/controller-separation/c06-v3/historical.csv) · [研究对照表](../runs/controller-separation/c06-v3/research.csv) · [配对与完整结果](../runs/controller-separation/c06-v3/comparison.json) · [历史失败复现](../runs/controller-separation/c06-verification/historical-mission-failures.json) · [完整回放与细化](../runs/controller-separation/c06-followup-v2/followup.json)

## 资源与测试

同机、同 Conda 环境、单进程且 BLAS 单线程。静水出水使用 1 ms、10 s、full 和关闭绘图。原版 `4bd184d` 与当前代码交错执行，各三次，表内为中位数。研究控制器另外对同一个 `load_aware + hub_curve` 模型各运行一次 summary 与 full。

| 试次 | 运行时间 s | 峰值 RSS MiB | 整份归档 MB |
|---|---:|---:|---:|
| 原历史执行路径 | 23.37 | 68.83 | 54.69 |
| 当前历史执行路径 | 23.42 | 68.87 | 54.69 |
| 研究 summary | 49.07 | 73.13 | 0.12 |
| 研究 full | 49.30 | 89.72 | 59.64 |

当前历史路径的运行时间中位数变化约 +0.22%。研究 full 的回放输入占 0.97 MB，控制计算约 2.44 ms/决策。1 ms 是仿真时钟。完整波谱归档的尾流网格另计。

工作区收集 325 项测试，干净检出收集 120 项，全部通过。两者的数量差来自本地忽略的历史套件。干净检出包含本工单的入口、交错运行及已有检查点回放测试和所需模块。

[性能明细](../runs/controller-separation/c06-verification/performance.json) · [工作区测试](../runs/controller-separation/c06-verification/final-tests.log) · [干净检出测试](../runs/controller-separation/c06-verification/final-clean-tests.log) · [验收汇总](../runs/controller-separation/c06-verification/acceptance.json)
