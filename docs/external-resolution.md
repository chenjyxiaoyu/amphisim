# R18、R19 外部试验准入与过水数值复核

在 AmphiSim 子工程根目录运行。外部数据仅用于离线核验，生产仿真和归档阅读不导入这些模块。批次根目录为 `runs/shallow-recovery/external-resolution-v1`。协议采用 R16、R17 冻结参数和原验收阈值，旧归档只读。使用 amphisim 环境，设 `OPENBLAS_NUM_THREADS=1` 避免多进程重复调度。

## R18 从 D01 原工作表重建

```bash
python -m amphisim.validation.external_audit
python -m amphisim.validation.external_report
```

首条仅在全新 R18 子目录运行。复核已有批次只运行第二条。输入是相邻工作区的 paper 目录与工程 data/measurements/figure_samples.csv。核对 SHA256SUMS、来源表和 Dataverse MD5 后，再与预览的时钟边界和接触深度交叉检查。带符号原始值存入只读的 桨号-首行.npz。数据分组由试次、平台速度、原码、方向及桨号共同确定。预留速度的同组数据不能用于选参数。公开图线、接触深度与汇总先验不提供独立盲测。

| 用途 | 试次 | 连续时钟样本 | 可供 R20 的用途 |
|---|---:|---:|---|
| Rotor 2 核对来源 | 250 | 691780 | 数字化曲线和试验协议复核 |
| Rotor 5 开发 | 150 | 608500 | 147 段中 385762 个筛查样本可作测量通道趋势比较 |
| Rotor 5 预留 | 100 | 223000 | 60、140 mm/s 双向及全部重复，只查完整性 |

先截取最长连续时钟段，400 Hz 单间隔允许偏差 0.1 ms。再取 −1.5 < z/R < 2.5 的平台内段，排除 75 ms 以内、转速幅值不超过段中位数幅值一成的样本。用该内段对时间回归得到带方向的速度。偏差达到 8% 时整段不进入趋势比较。上述范围、转速比例和 8% 均是本轮筛查假设。Rotor 5 出水原码 50 第 3 次、53 第 3 次、54 第 4 次速度分别约 17.23、17.56、17.80 mm/s，低于标称 19.98 mm/s。保留原件，不能假设匀速。量程与零偏无独立证书，不能把传感器轴矩当流体阻矩，当前本桨物理拟合准入为零。

R18/sources.json 给出各图线通道计数及范围，缺失显示 null。fig2_train、四个 fig3 均按 P01 出水同源复核。图线 rpm 为幅值，不能用来验证旋向。fig3_fast 有 17 个转速点和 31 个升力点，缺深水参考转速。fig3_slow 有 27 个转速点和 29 个升力点。high 和 low 各有 37 个转速点和 30 个升力点。四组 fig3 均无轴矩。fig2_train 有 57 个转速点、56 个升力点和 57 个轴矩点。P04 的四台电机逐台求相邻电压下最大转速比，再取算术平均，得到 0.906374 和 0.870204。该数据来自不同推进系统，不写入本机电机参数。

## R19 独立轴与交叉复核

```bash
export OPENBLAS_NUM_THREADS=1
python -m amphisim.validation.resolution_replay
python -m amphisim.validation.resolution_phase
python -m amphisim.validation.resolution_jobs
python -m amphisim.validation.resolution_audit
python -m amphisim.validation.resolution_summary
```

首两条 Python 命令在 13 条母轨迹上冻结运动和转速，分解静态端点与原混合增量，再固定占空比与混合权重释放轴速。此项检查记账和轴系可复算性。方位复核从原尾流源项重建网格，保留机体、轴速、参考转速、波相和涡深。针对全程最大推力、种子 15 M1 或种子 17 M3 指定时刻，以及互不重叠的出带和再入带时刻，各取前后 5 ms。以窗前权重和方向历史初始化，在三档网格各旋转 0、1/4、1/2 格，重算方向、记忆和直接 T/Q。phase-metrics.csv 的冲量取 10 个左端区间。此处不含近水与液膜，不推断实际叶片相位。方位结论仅限所列窗口。

闭环以 1 ms、48 点为起点，独立取 0.5、0.25 ms 和 192、768 点。控制估计网格始终为 48 点。控制、观测、启用的尾流更新均为 1 ms，按实际样本核对。补 DA 0.25 ms × 192 点以及 N、NF 最细交叉。两档反馈均重新细化种子 15、17 名义和 V、G、VG。新增 43 条完整轨迹，预留约 6.44 GB 加 2 GB 余量。重启时检查父记录、配置、时钟和原始历史摘要后跳过已完成键。计划表的未覆盖组合只做索引，未独立细化的轨迹不继承其他对象的收敛性。

R19/coverage.csv 按 R06 原键列出临界、超线和任务翻转，resolution-plan.json 关联 R16 和 R17。event-matches.csv 保留双面桨心及盘点几何、软带方向与事件时间，漏事件、歧义与偏移超过 2 ms 分别保留。first-difference.csv 沿用 R16 首差阈值，末位置 5 mm、峰值倾角 0.5° 分开判断。resolution-by-metric.csv 记录全程峰值、相邻样本与左端冲量，window-metrics.csv 加入共同窗口、尾段、再浸和梯形冲量。相对调查线分别为峰值 5% 和冲量 2%，绝对下限 T 为 1e−4、Q 为 1e−6，冲量相应乘秒。超线仅降级该指标，轨迹结论不代表实机准确度。
