# C01 控制器拆分前基准

原版求解器、控制器、配置和数据以 `4bd184d` 为基准。重新运行 16 个预设，加跑种子 17、受限 PID、延迟短例以及两次确定性复算。原预设共 16/16 通过原任务检查。21 个归档约 84.6 MiB。每份归档包含关键通道原采样时程、首样本前和首令前状态、配平残差、实际权限与原判定。采集耗时和 RSS 来自并行采集进程，包含采样开销，适合作为本次运行记录。 [基准清单](../runs/controller-separation/c01-v1/baseline.json)

| 试次 | 控制与观测 | 样本 | 原任务判定 | 末高度误差 mm | 耗时 s | RSS MiB | 归档 MiB |
|---|---|---:|---|---:|---:|---:|---:|
| `attitude_priority_hover` | load_aware / limited | 5001 | 通过 | — | 10.71 | 52.5 | 0.88 |
| `attitude_priority_inclined_exit` | load_aware / limited | 10001 | 通过 | +1.11 | 54.79 | 74.9 | 4.38 |
| `attitude_priority_inverted` | load_aware / limited | 10001 | 通过 | +10.79 | 54.51 | 74.8 | 4.07 |
| `blade_film_exit` | pid / ideal | 10001 | 通过 | +3.70 | 44.72 | 90.7 | 5.89 |
| `coupled_exit` | pid / ideal | 10001 | 通过 | +1.12 | 44.41 | 90.2 | 5.90 |
| `distributed_wave_exit` | pid / ideal | 10001 | 通过 | +1.12 | 43.30 | 92.6 | 6.89 |
| `dynamic_wake_exit` | pid / ideal | 10001 | 通过 | +0.96 | 42.19 | 90.2 | 5.89 |
| `hover` | pid / ideal | 5001 | 通过 | — | 9.60 | 50.8 | 0.22 |
| `hull_film_exit` | pid / ideal | 10001 | 通过 | +2.23 | 44.58 | 95.4 | 6.91 |
| `near_water_hover` | pid / ideal | 5001 | 通过 | — | 15.76 | 65.5 | 0.29 |
| `sectional_exit` | pid / ideal | 10001 | 通过 | +5.34 | 46.75 | 100.8 | 6.89 |
| `spectrum_coupled_exit` | load_aware / limited | 10001 | 通过 | +0.29 | 73.25 | 106.9 | 8.42 |
| `spectrum_exit` | pid / ideal | 10001 | 通过 | +1.07 | 33.73 | 88.6 | 5.34 |
| `still_entry` | pid / ideal | 10001 | 通过 | +16.04 | 25.59 | 70.9 | 1.46 |
| `still_exit` | pid / ideal | 10001 | 通过 | +1.08 | 25.97 | 71.1 | 1.49 |
| `travel_exit` | load_aware / limited | 10001 | 通过 | +2.81 | 56.36 | 91.5 | 5.31 |
| `spectrum-seed17` | load_aware / limited | 10001 | 通过 | +0.80 | 72.39 | 107.3 | 8.34 |
| `delayed-load-aware` | load_aware / limited | 51 | 失败（background_crossing） | +0.10 | 0.29 | 43.6 | 0.28 |
| `restricted-pid` | pid / limited | 10001 | 通过 | +1.08 | 29.98 | 74.1 | 5.22 |

## 复核

- 逐行读取前 20 个实际决策帧。原算法独立复算 420 帧，包含真实浮力前馈的历史 PID、带噪受限 PID、倒置恢复和重复轴速样本。复算从记录的决策前状态开始，逐帧核对指令、积分、权重和估计诊断。只装配原算法，复算过程无物理步推进。
- 空中悬停、延迟短例独立重算。存档时程、原判定、初态、首令前状态与控制帧一致。连续字段按绝对与相对容差各 `1e-12`，布尔和字符串标签精确相等。四元数比较统一符号。
- 延迟短例前两个物理样本维持配平占空比，首个观测在 2 ms 送达。此短例专用于验证调度，原整程出水规则仍如实保留。 [首令前状态](../runs/controller-separation/c01-v1/delayed-load-aware/before_first_command.json)
- 在内存中将悬停第 3 步 M1 占空比期望值增加 0.05，报告第 3 ms 的 `command.duty[0]` 差异。内存负例不写入原试次。
- R26、R27 作为历史线索。R27 种子 17 双降额含已知高度跟踪失败。旧报告用于后续归因，具体试次按其原装配定义读取。 [R26](integrated-validation.md) · [R27](controller-scope-v2.md)
- 控制帧仅覆盖启动片段，后半程受限测量、异步逐通道帧及完整观测回放留给 C05。干态初值可以读出，原版湿态断点 API 无法直接恢复干态检查点。控制帧中的空诊断保留为 `null`。非受限观测没有已送达的原始干湿开关包。
- 采集器是验证代码，显式调用原版控制器的值类型及方法，复现原版湿态 PID 反查和估计路径。发布后的控制端口由 C02 定义，后续可按这个冻结切面比较。
- 清单记录展开配置、启用模型、传感设置、原始桨序、逐试次导入的项目文件、仓库差异摘要及 Python 依赖。清单 SHA-256 为 `bd942403b5b02610ab5357a871b6754dfa776a43e611957fb0711af9fca8ee28`。

在拆分前版本的 AmphiSim 子工程根目录，使用 amphisim Conda 环境执行以下命令。采集要求新的输出目录。核验命令只读文件。

```bash
export OPENBLAS_NUM_THREADS=1
python -m amphisim.validation.control_baseline runs/controller-separation/c01-check --workers 8
python -m amphisim.validation.control_baseline runs/controller-separation/c01-v1 --verify
```

`history.npz` 保存机体、参考、轴速、T/Q、指令、电调有效占空比、供电及可用的过水通道。`control_frames.json` 保存实际决策调用的输入输出。`trial.json` 保存完整评估、配平和有效配置。完整旧版测试套件通过 298 项。 [测试日志](../runs/controller-separation/c01-v1/tests.log)
