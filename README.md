# AmphiSim · 水空跨介质四旋翼仿真

AmphiSim 是一个用 Python 编写的六自由度仿真环境，用于研究四旋翼在水下、穿越水面和空中飞行时的运动与控制。它分别计算四个旋翼处的局部水面和推力，记录机体姿态、位置与转速。一次仿真完成后，可以反复回放同一段运动，查看波面、推力和轨迹之间的关系。

<p align="center">
  <img src="docs/amphisim.gif" width="100%" alt="四旋翼从水下升至空中，右侧同步显示参考高度、实际高度和四个旋翼的推力" />
</p>

**有限水深波谱中的出水过程（历史回放）** · 左侧为三维回放，右侧为同一份仿真记录绘制的高度和推力。蓝色桨叶表示桨心低于局部水面，橙色表示桨心已到达或高于水面。右上图的虚线是参考高度，实线是实际高度。

[安装与运行](#安装与运行) · [交互回放](#交互回放) · [切换场景](#切换场景) · [过水模型](#切换过水载荷模型) · [控制器对照](#控制器对照) · [双向回放](#双向回放) · [参数设置](#参数设置) · [更换电机和螺旋桨](#更换电机和螺旋桨) · [导出图片和视频](#导出图片和视频) · [读取结果](#读取结果) · [批量仿真](#批量仿真) · [常见问题](#常见问题)

仓库包含 16 个预设场景。首次体验可先跑[静水出水](#静水出水与入水)，研究控制器时建议用 [`research_v1`](#控制器对照) 统一传感条件。当前桨叶数据来自[空气和水中的静态 BEMT 理论表](data/propeller_reference/README.md)。高速部分浸水时的瞬态载荷、驱动响应及抗扰性能仍需实测验证。

## 安装与运行

### 1. 获取代码并创建环境

以下命令在 Linux、Conda 和 Python 3.12 下运行。仿真使用 NumPy 和 SciPy，回放使用 Matplotlib，视频编码使用 imageio-ffmpeg。命令行仿真和离线导出都可以在无桌面的环境中运行。

```bash
git clone https://github.com/chenjyxiaoyu/amphisim.git
cd amphisim
conda create -n amphisim python=3.12 -y
conda activate amphisim
python -m pip install -r requirements.txt
```

已有 `amphisim` 环境时，跳过创建步骤即可。后续命令都在包含 [simulation.json](simulation.json)、[replay.json](replay.json) 和 [requirements.txt](requirements.txt) 的仓库根目录执行。

### 2. 运行默认出水场景

```bash
python -m amphisim.six_dof
```

默认读取 [simulation.json](simulation.json)，运行 [spectrum_coupled_exit](configs/scenarios/spectrum_coupled_exit.json)。该场景沿用原预设控制协议，默认使用 `hub_curve` 桨心曲线模型与 `load_aware` 负载感知姿态优先控制器，启用动态尾流、分布式波浪载荷、分段机体水动力、机体残留水和桨叶水膜模型。

| 仿真时间 | 参考运动 | 回放时可以观察什么 |
| --- | --- | --- |
| 0–2 s | 在 Z = −0.4 m 保持高度 | 波面起伏时，四桨推力如何变化 |
| 2–7 s | 参考高度线性升至 +0.4 m | 各桨心穿越水面的先后顺序，以及实际高度与参考高度的偏差 |
| 7–10 s | 保持 +0.4 m | 高度超调和四桨推力收敛过程 |

这里的 10 秒是模拟时长。计算和写入归档需要额外时间。默认场景的一次完整归档约 **803 MiB**，其中动态尾流网格约占 730 MiB，运行时还需要临时磁盘空间。磁盘空间有限时，可先用[摘要模式](#归档与磁盘空间)筛选试次。

结束后，终端会输出一份 JSON。记下 `output_dir`，它指向本次运行独立的归档目录，例如 `runs/json/spectrum_coupled_exit_6hs75vff/`。`status` 为 `complete` 表示仿真已完整结束，`passed` 表示是否满足场景判据。若为 `false`，查看 `checks` 中未满足的项目。

### 3. 打开回放

```bash
python -m amphisim.visualization.replay
```

程序读取 [replay.json](replay.json)，在 `runs/json/` 中按 `config.json` 的修改时间查找最近的完整可回放归档。先核对终端中的 `Archive:` 路径。窗口初始暂停，按 **空格** 开始播放。没有图形桌面时，直接使用[离线导出](#导出图片和视频)。

<details>
<summary>也可以用桌面窗口选择场景、预览轨迹和启动仿真</summary>

在有图形桌面和 Tkinter 的环境中执行

```bash
python -m amphisim.interactive
```

1. 在 **Scenario** 中选择 `spectrum_coupled_exit`。窗口初始选中 `hover`，这里单独选择场景。
2. 在 **Output directory** 填写空目录或新路径，如 `runs/desktop01`。单次运行时将 **Batch seeds** 留空。
3. **JSON overrides** 可保留 `{}`，也可填 `{"recording":{"level":"full","plots":false}}`。这里填写要覆盖的场景字段，无需粘贴整份 `simulation.json`。
4. 点 **Preview** 核对解析后的配置和参考轨迹，点 **Run** 开始。结束后点 **Results** 查看结果，点 **Replay** 打开本次完整归档。

</details>

## 交互回放

**为什么机体还在上升，同一副桨却会再次入水？** 按 `C` 跳到首次穿越，调低 **Speed**，再按 `W` 观察局部水面。下图是较早版本的综合波谱场景回放，截取了 3.6–4.9 s，以约四分之一速度播放。

<p align="center">
  <img src="docs/waves.gif" width="92%" alt="四个桨心在局部水面等高图上的位置，以及穿过机体中心的 X 和 Y 方向水面剖面" />
</p>

左图颜色越浅，局部水面越高。圆点标出四个桨心，右图显示两条虚线处的水面剖面。桨心与局部水面的高度差决定穿越方向。桨盘边缘可能仍在水中，桨心出水和整盘脱水要分开看。

旧动图中 M2 曾再浸。使用当前默认配置和种子 15 复跑，`assessment.json` 中的 `crossings.local` 给出了下面的桨心穿越时刻。改动控制器、模型、步长或波浪后，请以该次记录为准。

| 旋翼 | 首次出水 (s) | 再浸 (s) | 再次出水 (s) |
|---|---:|---:|---:|
| M1 | 3.806 | 3.933 | 4.404 |
| M2 | 4.234 | — | — |
| M3 | 4.010 | 4.397 | 4.417 |
| M4 | 4.330 | — | — |

| 按键或控件 | 操作 |
| --- | --- |
| 空格 / **Play/Pause** | 播放或暂停。播放结束后，可拖回起点重看 |
| **Time** / **Speed** | 拖动时间轴定位，或改变播放倍速 |
| `C` | 跳到最早的局部水面穿越事件，有事件时生效 |
| `G` / **Thrust** | 在四桨实际推力曲线与三维视图之间切换，竖线标出当前时刻 |
| `W` / **Waves** | 在局部水面与三维视图之间切换，纯空气场景不显示波浪面板 |
| `T` / `P` / `S` | 在三维视图中分别切换俯视、透视投影、水面截线 |

在 [replay.json](replay.json) 中调低 `water_alpha` 可看清水下部件，取值范围为 0–1。`z_limits_m` 默认是 `[-0.7, 0.7]`，三轴保持等比例。轨迹超出范围时，回放器会在开始前扩大视野。渲染的机壳为近似外形。

## 切换场景

### 静水出水与入水

直接指定场景即可使用其自带参数。下面的命令把两次运行分开保存，并指定回放其中一次。

```bash
python -m amphisim.six_dof --scenario still_exit --output-dir runs/exit01
python -m amphisim.six_dof --scenario still_entry --output-dir runs/entry01
python -m amphisim.visualization.replay --run-dir runs/entry01
```

`--output-dir` 指向本次运行目录，必须为空或尚未创建。重复运行时换一个目录名。使用 `--scenario` 时，程序直接加载[场景文件](configs/scenarios/)，不会读取 `simulation.json` 的覆盖项。

| 想观察的现象 | `scenario` |
| --- | --- |
| 空中悬停、姿态优先悬停、近水面悬停 | `hover`、`attitude_priority_hover`、`near_water_hover` |
| 静水出水、静水入水 | `still_exit`、`still_entry` |
| 倾斜出水、倒置恢复 | `attitude_priority_inclined_exit`、`attitude_priority_inverted` |
| 规则行波、有限水深波谱 | `travel_exit`、`spectrum_exit` |
| 动态尾流、分布式波浪载荷、分段水动力 | `dynamic_wake_exit`、`distributed_wave_exit`、`sectional_exit` |
| 机体残留水、桨叶水膜、旋翼过渡载荷与动态尾流耦合 | `hull_film_exit`、`blade_film_exit`、`coupled_exit` |
| 综合耦合出水，默认 JSON 所选场景 | `spectrum_coupled_exit` |

### 自定义规则行波

在仓库根目录新建 `travel.json`，保存以下完整内容。这里将行波振幅设为 2.5 cm，周期为 1.4 s，传播方向为 90°。

```json
{
  "scenario": "travel_exit",
  "environment": "traveling_wave",
  "water_surface": {
    "mode": "travel",
    "amplitude_m": 0.025,
    "period_s": 1.4,
    "direction_deg": 90
  },
  "recording": {"level": "full", "plots": false},
  "output_root": "runs/travel"
}
```

```bash
python -m amphisim.six_dof --config travel.json
```

要自动回放这组结果，将 `replay.json` 的 `output_root` 改成 `runs/travel`。也可以用 `--run-dir` 指定终端打印的 `output_dir`。**切回默认场景时记得同步恢复回放路径。**

## 切换过水载荷模型

在 [simulation.json](simulation.json) 顶层修改 `contact_model`。默认综合波谱场景已经选好 `load_aware`，对比两个模型时只改这一个字段，保持种子、步长和驱动参数一致。下面的 JSON 片段也可以保存为覆盖文件，配合 `--scenario` 和 `--config-overrides` 使用。

```json
{"contact_model": "disk_shallow"}
```

| 配置值 | 直接接触载荷依据 | 专属数据 |
|---|---|---|
| [`hub_curve`](amphisim/propeller/hub_curve.py)（默认） | 出水按桨心净空、参考转速和 Fr 曲线，入水按通气或等效密度关系 | [出水参考曲线](configs/calibrations/exit_reference_v1.json) |
| [`disk_shallow`](amphisim/propeller/disk_shallow.py) | 逐盘点计算局部浸深，推力和阻矩分别径向加权，全部点越过干侧软带后清除直接接触记忆 | 恢复深度取桨半径，指数 1，浅浸系数 0.01，均为假设 |

两者共用静态空气和水中 T/Q 表。近水、液膜、尾流仍由场景设置决定。`rotor_transition_model` 继续选择准稳态或耦合过程。纯空中悬停不计算过水载荷。切换接触模型后请启动新试次，检查点要求模型身份一致。

`disk_shallow` 可用 `shallow_recovery` 覆盖恢复函数。默认幂律对应 `{"law":"power","depth_ratio":1.0,"shallow_factor":0.01,"exponent":1.0}`。选 `smoothstep` 时删去 `exponent`。切回 `hub_curve` 时删除整个 `shallow_recovery` 字段。两种恢复函数用于敏感性对照，当前没有实桨浅浸标定。

[查看两种接触模型的预设场景验证及适用范围](docs/contact-model-verification.md)

## 控制器对照

`contact_model` 决定仿真器如何算过水载荷，`control_mode` 选择算法，`control_protocol` 决定控制器的输入和调度方式。

| 用途 | 协议 | 观测与控制 |
|---|---|---|
| 复现原场景 | 省略 `control_protocol`，沿用场景预设 | 5 个场景使用 `load_aware` 和受限观测，另外 11 个使用理想观测 PID |
| 对比算法 | `research_v1` | `pid` 和 `load_aware` 均使用 `limited` 观测，输出 M1–M4 四路电调占空比 |

默认使用 `load_aware` 的场景为 `spectrum_coupled_exit`、`travel_exit`、`attitude_priority_inclined_exit`、`attitude_priority_inverted` 和 `attitude_priority_hover`。历史理想 PID 可使用对象侧载荷信息。比较算法时，两组都要显式选用研究协议，只改 `control_mode` 无法保证观测权限相同。

### 运行一组受限观测试验

将下面内容保存为仓库根目录的 `research.json`。这里选择静水出水、桨盘浅浸模型和负载感知控制器。

```json
{
  "control_protocol": "research_v1",
  "control_mode": "load_aware",
  "contact_model": "disk_shallow",
  "recording": {"level": "full", "plots": false}
}
```

```bash
python -m amphisim.six_dof --scenario still_exit \
  --config-overrides research.json --output-dir runs/research-exit
```

对照 PID 时，将文件中的 `control_mode` 改成 `pid`，输出目录改成 `runs/research-pid`。对照接触模型时只改 `contact_model` 和输出目录。保持初态、波浪种子、传感配置、时钟和驱动参数相同。闭环运行后，各自轨迹和观测可以分化。归档 `config.json` 的 `resolved_config` 中可核对 `scenario.contact_model`、`controller_id`、`scenario.observation_mode` 以及研究组的 `control_protocol`。

研究控制器接收带时间戳的机体状态、四轴转速、湿干开关、当前参考和已发指令。浮力、附加质量和旋翼负载由控制侧按名义参数估算。[`load_aware`](amphisim/control/load_aware.py) 融合名义桨盘几何（4 环 × 12 点）和轴速信息，不读取真实载荷权重或局部水面。仿真器按控制周期发令，两个控制时刻之间保持占空比。采样周期、延迟和有效期可在 `limited_sensor` 中配置，见[调度时序](docs/control-dispatch.md)。

- **接入新算法**　从[受限控制接口](docs/control-port.md)和[`HoldExample`](amphisim/control/registry.py)开始。`hold_example` 只保持已有占空比，用于检查接线。仅替换上层控制律时，按 [`PriorityLaw.request` 接口](amphisim/control/policies.py)实现新控制律，传给 `LoadAwarePolicy`。
- **阅读历史资料**　旧报告中的 Legacy/W、Shallow、C3 分别对应 `hub_curve`（带记忆）、`disk_shallow` 和 `load_aware`。[早期控制器示意图](docs/C3-controller.png) · [PDF](docs/C3-controller.pdf)
- **解读试验**　[受限观测对照](docs/controller-comparison.md)的 8 对试次中，16 次求解器健康检查均通过，14 次满足任务判据。两种接触模型下，倾斜出水的 PID 试次均未满足背景面穿越判据。部分轨迹和峰值对数值细化敏感，任务通过率不能用于认定模型的实物精度。

## 双向回放

在仓库根目录对上面从零启动、正常结束的研究组 `full` 归档执行以下命令。两条命令都不需要图形桌面。

```bash
python -m amphisim.replay_inputs control runs/research-exit
python -m amphisim.replay_inputs plant runs/research-exit --resources .
```

- `control` 将归档中的决策帧交给独立控制器，比较四路已发占空比及末帧诊断。
- `plant` 从首令前状态启动仿真器，用归档指令推进物理模型，核对轨迹、转速、载荷和电气量。`--resources .` 指向含有 `configs/` 和 `data/` 的项目根目录。

返回的 `passed` 表示回放是否一致，`valid_prefix` 表示连续匹配的帧数。原场景的任务成败另见 `assessment.json`。默认场景的三维回放只需普通完整归档。双向验证还需要 `config.json` 中的 `replay_input` 和配套文件，旧记录或精简归档可能缺少这些输入。详见[检查点与回放](docs/control-input-replay.md)。

## 参数设置

[simulation.json](simulation.json) 控制仿真，[replay.json](replay.json) 控制回放。两份文件中的 `_说明` 供阅读，程序会跳过它。请编辑顶层实际字段。**相对路径以各自 JSON 文件所在目录为准**，将配置移入子目录也会改变相对输出位置。

1. `scenario` 对应 [configs/scenarios/](configs/scenarios/) 下不带 `.json` 的文件名。要沿用场景自带的水面，删除顶层 `environment` 和 `water_surface` 两项。仅修改默认配置的 `scenario` 会保留原来的波谱设置，悬停场景要求静水。
2. `environment` 选择[环境文件](configs/environments/)，`water_surface` 进一步覆盖水面参数。更换波型时，整组替换水面字段，避免混入上一种波型的参数。
3. `reference`、`timing`、`recording` 等按字段覆盖场景设置。最终生效的数值可以在归档 `config.json` 的 `resolved_config` 中查看。

| 字段 | 默认示例 | 如何调整 |
| --- | --- | --- |
| `water_surface.significant_height_m` | 0.1 m | 波谱的有效波高。规则行波用 `amplitude_m` 指定振幅 |
| `water_surface.period_s` / `depth_m` | 0.8 s / 1 m | 波浪周期与水深 |
| `water_surface.direction_deg` / `seed` | 35° / 15 | 调整波向或更换随机种子。比较控制参数时，保持波浪参数与种子相同 |
| `reference.initial_z_m` / `target_z_m` | −0.4 / +0.4 m | 世界系 Z 轴向上。出水目标高于初始值，入水相反，悬停两者相等 |
| `reference.reference_start_s` / `reference_duration_s` | 2 / 5 s | 参考运动开始时刻和持续时间。总时长要覆盖完整运动，并留出观察稳定过程的时间 |
| `timing.dt_s` / `control_period_s` | 0.001 / 0.001 s | 物理步长和控制周期。控制周期必须是步长的正整数倍 |
| `timing.duration_s` | 10 s | 总时长必须为物理步长的整数倍 |
| `recording.level` | `full` | 完整回放用 `full`，只需轨迹时用 `trajectory`，仅保存摘要时用 `summary` |
| `recording.plots` | `false` | 设为 `true` 可在仿真结束时绘图。保留完整记录也能稍后导出 |
| `output_root` | `runs/json` | 每次运行在其下新建带随机后缀的子目录 |

修改物理参数、控制器或波浪后，需要重新运行仿真。只改视角、透明度、导出帧率或播放速度时，直接回放已有归档即可。

### 归档与磁盘空间

批量筛选前，可先用单次摘要模式检查任务与物理判据。在根目录新建 `screen.json`，保留场景的原始环境和时钟。

```json
{
  "scenario": "spectrum_coupled_exit",
  "recording": {"level": "summary", "plots": false},
  "output_root": "runs/screen"
}
```

```bash
python -m amphisim.six_dof --config screen.json
```

`summary` 不保存逐步时程。`trajectory` 保留轨迹子集。需要逐桨载荷、三维回放或双向验证时，按原配置重跑为 `full`。`runs/` 由本地运行生成，GitHub 仓库不包含历史试验归档。保留需要复查的完整目录，避免只删其中的 `history.npz` 或 `wake_grid.npz` 后继续把它当作可回放归档。

## 更换电机和螺旋桨

默认[整机配置](configs/vehicles/quad_x_1400.json)的干质量为 1.4 kg。[动力配置](configs/propulsion/drive_7in.json)采用 1100 rpm/V、单路 30 A 限流、16.8 V 开路电压和 0.015 Ω 共享供电内阻。这些是模型输入。当前默认供电模型没有按电池容量、放电倍率、荷电状态或温度推算放电曲线。

**只换电机、保留原桨**，重点测量电机与电调的电气特性，以及装桨后的转速响应。**换了桨叶**，还要在空气中和完全浸水时分别测出推力曲线 `T(rpm)` 和负载扭矩曲线 `Q(rpm)`。只有“油门–拉力”表时，无法区分电机转速变化和桨叶负载变化，也无法确定轴上的阻力矩。

> **当前版本的接入范围**
>
> 原桨配新电机可以通过 JSON 配置接入。默认的 [静态桨表](configs/calibrations/static_reference_v1.json) 是 7×4.5 英寸双叶桨的 BEMT 理论计算结果。[加载器](amphisim/calibration/build_tables.py) 校验桨型、几何参数、流体属性、转速网格和数据摘要。新桨的实测表需要增加对应的加载逻辑，直接替换参考表或把 CSV 放进 `data/` 都不会自动生效。

### 1. 测量单桨静态推力与负载扭矩

目标是在无外加来流的条件下，分别取得空气和深水中的 `T(rpm)`、`Q(rpm)` 四条稳态曲线。用**实际机械转速**作为横轴。指令相同，桨叶在两种介质中达到的转速可能相差很大。各自确定工作范围、测点和传感器量程，原表的 0–40000 rpm、100 rpm 间隔只描述理论计算网格。

**准备台架。** 固定单电机测功台，安装防护罩和远程停机装置。按桨、电机、电调和台架各自的额定限制设定保护。水下试验使用适合浸水的部件，非防水电气设备保持干燥，市电侧使用适用的漏电保护。断电后再调整桨或测量机构。[台架防护示例](https://cdn.tytorobotics.com/Documents/Manuals/Series%201520_1580_1585%20-%20Enclosure%20V3%20-%20User%20Manual.pdf) · [潮湿环境用电防护](https://www.osha.gov/sites/default/files/publications/OSHA3286.pdf)

| 测量量 | 安装与标定 | 记录要点 |
| --- | --- | --- |
| 机械转速 | 用编码器或光电转速计核对每转脉冲数。电调若输出电转速，按电机极对数换算后交叉核验 | 低速下延长计数窗或测相邻脉冲间隔。同步记录时间戳 |
| 轴向推力 T | 沿桨轴布置拉压力传感器，用已知载荷多点标定。若仪表显示 gf，乘 0.00980665 换算为 N | 在空气及每个浸没深度下分别停桨调零，试验结束复测零点。检查桨流对支架的作用 |
| 负载扭矩 Q | 使用轴扭矩传感器，或让电机定子通过力臂压在测力传感器上。反扭矩大小为 `Q = F_perp × L`，力用 N，轴心至测力点的距离用 m | 用已知砝码和力臂双向、多点标定。分别施加纯轴向力和纯扭矩，检查两通道串扰及线缆牵拉 |

例如，0.10 m 力臂上的垂直力为 0.06 N 时，扭矩仅为 0.006 N·m。选量程时用预计最小载荷核对分辨率和零漂。通过空载对照确认测量位置包含哪些轴承、密封或支架损耗，只扣除已辨识的台架附加载荷。电输入功率还包含电机和电调损耗，直接用它除以角速度会把损耗计入桨叶阻矩。只有电流数据时，将推算的 Q 单列为估计值，保留实测扭矩为空。

**分别扫速。** 两种介质都从低负载开始，在悬停、配平和常用工作点附近加密。第一轮可按每种介质 20–30 个工作点、每点 3–5 次独立重复设计，包含升速和降速两个方向。根据量程、温升和重复性调整。

- **空气**　远离地面、墙面和回流区域。改变边界距离后复测几个代表点，确认支架和环境的影响。
- **水下**　整桨完全浸没后，在几个固定转速下逐步增加浸深，检查侧壁、池底距离和循环流影响。待水体恢复后再重复。继续增加浸深时，T 和 Q 的变化都落入测量不确定度内，才选作深水基准。单独标记吸气、空化迹象、失步和限流段。

测试方法可参考 [UIUC 小型螺旋桨试验](https://m-selig.ae.illinois.edu/props/propDB.html) 和 [ITTC 螺旋桨敞水试验规程](https://www.ittc.info/media/8025/75-02-03-021.pdf)。

### 2. 从原始记录提取稳态工作点

按试验编号保存原始时间序列、传感器标定记录、桨型与旋向、电机和电调型号、电池荷电状态、介质温度及水箱尺寸。下面两份 CSV 是建议的离线记录格式。原始文件保留传感器读数和符号，另存校准后的同步数据。缺测留空。

```csv
trial_id,time_s,medium,command,duty,bus_V,esc_input_A,pack_A,rpm,thrust_N,torque_Nm,hub_z_m,surface_z_m,temperature_C,flags
```

`command` 为控制指令，在试验记录中注明协议与单位。`duty` 仅在能取得电调实际占空比时填写，范围 0–1。`esc_input_A` 是单路电调的直流输入电流，`pack_A` 是电池总电流。若能测相电流，另存采样位置、相别和峰值或有效值定义。高度在同一坐标系中向上为正。

1. **校正与同步。** 按标定关系换算单位，扣除对应工况零点和已确认的台架偏差，校正通道时间差。保留异常标记与剔除原因。按传感器带宽及转速脉冲频率选择采样率和抗混叠滤波。
2. **截取稳态段。** 跳过升降速瞬态，待转速、T 和 Q 均无持续漂移后取窗。可先取 3–5 s，低速时延长至覆盖足够多的完整转数。初筛可用窗口标准差与均值绝对值之比，转速 ≤1%、T ≤3%、Q ≤5%。接近零载荷时改用由零漂与标定误差确定的绝对阈值。这些是试验起点，最终按测量能力和用途定限。
3. **按独立试次统计。** 每个稳态窗口先算均值和标准差，再对同一工作点的各次均值计算重复性。分别检查上扫、下扫的差异。将完整的独立试次留作验证，同一次采集的相邻样本归入同一组。

每个稳态窗口保存一行，`medium` 填 `air` 或 `water`。区间起止时间用于回查原始波形。

```csv
trial_id,medium,sweep,start_s,end_s,rpm_mean,rpm_std,T_mean_N,T_std_N,Q_mean_Nm,Q_std_Nm,flags
```

### 3. 整理四条曲线并核对接入条件

**先保留两套独立转速网格。** 按实际转速排序，分别记录各介质、各载荷的有效范围、缺测区间和数据来源。用实测点、区间内插值、模型外推、未知四类标记区分来源。对非零转速，可用 `n = rpm / 60`、介质密度 `ρ` 和桨直径 `D` 计算 `CT = T / (ρ n² D⁴)`、`CQ = Q / (ρ n² D⁵)`，检查突变及单位错误。保留有重复试验支持的真实变化。

例如，空气实测 500–12000 rpm，水下实测 50–800 rpm，两者同时有实测覆盖的区间仅为 500–800 rpm。在 6000 rpm 查询水中 Q 属于域外估计。若该项参与混合载荷，应报告其影响。缺少可靠补算依据时，将该工况标为待验证，避免填零或沿用末点。

**当前运行时格式。** [StaticTable](amphisim/propeller/static_map.py) 使用共同网格。下面列出数组字段，参考 JSON 中每个字段对应一个等长数组。

```csv
rpm_grid,thrust_air_N,thrust_water_N,torque_air_Nm,torque_water_Nm
```

- 至少两个节点，全部数值有限且非负。首行转速、推力、阻矩均为零。若零点来自静止流体边界条件，单独注明。按旋向和传感器正方向统一为正向推力及负载阻矩大小。
- 转速和两列推力均须严格递增，供控制器反查。推力回落时先检查标定、吸气和限流，确认后划定可反查的单调工作区间。保留原始回落段。扭矩列允许非单调。
- 在有效范围内比较转速线性和转速平方线性插值。按介质、T/Q 和工作区间分别计算留出试次的平均绝对误差与最大绝对误差，单位为 N 和 N·m。记录最差点的转速。按预先确定的误差预算选型，另查正查推力再反查转速的误差。
- **新桨接入仍需开发。** 为实测表单独分配 ID，在[标定加载器](amphisim/calibration/build_tables.py)和[模型装配入口](amphisim/simulation/build.py)增加读取、来源与有效域校验，保留原 BEMT 表的校验。若继续用共同网格，逐列标明补算依据和范围，复核控制器反查与对象正查。现有 CSV 不能直接加载。

### 4. 辨识电机、电调与供电参数

| 试验 | 采集与处理 |
| --- | --- |
| 无桨空载、已知负载 | 在多组母线电压和指令下同步测转速与电流，结合反电动势和独立电阻测量估计 KV、空载损耗与等效电阻。记录温度和绕组接法，核对电调增益、限流设置和实际触发记录 |
| 装桨加减速 | 保存指令阶跃、转速、驱动扭矩与负载扭矩。根据 `J × 角加速度 = 驱动扭矩 − 负载扭矩 − 其他损耗扭矩` 估计轴系合计惯量。已计入驱动或负载的损耗只计一次 |
| 电池与供电线路 | 在相近荷电状态和温度下测开路电压、带载母线电压与电池总电流。按相同取样时刻用多组负载估计等效内阻，初值可用 `(开路电压 − 母线电压) / 电池总电流`，电流须为正 |

[电机模型](amphisim/motor.py)使用等效绕组电流。仅有电调直流输入电流时，KV、电调增益、绕组电阻和空载损耗可能存在多组拟合解。逐项记录独立测量、拟合或沿用名义值的依据，另用独立阶跃核对升降速时间和电流峰值。

### 5. 选择动力系统和机体

复制 [drive_7in.json](configs/propulsion/drive_7in.json) 为 `configs/propulsion/drive_custom.json`，将顶层 `id` 改成 `drive_custom`。下表列出要填写的字段及其单位。保留模板中的其余结构。

| 配置位置 | 字段与含义 |
| --- | --- |
| `motor.params` | `kv_rpm_per_V` 转速常数（rpm/V），`winding_resistance_ohm` 等效绕组电阻（Ω），`no_load_current_A` 空载电流（A） |
| `motor.params` | `shaft_inertia_kg_m2` 装桨轴系转动惯量（kg·m²），换桨后也要重新核对。`esc_gain` 电调等效电压增益（大于 0 且不超过 1），`current_limit_A` 单路电流上限（A） |
| `battery.params` | `open_circuit_voltage_V` 开路电压（V），`battery_resistance_ohm` 共享供电等效内阻（Ω） |
| `propeller.params` | `D` 直径（m），`P` 螺距（m），`B` 叶片数，`BAR` 所有叶片面积之和与桨盘面积之比，`hubR` 桨毂半径与桨半径之比 |
| `propeller.params` | `kCal` 为 BEMT 推力与扭矩的缩放系数，`band_m` 为水面过渡带半宽（m）。这两项需结合模型标定，不能从桨的尺寸直接读出 |

复制 [quad_x_1400.json](configs/vehicles/quad_x_1400.json) 为 `configs/vehicles/quad_custom.json`，将顶层 `id` 改成 `quad_custom`。让四个 `rotors` 中的 `motor`、`propeller` 与动力配置中的 `motor.id`、`propeller.id` 一致，`buses[0].battery` 与 `battery.id` 一致。只换电机时保留原桨 ID 和参数。若整机质量分布或安装位置改变，同步更新 `mass_properties`、桨心位置、推力轴和旋向。

在 [simulation.json](simulation.json) 顶层加入下面两个字段，与 `scenario` 同级。使用新桨时，先完成第 3 节所述的实测表加载与装配扩展。

```json
{
  "vehicle": "quad_custom",
  "propulsion": "drive_custom"
}
```

### 6. 核对跨介质修正和归档

**跨介质试验单独保存。** 分方向记录出水、入水时的桨心高度、当地水面高度、穿越速度、机械转速、T、Q 和电气量，保留穿越前后的稳定段。令 `R = D / 2`，无量纲净空为 `(hub_z_m − surface_z_m) / R`。

- **出水**　[现有图线复算](amphisim/calibration/fit_exit.py)对 T 和 Q 分别按 `(载荷 / 深水参考载荷) × (深水参考转速 / 当前转速)²` 归一化。使用正转速和有效的非零深水参考载荷，核对平方近似的适用范围。拟合新曲线时还要核对[运行时的弗劳德数缩放](amphisim/propeller/exit.py)。[样本格式](data/measurements/figure_samples.csv) · [出水曲线](configs/calibrations/exit_reference_v1.json)
- **入水与近水**　独立核对[入水模型](amphisim/propeller/entry.py)。近水试验在多个固定转速下改变桨心到背景水面的距离，保留远离水面的对照。按[近水标定表](configs/calibrations/near_water_bai_v1.json)整理系数矩阵，行对应转速，列对应相对高度。沿用其他桨型的出水和近水曲线时，注明跨桨型误差未知。

**接入后验收。** 运行 `python -m amphisim.six_dof`，使用 `full` 归档逐项核对。

1. 在 `config.json` 检查 `vehicle_id`、`propulsion_id` 和 `resolved_config` 下的 `propulsion_sides`、`drive_source`、`static_table`、`exit_curve_source`、`near_water_source`。核对实际参数、桨表 ID 及摘要。若仍显示 `static_reference_v1`，本次运行使用原理论表。
2. 在 `history.npz` 用 `rpm`、`T`、`Q` 核对对应工况的载荷。`Q` 对应当前轴速采用的阻矩，`step_load_torque_Nm` 用于离散推进。检查 `rpm_clipped` 和 `target_thrust_clipped`，另按介质核对实测覆盖范围。未触发表格裁剪的点仍可能超出实测范围。
3. 用 `I` 核对模型等效绕组电流，用 `Ibat` 和 `bus` 核对电池总电流与母线电压。先检查空气与水下配平、限流和转速响应，再用独立穿越记录比较推力峰值、扭矩和过水时刻。缺少对应试验时，标明尚未验证。

## 导出图片和视频

在根目录创建 `export.json`。以下配置会选取 `runs/json` 中最新的完整可回放记录，无需打开窗口即可生成静态图和视频。视频在同一画面中展示三维运动和四桨推力。

```json
{
  "output_root": "runs/json",
  "window": false,
  "plots_dir": "runs/export01/plots",
  "combined_video": "runs/export01/sync.mp4",
  "fps": 12,
  "speed": 1.0
}
```

```bash
python -m amphisim.visualization.replay --config export.json
```

- `plots_dir` 下的 `trajectory.png`、`time_series.png`、`control_history.png` 分别展示轨迹、状态时序和控制历史。
- 只需三维视频时，把 `combined_video` 换成 `video`。如需两种视频，可同时设置两个不同的 `.mp4` 路径。首页动图额外叠加了高度曲线。
- `fps` 控制视频帧率，`speed` 控制播放速度。导出 10 s 的记录时，`speed: 0.5` 对应约 20 s 的视频。
- 要锁定某次结果，将 `"output_root": "runs/json"` **替换**为 `"run_dir": "本次的 output_dir 路径"`。两个字段只保留一个。
- 关闭窗口时至少保留一项导出。程序会保护已有输出，再次导出可把路径中的 `export01` 改成 `export02`。

## 读取结果

一次完整的默认仿真会在 `output_dir` 下生成以下文件。移动或共享回放数据时，请保留整个目录。

| 文件 | 用途 |
| --- | --- |
| `config.json` | 生效配置、波浪分量、时间步长、坐标约定和数据字段说明 |
| `assessment.json` | 场景判据、稳定性和各桨穿越时刻。`crossings.background` 基于背景水面，`crossings.local` 基于局部水面 |
| `metrics.csv` | 按指标、单位、数值和通道整理的汇总数据 |
| `history.npz` | 时间序列，如世界系位置、机体姿态、转速和各桨推力 |
| `wake_grid.npz` | 动态尾流场景完整回放使用的网格记录 |
| `initial_checkpoint.json` | 初始状态快照 |

研究组完整归档另有 `control_start.json`、`control_frames.npz`、`control_terminal.json` 和 `plant_start.json`。需要继续验证时将它们与 `history.npz`、`config.json` 一起保留。

读结果时，先看 `status`、`solver_healthy`，再看 `assessment.json` 的 `evaluation`。其中 `physics` 检查已定义的物理约束，`domains` 标明数据覆盖，`mission` 评价任务。单次仿真中 `convergence.status` 可为 `not_assessed`，需要另做步长、盘点细化才能评价收敛。

**提取某一时刻的高度和推力**。在终端执行下面的命令，粘贴仿真输出的目录路径，读取距 4.2 s 最近的样本。示例针对默认场景的完整归档。

```bash
read -r -p "output_dir: " RUN_DIR
python - "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
config = json.loads((run / "config.json").read_text(encoding="utf-8"))
with np.load(run / "history.npz") as h:
    i = np.abs(h["t"] - 4.2).argmin()
    print(f't = {h["t"][i]:.3f} s, Z = {h["position_world_m"][i, 2]:.3f} m')
    for rotor, thrust in zip(config["rotor_ids"], h["T"][i]):
        print(f"{rotor}  {thrust:.3f} N")
PY
```

当前默认配置（种子 15）的复跑示例，推力单位为 N。旧动图使用另一份记录。

```text
t = 4.200 s, Z = -0.085 m
M1  1.640 N
M2  2.126 N
M3  0.540 N
M4  2.380 N
```

## 批量仿真

要观察不同波浪实现下的运动差异，可固定场景，改变随机种子。以下命令对 `spectrum_exit` 运行两次，最多使用两个工作进程。

```bash
python -m amphisim.simulation.batch --scenario spectrum_exit \
  --seeds 15 16 --workers 2 --output-dir runs/batch01
```

查看 `runs/batch01/trials.csv` 中各次运行的结果，以及 `summary.json` 中的统计信息。批量模式默认记录轨迹，关闭静态绘图。也可传入 `--config-overrides research.json` 选择研究控制器。批量模式仅接受 `trajectory` 和 `full`，上面的研究示例会为每个种子写完整归档，筛选时建议先改为 `trajectory`。要回放感兴趣的某个种子，可在单次仿真中选用相同场景、波浪参数和 `water_surface.seed`，设置 `recording.level` 为 `full` 后重新运行。若批量运行中断，保持代码版本、场景、覆盖配置、种子列表和输出目录一致，在原命令末尾加 `--resume`。

## 验证安装

在仓库根目录运行一次短时空中悬停，检查依赖、场景加载和结果写入。请使用新的输出目录。

```bash
python -m amphisim.six_dof --scenario hover --duration 0.1 --output-dir runs/install-check
```

终端输出的 `status` 应为 `complete`。这项检查仅确认仿真可以运行。开发用的 `tests/` 测试套件仅保存在本地，历史验证报告中的单元测试命令需要该套件。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| `No module named amphisim` | 确认已激活 `amphisim` 环境，并在含 `simulation.json` 的仓库根目录使用 `python -m` 启动 |
| `--config cannot be combined with other options` | 选用 JSON 配置或命令行参数中的一种。使用 `--config` 时将其他设置写入配置文件 |
| 回放显示了另一次运行 | 核对终端的 `Archive:`。自动查找会跳过未完成或无法回放的归档，改用 `--run-dir` 指定本次目录 |
| `no complete replay-capable archive` | 核对两份 JSON 的输出根目录，确认仿真已完成且记录级别为 `full` |
| 没有弹出窗口 | 确认有图形桌面和可交互的 Matplotlib 后端。远程无桌面时使用 `window: false` 并指定导出路径 |
| `output already exists` | 更换导出目录或文件名。静态图目录和视频路径都需要是新路径 |

更多操作见 [仿真与回放说明](REPLAY.md)。如果想修改模型，可以从[控制器与推力分配](amphisim/control/)、[水面与尾流](amphisim/environment/)、[机体水动力](amphisim/hydrodynamics/)和[旋翼模型](amphisim/propeller/)开始阅读。
