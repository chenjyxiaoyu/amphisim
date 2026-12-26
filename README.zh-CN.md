# AmphiSim · 水空跨介质四旋翼仿真

[English](README.md) · **简体中文**

用 Python 模拟四旋翼在静水或波浪中的出水、入水和悬停。运行后可以回放三维轨迹，查看每副桨的推力和附近的水面。

![四旋翼在波浪中出水的回放示例](docs/amphisim.gif)

[快速开始](#快速开始) · [切换场景](#切换场景) · [修改控制器](#修改控制器) · [修改整机重量](#修改整机重量) · [更换螺旋桨](#更换螺旋桨) · [代码框架与理论依据](#代码框架与理论依据)

## 快速开始

在 Linux 上安装 Conda 后，打开终端执行以下命令。已有代码和环境时，进入仓库根目录并执行 `conda activate amphisim` 即可。

```bash
git clone https://github.com/chenjyxiaoyu/amphisim.git
cd amphisim
conda create -n amphisim python=3.12 -y
conda activate amphisim
python -m pip install -r requirements.txt
```

**先跑一次静水出水。** 在包含 `simulation.json` 的目录执行以下两条命令。第一条生成结果，第二条打开这次仿真的三维回放。

```bash
python -m amphisim.six_dof --scenario still_exit --output-dir runs/exit01
python -m amphisim.visualization.replay --run-dir runs/exit01
```

- 终端单行显示进度和预计剩余时间，写入归档时显示 `Saving results...`。结束后两行分别为 `Run`（运行状态）和 `Output`（归档路径）。再次运行时，请在两条命令中换一个目录名。
- 用 `--format table` 或 `--format json` 指定输出格式。标准输出接管道或重定向时默认输出 JSON。 表格模式下完整运行返回退出码 0。JSON 模式继续按场景判定返回退出码。
- 回放窗口初始暂停，左栏显示三维场景，右栏显示世界 XY 俯视图。按 **空格** 播放或暂停，拖动 **Time** 定位，按 **C** 跳到首次局部面穿越。
- **G**（推力）、**W**（波面）只切换右栏，重复按当前面板的键可返回俯视。**P**（投影）、**S**（水面截线）只改变左栏。纯空气回放隐藏水面控件。
- `replay.json` 的 `target_fps` 是窗口请求上限（默认 60，范围 1–120），绘制耗时较长时两栏共同跳帧。`fps` 只控制视频导出（默认 24）。
- 无桌面环境可用 `python -m amphisim.visualization.replay --run-dir runs/exit01 --plots-dir runs/plots01` 导出图片。更多选项见[回放与视频导出](REPLAY.md)。

有桌面环境时，也可以运行 `python -m amphisim.interactive`，选择场景后点击 **Run**，完成后点击 **Replay**。

## 切换场景

将上面命令中的 `still_exit` 换成下表中的场景名。使用 `--scenario` 时直接加载[场景预设](configs/scenarios/)，跳过 `simulation.json` 中的自定义设置。

| 想看什么 | 场景名 |
| --- | --- |
| 空中悬停 | `hover` |
| 静水出水、入水 | `still_exit`、`still_entry` |
| 倾斜出水 | `attitude_priority_inclined_exit` |
| 规则行波出水 | `travel_exit` |
| 综合波谱出水 | `spectrum_coupled_exit` |

**要调整波浪或使用自己的机体配置**，编辑 [simulation.json](simulation.json) 后直接运行以下命令。

```bash
python -m amphisim.six_dof
python -m amphisim.visualization.replay
```

默认运行 10 秒综合波谱出水。可改 `water_surface.significant_height_m`（有效波高，米）、`period_s`（周期，秒）和 `seed`（随机种子）。如果改用静水等其他场景，请同时删除顶层的 `environment` 和 `water_surface`，让新场景使用自己的环境。

从终端的 `Output` 行获取归档路径。默认回放会从 `runs/json/` 打开最新的完整归档。综合波谱场景完整记录一次约占 800 MiB。只看摘要可将 `recording.level` 改为 `summary`，需要三维回放时用 `full`。

## 修改控制器

### 切换算法和调参

[静水出水预设](configs/scenarios/still_exit.json)使用理想观测的 `pid`，[综合波谱出水预设](configs/scenarios/spectrum_coupled_exit.json)使用受限观测的 `load_aware`。比较算法时，先让两者在同一场景、同一观测条件下运行。

在仓库根目录新建 `control-run.json`，复制以下完整配置。它从 `still_exit` 继承机体、参考轨迹和仿真时长，独立于 `simulation.json`。

```json
{
  "scenario": "still_exit",
  "control_protocol": "research_v1",
  "control_mode": "load_aware",
  "observation_mode": "limited",
  "limited_sensor": {"period_s": 0.001, "delay_s": 0.0, "max_age_s": 0.008},
  "timing": {"dt_s": 0.001, "control_period_s": 0.001},
  "control": {"kp_per_s2": 8.0, "kd_per_s": 5.0, "ki_per_s3": 2.0},
  "recording": {"level": "full", "plots": false},
  "output_root": "runs/control"
}
```

```bash
python -m amphisim.six_dof --config control-run.json
```

先记录终端 `Output` 行的路径，再只把 `control_mode` 改为 `"pid"`，重复同一命令。每次都会在 `runs/control/` 下创建新目录。保留 `research_v1` 和 `limited`，让两个控制器都通过受限接口接收观测。

| 想调整什么 | 在哪里改 |
| --- | --- |
| 高度跟踪 | 在 `control-run.json` 的 `control` 中，`kp_per_s2` 对应高度误差，`kd_per_s` 对应垂向速度误差，`ki_per_s3` 对应高度误差积分。可先只把 `kp_per_s2` 从 8 改为 9，观察超调和稳定时间。 |
| 控制频率 | `timing.control_period_s` 必须为物理步长 `dt_s` 的正整数倍。保持 1 ms 步长，改控制周期为 `0.005` 即 200 Hz，两次更新之间保持上次指令。 |
| 姿态响应 | [configs/controller.json](configs/controller.json) 是共享配置。`pid` 用 `attitude_kp`、`attitude_kd`，`load_aware` 用 `priority_attitude_kp`、`priority_attitude_kd`，三项依次对应机体 X、Y、Z 轴。 |
| 水平位置保持 | 在运行配置顶层加 `"horizontal_position_hold": true`。`pid` 使用场景的 `position_control`，`load_aware` 使用共享配置中的 `priority_xy_pid`（顺序为 P、D、I）和 `priority_tilt_deg`。 |

内置控制器的 `controller_params` 只接受空对象，可直接省略。改动共享配置会影响其他场景，做对照前请记录原值。

### 接入自己的算法

直接修改现有算法时，PID 从 [AirPID.compute()](amphisim/control/controller.py) 入手，`load_aware` 的上层控制律从 [AttitudePriority.request()](amphisim/control/attitude_priority.py) 入手。若要改下层逻辑，分别查看[旋翼负载估计](amphisim/control/load_aware.py)、[推力分配](amphisim/control/allocation.py)和[占空比反查](amphisim/control/command.py)。

**只改上层控制律**时，可复用 `load_aware` 的负载估计、推力分配和占空比反查。先注册一个与原算法输出一致的副本，再逐步修改它。

<details>
<summary>展开查看可运行的 my_load_aware 示例</summary>

在 [registry.py](amphisim/control/registry.py) 的 `RESEARCH_CONTROLLERS = MappingProxyType({` **之前**加入以下代码。所需的类和函数已在文件中导入。

```python
class MyLaw:
    def __init__(self, base):
        self.base = base

    def request(self, observation, reference, state, dt, *, buoyancy_N, added_mass_kg):
        demand = self.base.request(
            observation, reference, state, dt,
            buoyancy_N=buoyancy_N, added_mass_kg=added_mass_kg,
        )
        return demand


def make_my_controller(setup, params):
    args = setup.load_aware_arguments()
    args["law"] = MyLaw(args["law"])
    return LoadAwarePolicy(**args)
```

在同一文件的 `RESEARCH_CONTROLLERS` 字典**内部**添加一项，保留原有条目。

```python
    "my_load_aware": Registration(
        1, 1, LoadAwareState, empty_parameters, make_my_controller,
        encode_state, decode_load_aware, 0.008, load_aware_status,
    ),
```

将 `control-run.json` 的 `control_mode` 改为 `"my_load_aware"`，用相同参数重新运行。先确认与 `load_aware` 的四路指令一致，然后修改 `MyLaw.request()`。参考 [AttitudePriority.request()](amphisim/control/attitude_priority.py) 返回完整的 `Demand`，包括总推力（N）、机体系力矩（N·m）和分配后更新积分所需的状态。调用顺序见 [LoadAwarePolicy](amphisim/control/policies.py)。

把下面两条路径分别换成原版和副本的输出目录，在仓库根目录用 Python 检查四路指令。修改控制律后，允许两组指令出现差异。

```python
from pathlib import Path
import numpy as np

def duties(run):
    with np.load(Path(run) / "history.npz") as history:
        return history["duty"]

a = duties("runs/control/still_exit_BASE")
b = duties("runs/control/still_exit_CUSTOM")
np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
print("Commands match")
```

</details>

**整套替换**时，参考 [HoldExample](amphisim/control/registry.py) 实现 `initial_state(initial_duty, start_s)` 和 `compute(frame, state)`。前者初始化控制器状态，后者从 [ControlFrame](amphisim/core/control_port.py) 读取参考、机体观测、轴速（rad/s）、湿干开关和上一指令，返回 `Decision(duty, next_state)`。按 `config.json` 的 `rotor_ids` 顺序输出四个 0 到 1 的电调占空比。用新名称注册工厂、参数校验和状态编解码函数。`hold_example` 只保持指令，适合检查接口。

### 验证修改结果

打开本次输出的 `config.json`，核对 `resolved_config.controller_id`、`resolved_config.scenario.control` 和 `runtime.control_period_s`。比较两次运行的 `assessment.json` 中的穿越时刻和任务判定，以及 `history.npz` 中的高度（`position_world_m[:, 2]`）、转速（`rpm`）和四路指令（`duty`）。

用下面的命令检查当前算法能否根据已记录的观测重现指令。将路径换成本次 `Output` 行的路径，保留 `full` 归档。回放通过表示指令可复现，控制效果还需结合轨迹判断。

```bash
python -m amphisim.replay_inputs control runs/control/still_exit_XXXXXXXX
```

## 修改整机重量

称量装好电池、桨叶和载荷的整机，机身不带水。默认 **1.4 kg 已含电池**。例如整机称重 1500 g，按以下步骤设置为 1.5 kg。

1. 复制 [quad_x_1400.json](configs/vehicles/quad_x_1400.json) 到同一目录，命名为 `quad_custom.json`。
2. 在副本中把顶层 `id` 改为 `"quad_custom"`，将 `mass_properties.dry_mass_kg` 改为 `1.5`。保留其他字段。
3. 在 [simulation.json](simulation.json) 的 `scenario` 同级添加 `"vehicle": "quad_custom",`，运行 `python -m amphisim.six_dof`。打开本次结果中的 `config.json`，确认 `vehicle_id` 为 `quad_custom`。

只改质量适合估算增重的影响。若移动了电池或增加偏置载荷，还需核对重心 `center_of_mass_mount_m` 和转动惯量 `inertia_com_kg_m2`。密封外形不变时，保留原排水体积 `hull.displacement_m3`。删除自定义的 `vehicle` 字段即可恢复场景默认机体。

## 更换螺旋桨

**当前版本固定使用 7×4.5 英寸双叶桨的空气和水中 BEMT 理论表。** 程序会校验桨型和表格内容。仅修改桨叶尺寸或覆盖原表会触发校验错误，暂不支持直接导入实测 CSV。

在 [drive_7in.json](configs/propulsion/drive_7in.json) 的 `propeller.params` 中核对桨叶规格。英寸乘以 0.0254 换算为米。

| 桨叶规格 | 字段 | 当前值 |
| --- | --- | --- |
| 直径 | `D` | 0.1778 m（7 英寸） |
| 螺距 | `P` | 0.1143 m（4.5 英寸） |
| 叶片数 | `B` | 2 |

换用其他桨型时，请先准备新桨的尺寸，以及空气和完全浸水两组静态数据。每组记录**实际转速（rpm）、单桨推力（N）、负载阻矩（N·m）**。分别保留两组的有效转速范围，水中缺测点不能用空气数据填充。

接入新桨还需在[桨表加载器](amphisim/calibration/build_tables.py)和[模型装配入口](amphisim/simulation/build.py)注册新表，并让机体四个 `rotors` 的 `propeller` 与新动力配置的 `propeller.id` 一致。运行后查看 `config.json` 中的 `resolved_config.static_table.id`。若仍为 `static_reference_v1`，说明使用的仍是原桨理论表。

## 代码框架与理论依据

<details>
<summary>展开查看闭环框架图、各模块的计算方法与论文依据，以及一次逐桨出水实例</summary>

**为什么桨心已出水，推力还在变化？** 一副桨先离水时，阻矩会改变，电机随之加减速。四桨推力的差异又会使机体倾斜，改变下一步各桨的浸深。四台电机还共用一块电池，一路电流的变化会影响其余三路的可用电压。

下图以默认的[综合波谱出水](configs/scenarios/spectrum_coupled_exit.json)为例。实线表示主要计算依赖，虚线表示结果的后续用途。读代码可先看负责推进时间的 [run.py](amphisim/simulation/run.py)，再看安排单步计算的 [step.py](amphisim/simulation/step.py)。

```mermaid
flowchart TD
    A["场景装配与配平"] --> S["第 k 步的机体、轴速与水面状态"]
    S --> G["几何与水面采样"]
    G --> H["机体水动力"]
    G --> P["逐桨接触与载荷"]
    G -->|湿干开关| O["传感采样与延迟"]
    S -->|机体与轴速| O
    O --> C["控制更新或保持指令"]
    R["参考轨迹"] --> C
    C -->|四路占空比| M["共享母线与轴系"]
    P -->|Q| M
    P -->|T| B["六自由度动力学"]
    H --> B
    M -->|反力矩| B
    B --> N["校验并记录第 k 帧"]
    M -->|下一步轴速| N
    P -->|尾流与记忆| N
    N -->|提交下一状态| S
    N -.-> D["评估与回放"]
```

**同一帧里，先有实际转速，再有新指令。** 第 k 帧用当前轴速计算推力 T 和负载阻矩 Q。新指令在本步影响电流和轴反力矩，更新后的轴速在下一帧参与推力计算。分析滞后时，请区分目标转速 `command_rpm` 和实际转速 `rpm`。

**修改代码时从哪里入手？** [RunState](amphisim/simulation/state.py) 保存每步之间传递的机体状态、水面和控制器记忆。试新控制律时，改[注册的控制策略](amphisim/control/registry.py)，保持物理模型不变。研究过水载荷时，切换 `contact_model`，固定控制器。[标定工具](amphisim/calibration/)负责离线准备和检查曲线，保证不同试次能复用同一份桨表。

### 1. 从配置到初始状态

[命令行](amphisim/six_dof.py)、[交互界面](amphisim/interactive.py)和[批量试验](amphisim/simulation/batch.py)共用场景配置。[配置解析](amphisim/configuration/resolve.py)合并预设与覆盖项，[模型装配](amphisim/simulation/build.py)绑定机体、动力、控制器和环境，预先加载桨表并生成采样网格。这样每一步只需读已准备好的模型，批量比较也能固定输入。

[初始化](amphisim/simulation/initialize.py)估算首条控制指令之前的轴速和占空比。配平依据是力和力矩平衡。水平、对称的空中悬停要求每桨约承担 `mg/4`，1.4 kg 对应约 3.43 N。涉水时还要计入浮力。[参考轨迹](amphisim/simulation/reference.py)只给控制器目标，实际高度由动力学求解。

### 2. 机体几何、波浪与尾流

- **几何。** [坐标变换](amphisim/core/frames.py)采用世界系 Z 轴向上，四元数按 `w, x, y, z` 排列。[刚体运动学](amphisim/vehicle/geometry.py)将桨心和机身分段从机体系变换到世界系。各点速度包含转动项 `ω × r`，所以质心不升降时，两侧桨心也能一上一下。
- **背景波。** [波谱模块](amphisim/environment/spectrum.py)按线性波理论叠加分量，水深 d、角频率 ω 与波数 k 满足 `ω² = gk tanh(kd)`。默认配置读取[固定的 48 个分量](data/spectrum_48_seed15.json)。改用其他种子时，程序生成新分量并按有效波高归一化。有限水深修正可参考 [Bouws 等的 TMA 谱研究](https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/jc090ic01p00975)。种子固定背景波，飞行路径不同仍会遇到不同的波峰。
- **局部水面。** [水面采样](amphisim/environment/local_surface.py)在背景波上加尾流，得到湿干开关使用的检测面，再加涡坑，得到计算浸没的局部面。[尾流网格](amphisim/environment/wake_grid.py)用下洗产生的等效压头驱动二维阻尼波，让扰动能传播到邻桨。为控制计算量，水粒子速度和加速度沿用背景波。模型不解析破碎浪、卷气和飞溅细节。

### 3. 机身浮力、水动力与携水

[浮力模块](amphisim/hydrodynamics/buoyancy.py)用局部水面的切平面截取各等效椭球，按阿基米德原理在浮心施加向上的浮力 `ρgV`（V 为浸没体积），再按浮心到质心的力臂求矩。因此即使总浮力一样，左右浸没分布不同也会产生不同的横滚力矩。

[机身载荷](amphisim/hydrodynamics/hull_loads.py)按分段相对水速计算二次阻力，计入波浪压力和[附加惯量](amphisim/hydrodynamics/added_inertia.py)。后者描述机体加速时还要带动周围的水。可参照 [Fossen 与 Fjellstad 的六自由度方程](https://www.fossen.biz/publications/1995%20Fossen%20and%20Fjellstad%20JMMS.pdf)和 [Wang 与 Shang 的跨介质四旋翼研究](https://arxiv.org/abs/2507.03869)。分段相加忽略部分流动干扰，阻力系数仍需针对本机核对。

[机身携水](amphisim/hydrodynamics/hull_film.py)按新露出的面积估算带出水量，用指数衰减模拟排水，计入携水质量、重力和拾水动量。[Ashraf 等的圆柱出水实验](https://arxiv.org/abs/2406.16445)观察到早期近似指数排水，后期规律会改变。这里用一个排水时间常数简化短时过程，圆柱试验无法确定本机膜厚。

### 4. 每副桨怎样从空气和水中数据得到载荷

[静态桨表](configs/calibrations/static_reference_v1.json)给出纯空气与完全浸水两端的 T、Q。叶素动量理论沿半径累加轴向力得到推力，累加切向力乘力臂得到阻矩，并用动量平衡约束诱导流。可参考 [Giljarhus 的 BEMT 论文](https://joss.theoj.org/papers/10.21105/joss.02480)。仿真按实际转速[在线插值](amphisim/propeller/static_map.py)，省去逐步求解叶素方程的开销。40,000 rpm 是计算网格上界，水下能否达到该转速还取决于驱动能力。

[过渡计算](amphisim/propeller/transition.py)分别确定推力、阻矩的水中权重 `wT`、`wQ`。[涉水模块](amphisim/simulation/water.py)再叠加近水和液膜修正。同一转速下，每桨的总载荷为

```text
T = T_air + wT × (T_water − T_air) + ΔT_near
Q = Q_air + wQ × (Q_water − Q_air) + ΔQ_near + Q_film
```

这样混合可以保留纯介质端点。加修正前，权重为 0 时取空气值，为 1 时取水中值。为模拟逐渐卸载，模型允许实际采用的权重滞后于目标。滞后是建模假设。即使盘面湿润了一半，推力也未必正好处于两个端点的中间。

| `contact_model` | 如何决定权重 | 依据与局限 |
| --- | --- | --- |
| [桨心曲线 hub_curve](amphisim/propeller/hub_curve.py)（默认） | 出水用参考转速计算弗劳德数 Fr，再根据 Fr 和桨心净空查询缩放后的[卸载曲线](amphisim/propeller/exit.py)，入水考虑通气。耦合模式下，目标归零后仍可短时沿用受桨心高度限制的历史权重。 | [Honts 等的单桨实验](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/free-surface-vortex-dynamics-during-watertoair-amphibious-rotor-transitions/658E6F1F0CAE3C01CB7DB15632A7B7AE)显示涡坑和卸载深度随工况变化。[拟合样本](data/measurements/figure_samples.csv)来自其他桨型，曲线迁移和记忆时间有不确定性。 |
| [桨盘浅浸 disk_shallow](amphisim/propeller/disk_shallow.py) | 默认每桨[采样 4 环 × 12 方位](amphisim/propeller/disk.py)，按局部浸深恢复水动力。推力按半径、阻矩按半径平方加权。所有点净空达到 +5 mm 时，直接接触增量和记忆归零。 | 倾斜时桨尖可能仍在水下，阻矩还受力臂影响。默认恢复深度为一个桨半径，浅浸系数 0.01，幂指数 1。这些是工程假设，静态端点无法确定它们。 |

[近水修正](amphisim/propeller/near_water.py)参考[白兴之等的旋翼试验](https://kqdlxxb.xml-journal.net/article/doi/10.7638/kqdlxxb-2023.0108)，按相对高度和盘载调整 T、Q。[桨叶液膜](amphisim/propeller/blade_film.py)另算附加轴惯量和阻矩。分开记录这两项，便能检查离水后的载荷有多少来自直接接触。异桨试验只能支持效应的存在，本桨的修正幅度仍待测量。

### 5. 观测、控制与分配

[传感器](amphisim/simulation/sensors.py)负责采样和延迟，[调度器](amphisim/simulation/dispatch.py)在控制时刻更新指令，其间保持上一指令。这是采样控制中的零阶保持。默认物理和控制周期均为 1 ms。`research_v1` 通过 [ControlFrame](amphisim/core/control_port.py)提供机体观测、轴速、湿干开关、当前参考和上一指令，隔离仿真器内部的真实水面和载荷。理想 PID 预设可读真实浮力，适合回归检查。

- [PID](amphisim/control/controller.py)用高度误差、累计误差和垂向速度误差求升力需求，再用姿态反馈和混控分到四桨。三项分别用于纠偏、消除持续偏差和抑制超调。
- [load_aware](amphisim/control/policies.py)通过[负载估计器](amphisim/control/load_aware.py)根据历史指令估算电机力矩，按 `Q估计 ≈ 电机平均力矩 − J ΔΩ/Δt` 推算负载，再与位姿推算的静水面接触程度融合。低速或限流时，轴速变化难以区分驱动误差与水阻变化，因此降低这项信息的权重。
- [姿态控制](amphisim/control/attitude_priority.py)将位置需求转成目标推力轴。[推力分配](amphisim/control/allocation.py)和[指令反查](amphisim/control/command.py)求四路占空比。电压或电流不足时，先降低偏航需求，再降总推力，最后才降滚转和俯仰需求。推力方向和优先级思路分别可参考 [Lee 等](https://mleok.science/pdf/LeLeMc2010_quadrotor.pdf)和 [Smeur 等](https://repository.tudelft.nl/file/File_15d75891-ef9a-4639-bf15-78300ea76577?preview=1)。本项目自行实现估计和分级降额，论文中的稳定性结论不能直接套用。

### 6. 共享电源、轴系与六自由度运动

[电机模块](amphisim/motor.py)按 `母线电压 = 开路电压 − 内阻 × 电池电流` 联立求解四路电流，计入反电动势和限流。电池、电调和电机的等效电路可参考 [Dai 等](https://arxiv.org/pdf/1809.02472)。当前用固定开路电压与内阻近似短时供电，未模拟温度和剩余电量导致的放电曲线变化。

轴系按 `J ΔΩ/Δt = 驱动力矩 − 步内阻矩` 推进转动中的桨，步内固定二次阻力系数并求非负转速解，避免数值反转。[载荷装配](amphisim/vehicle/assembly.py)汇总各桨推力、力臂矩、含转子加减速贡献的轴反力矩及机身载荷。[数值求解器](amphisim/backends/numpy_backend.py)按牛顿–欧拉方程联立求解三个平移和三个转动自由度，计入附加惯量，用步中角速度更新四元数并归一化。

### 7. 记录、回放与结果判读

单步先检查母线与刚体方程残差，再[记录当前帧](amphisim/results/recording.py)。写入和回调成功后才提交下一状态，防止输出失败时状态提前一步。[断点](amphisim/simulation/checkpoint.py)还保存控制器、传感队列和介质记忆。[穿越检测](amphisim/results/crossing.py)按逐桨净空变号定位，跨步时线性插值。[三维回放](amphisim/visualization/replay.py)读取归档。输入齐全时，[独立回放](amphisim/replay_inputs.py)可用观测重算指令，或用已发指令重算运动，帮助定位差异。

**用 M1 的两帧数据追踪离水载荷。** 用默认 [simulation.json](simulation.json) 运行综合波谱出水，种子 15，`hub_curve`。在完整归档 `history.npz` 中，查看 M1 的 `height_local_m`、`disk_wet_fraction`、`weight_target`、`weight_used` 和 `T`。权重最后一维的 0 对应推力，1 对应阻矩。默认步长为 1 ms，`weight_used[4500, 0, 0]` 就是 4.500 s 时 M1 采用的推力权重。

| 时刻 | 局部桨心净空 | 盘面湿润比例 | 目标推力权重 | 采用推力权重 | 总推力 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3.850 s | +12.96 mm | 56.19% | 0% | 16.14% | 0.077 N |
| 4.500 s | +74.99 mm | 0% | 0% | 1.75% | 0.387 N |

第一帧桨心已离水，桨盘仍部分湿润。第二帧盘面已干，桨心模型仍保留少量历史权重，轴速从约 116 升至 796 rpm。此时 0.387 N 中约 0.025 N 来自空气端点，0.360 N 来自混合权重，0.002 N 来自近水项。要判断两帧之间桨心是否再浸，应查看整段净空曲线有没有从正值变到负值。单看推力无法确定接触状态。

**评估时分开回答三个问题。** [任务判定](amphisim/results/assessment.py)看控制器是否完成目标。[数值检查](amphisim/validation/)要分别缩小步长、加密桨盘采样，比较穿越时刻、峰值与事件窗冲量。判断实物精度还需要独立测得的转速、推力、阻矩和相对水位。参见 [Oberkampf 与 Trucano 关于数值验证和实验验证的讨论](https://www.sandia.gov/research/publications/details/verification-and-validation-in-computational-fluid-dynamics-2002-03-01/)。

</details>
