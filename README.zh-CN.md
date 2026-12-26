# AmphiSim · 水空跨介质四旋翼仿真

[English](README.md) · **简体中文**

用 Python 模拟四旋翼在静水或波浪中的出水、入水和悬停。运行后可以回放三维轨迹，查看每副桨的推力和附近的水面。

![四旋翼在波浪中出水的回放示例](docs/amphisim.gif)

[快速开始](#快速开始) · [切换场景](#切换场景) · [修改控制器](#修改控制器) · [修改整机重量](#修改整机重量) · [更换螺旋桨](#更换螺旋桨)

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

- 终端显示 `"status": "complete"` 表示仿真已完成。`passed` 表示是否达到场景目标。再次运行时，请把两条命令里的 `exit01` 换成新目录名。
- 回放窗口初始暂停。按 **空格** 播放，按 **C** 跳到首次穿越，按 **G** 查看四桨推力，按 **W** 查看水面。无桌面环境可用 `python -m amphisim.visualization.replay --run-dir runs/exit01 --plots-dir runs/plots01` 导出图片。更多选项见[回放与视频导出](REPLAY.md)。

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

结果保存在终端显示的 `output_dir`。默认回放会从 `runs/json/` 打开最新的完整归档。综合波谱场景完整记录一次约占 800 MiB。只看摘要可将 `recording.level` 改为 `summary`，需要三维回放时用 `full`。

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

先记录终端的 `output_dir`，再只把 `control_mode` 改为 `"pid"`，重复同一命令。每次都会在 `runs/control/` 下创建新目录。保留 `research_v1` 和 `limited`，让两个控制器都通过受限接口接收观测。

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

用下面的命令检查当前算法能否根据已记录的观测重现指令。将路径换成本次的 `output_dir`，保留 `full` 归档。回放通过表示指令可复现，控制效果还需结合轨迹判断。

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
