# AmphiSim · 水空跨介质四旋翼仿真

[English](README.md) · **简体中文**

用 Python 模拟四旋翼在静水或波浪中的出水、入水和悬停。运行后可以回放三维轨迹，查看每副桨的推力和附近的水面。

![四旋翼在波浪中出水的回放示例](docs/amphisim.gif)

[快速开始](#快速开始) · [切换场景](#切换场景) · [修改整机重量](#修改整机重量) · [更换螺旋桨](#更换螺旋桨)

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
