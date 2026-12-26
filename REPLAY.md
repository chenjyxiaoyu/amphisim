# 仿真与回放

在含有这两个 JSON 文件的工程目录中，激活 amphisim 环境后执行

```bash
python -m amphisim.six_dof
python -m amphisim.visualization.replay
```

## 仿真

无参数启动时默认读取当前工作目录的 simulation.json。可用 --config 指定其他配置文件。默认场景为 spectrum_coupled_exit，环境为 finite_depth_spectrum，时长 10 s，物理步长与控制周期均为 1 ms。控制周期须为物理步长的正整数倍，时长需覆盖参考轨迹。每次在 output_root 下新建独立目录，终端的 output_dir 给出实际位置。保留 recording.level 为 full 以支持回放。

scenario 和 environment 分别引用 configs/scenarios 和 configs/environments 下的文件名（省略 .json）。其余场景字段按层覆盖。water_surface 单独覆盖所选环境的水面参数。例如改为行波时，替换顶层的 scenario、environment 和整个 water_surface 对象，保留时钟、记录和输出设置。

```json
{
  "scenario": "travel_exit",
  "environment": "traveling_wave",
  "water_surface": {"amplitude_m": 0.035, "period_s": 1.4, "direction_deg": 90}
}
```

## 选择回放方式

- 查看运动、波面和推力时使用下文的三维回放。默认波谱预设可以直接生成所需的 `full` 归档。
- 独立复算控制器或物理对象时，请在仿真配置中设置 `"control_protocol": "research_v1"`，并从头运行、保留 `full` 归档。将下列命令中的 `RUN_DIR` 替换为本次仿真的 `output_dir`。普通三维回放所需的归档可能缺少独立复算的输入。

```bash
python -m amphisim.replay_inputs control RUN_DIR
python -m amphisim.replay_inputs plant RUN_DIR --resources .
```

## 回放

两份 JSON 各自以所在目录为相对路径基准。replay.json 的 output_root 按 config.json 修改时间从新到旧查找完整可回放归档，终端显示选中路径。要固定某次结果，把 output_root 替换为 run_dir，填写该次 output_dir。回放仅读归档。无参数启动时默认读取当前工作目录的 replay.json。可用 --config 指定其他配置文件。

窗口初始暂停。左栏固定显示三维场景，右栏默认是等比例的世界坐标俯视图，+X 向右、+Y 向上。红箭头表示机头方向，接近竖直时只显示中心点。桨盘倾斜会使投影变窄。两栏使用同一帧。按键如下。

|操作|作用|
|---|---|
|空格或 Play/Pause|播放、暂停。末帧再次播放会从头开始|
|Time、Speed|拖动定位、调速。松开 Time 恢复拖动前的播放状态|
|C|跳到最早一次桨心穿越局部面的时刻。无事件时保持原位|
|G 或 Thrust|只把右栏换为四桨实际推力，显示全程曲线、当前游标与插值读数。再按返回俯视|
|W 或 Waves|只把右栏换为局部面高程与剖面。再按返回俯视|
|P、S|只在左栏切换透视与正交投影、显示或隐藏沿当前机体 Y 的截线|

可用 G 和 W 直接切换两种分析图。纯空气归档隐藏 Waves，W 和 S 无操作。播放时简化水面网格与机身光照，暂停、松开滑块和末帧恢复精绘。高速桨叶可能出现视觉混叠，转速和穿越次数请以归档为准。命令行的 `--hide-actual` 同时隐藏两栏的轨迹。

三维视野为固定立方体，三轴每米显示长度一致。replay.json 的 z_limits_m 指定高度范围（米），示例为 [-0.7, 0.7]。X、Y 分别以各自运动外缘的中点为中心。若全程机身及桨盘外缘按 4/3 留白后超出设定范围，开播前会等比例扩大三轴，避免裁切。省略该字段时自动取能容纳留白的最小立方体。机壳为近似外形。每副桨按桨心局部净空显示，负值蓝色，非负橙色。水面阴影按网格面片裁剪并竖直投影。水面低于三维视野时，左上角以俯视小窗显示水面投影。

## 查看波浪

三维回放按局部水面切分水上和水下机体。replay.json 的 water_alpha 控制水面不透明度，范围为 0～1，默认 0.40，调低可看清水下部件。三维水面使用高程渐变、坡度光照和网格显示波形。按 W 或点击 Waves，查看当前时刻的局部水面。右栏上方的等高图以厘米标注高程，浅色高、深色低，色标在同一归档内固定。圆点对应四个桨心，蓝橙颜色沿用三维视图。下方两条剖面沿图中穿过机体中心的水平和竖直虚线取样，横轴为世界坐标（米），纵轴为水面高程（厘米）。标题给出各剖面当前最低和最高值。

拖动 Time 时，两条剖面和左栏机体同步移动。

## 无窗口导出

命令行使用 `--run-dir RUN_DIR --export-mp4 scene.mp4 --export-views` 可并排导出两个三维视角。交互窗口的 G/W 不改变导出布局。

可将 replay.json 完整替换为下例，再执行同一条回放命令。按需删除任意导出字段。plots_dir 生成轨迹、时序和控制 PNG，video 生成三维视频，combined_video 同屏显示三维与推力。speed 为播放倍速，fps 只控制导出视频帧率。窗口请求上限 target_fps 默认为 60，接受 1–120 的整数。直接指定归档时可使用 --target-fps 30。实际帧率取决于绘制耗时，慢帧会跳到当前播放时刻。已有输出会被保护，重复导出请换新路径。

```json
{
  "output_root": "runs/json",
  "window": false,
  "plots_dir": "runs/export01/plots",
  "video": "runs/export01/scene.mp4",
  "combined_video": "runs/export01/sync.mp4",
  "fps": 24,
  "speed": 1.0
}
```
