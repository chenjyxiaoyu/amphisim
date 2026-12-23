# 仿真与回放

在含有这两个 JSON 文件的工程目录中，激活 amphisim 环境后执行

```bash
python -m amphisim.six_dof --config simulation.json
python -m amphisim.visualization.replay --config replay.json
```

## 仿真

编辑 simulation.json。示例采用 still_exit 和 still_water，时长 10 s，物理步长与控制周期均为 1 ms。控制周期须为物理步长的正整数倍，时长需覆盖参考轨迹。每次在 output_root 下新建独立目录，终端的 output_dir 给出实际位置。保留 recording.level 为 full 以支持回放。

scenario 和 environment 分别引用 configs/scenarios 和 configs/environments 下的文件名（省略 .json）。其余场景字段按层覆盖。water_surface 单独覆盖所选环境的水面参数。例如改为行波时，将示例前三项换成以下三个字段，保留时钟、记录和输出设置。

```json
{
  "scenario": "travel_exit",
  "environment": "traveling_wave",
  "water_surface": {"amplitude_m": 0.035, "period_s": 1.4, "direction_deg": 90}
}
```

## 回放

两份 JSON 各自以所在目录为相对路径基准。replay.json 的 output_root 按 config.json 修改时间从新到旧查找完整可回放归档，终端显示选中路径。要固定某次结果，把 output_root 替换为 run_dir，填写该次 output_dir。回放仅读归档。配置模式单独使用 --config。

窗口初始暂停。空格播放或暂停，Time 拖动定位，Speed 调速，C 跳到首次局部面穿越，T 切换俯视，P 切换透视投影，S 显示水面截线。点击 Thrust 或按 G 切换推力图，曲线取实际 T，样本间线性插值。三轴按全程机身和桨盘外缘居中放大至 4/3，播放期间固定。机壳为近似外形。每副桨按桨心局部净空显示，负值蓝色，非负橙色。水面阴影按网格面片裁剪并竖直投影。水面低于三维视野时，左上角以俯视小窗显示水面投影。

## 无窗口导出

可将 replay.json 完整替换为下例，再执行同一条回放命令。按需删除任意导出字段。plots_dir 生成轨迹、时序和控制 PNG，video 生成三维视频，combined_video 同屏显示三维与推力。speed 为播放倍速，fps 为每秒帧数。已有输出会被保护，重复导出请换新路径。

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
