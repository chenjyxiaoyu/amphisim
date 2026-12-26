# C05　断点恢复与双向回放

## 文件断点

研究组检查点使用 JSON 第 2 版。下一步号位于物理状态中。传感队列、保持起点及开关压缩段、版本化控制状态各自保存。初始检查点在首条控制计算前取得。恢复由同一装配配置、物理资源和传感时序生成的综合身份校验，随后由控制登记项重建算法状态。既有涉水归档第 1 版检查点仍可读取。

```python
import json
from pathlib import Path
from amphisim.simulation.checkpoint import checkpoint_snapshot, load_checkpoint
from amphisim.simulation.run import simulate

checkpoint_path = Path("restart.json")
# result 来自取消或运行失败后的 simulate(model)
checkpoint_path.write_text(json.dumps(checkpoint_snapshot(result.checkpoint)))
suffix = simulate(model, resume=load_checkpoint(checkpoint_path))
```

续跑时首行是检查点保存的下一步。需要完整轨迹时用步号拼接已提交前缀和恢复后缀。末样本的诊断没有后续积分区间。

## 两个回放入口

```bash
python -m amphisim.replay_inputs control /path/to/archive
python -m amphisim.replay_inputs plant /path/to/archive --resources /path/to/project
```

观测回放启动独立进程。该进程只打开名义和初始控制文件及实际决策帧，使用自身产生的上一指令重建保持段。父进程读取归档目标并比较。也可以把两份输入文件单独交给独立进程，输出 JSON Lines 指令流。

```bash
python -m amphisim.validation.control_replay /path/to/control_start.json /path/to/control_frames.npz
```

指令回放从首令前对象状态启动，核对物理模型、外部激励、步序及桨序。对象以原物理步长推进，电机接收归档的四路已发指令。归档的有效占空比、运动及转速均不作为物理输入。评分逐步比较位置、速度、姿态、角速度、转速、推力、阻矩、电流和母线。两条验证命令失败均退出非零。

## 归档能力和成本

`Archive.replay_status` 分别报告两种回放的可用状态和缺项原因。`Archive.capabilities` 保留现有三维回放声明，并单独声明 `control_replay` 和 `plant_replay`。研究组从零启动的完整归档保存两类输入。`trajectory`、`summary` 和旧归档不声明缺少输入的回放能力。恢复后发布的受限决策段可以用于观测回放，指令回放要求首令前状态与完整物理时钟。

`config.json` 的 `replay_input` 给出文件字节数、SHA-256、压缩后每帧字节数及输入文件写出时间。连续量使用绝对和相对容差 1e-12。姿态四元数先统一符号。决策步号、时间和有效区间标志精确比较。

## 代表试次验收

| 试次 | 观测决策 | 物理样本 | 新增输入 | 写出耗时 |
|---|---:|---:|---:|---:|
| 静水出水 PID | 10001 | 10001 | 0.56 MB | 43 ms |
| 静水出水 load_aware | 10001 | 10001 | 0.97 MB | 52 ms |
| 静水入水 load_aware | 10001 | 10001 | 1.35 MB | 63 ms |
| 波谱出水 load_aware，种子 17 | 10001 | 10001 | 2.06 MB | 95 ms |

四组双向验证均通过。压缩后的决策帧约 48–169 字节/帧。静水出水在桨心穿越处从第 4400 步继续，拼接后 83 个字段、10001 个样本逐值一致。短程测试覆盖首包前、非控制步和动态尾流更新前的断点。改变算法、名义配置和传感时序均被拒绝。总计 323 项测试通过。

验收明细和测试日志保存在本地 `runs/controller-separation/c05-v3/` 的 `acceptance.json` 和 `tests.log` 中。新试次可按 [README 示例](../README.md#双向回放)直接验证。
