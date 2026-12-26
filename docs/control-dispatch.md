# C04 统一控制调度

在运行配置中设置 `control_protocol: research_v1` 即可由主循环执行研究控制器。通过 `control_mode` 在 `pid`、`load_aware` 与接线示例 `hold_example` 间切换，通过 `contact_model` 选择过水模型。

```json
{
  "scenario": "hover",
  "output_root": "runs/controller-separation/research",
  "control_protocol": "research_v1",
  "control_mode": "pid",
  "observation_mode": "limited",
  "timing": {"duration_s": 0.008, "control_period_s": 0.004},
  "limited_sensor": {"period_s": 0.002, "delay_s": 0.001, "max_age_s": 0.008},
  "recording": {"plots": false}
}
```

将 JSON 保存为运行配置后，在 AmphiSim 项目根目录用 `conda run --no-capture-output -n amphisim python -m amphisim.six_dof --config <配置路径>` 执行。省略协议时使用场景原预设。历史校验调用仍可使用原控制回归适配器及 v1 涉水检查点。固定占空比、规定运动和对称升沉沿用各自入口。

仿真器先按当前轴速求 T/Q，再采样、投递和决定当期指令。电机和物理对象在当前步采用新指令。记录器及样本回调均成功后，一次提交物理、观测、控制和调度状态。研究控制器只接收获准观测、当前参考和此前已发指令，状态诊断由控制端口导出。配平由对象负责，控制器只收到四路配平占空比。

## 时序验收

| 物理时刻 | 最新采样 | 调度行为 |
| --- | --- | --- |
| 0 ms | 未到 | 等待首包，使用配平指令 |
| 1–3 ms | 0 ms、2 ms | 接收包并保持配平指令 |
| 4 ms | 2 ms | 按 4 ms 当前参考首次发令 |
| 5–7 ms | 4 ms、6 ms | 保持 4 ms 发出的指令 |
| 8 ms | 6 ms | 计算末帧诊断，此处没有后续物理区间 |

100 Hz 机体、190 Hz 轴速、1000 Hz 开关以独立采样时刻和到达时刻入历史。同一测量可以在若干控制时刻重复可见，驱动估计器按采样时刻识别重复。等于有效期的测量仍有效，过期会记录失效通道及末次采样时刻。原架构的 1.5 ms 控制周期在 1 ms 物理步长下会被拒绝。

## 事务验收

所有故障注入选在第 2 步，序号从 0 开始。

| 注入位置 | 最后有效样本 | 内存续跑首步 |
| --- | ---: | ---: |
| 控制计算、物理求解、记录写入、样本回调 | 1 | 2 |
| 提交后的检查点回调、进度回调 | 2 | 3 |

两组续跑的占空比和终态控制状态均与连续运行一致。同值重新发令仍标记为决策，保持时间仅随占空比变化。末帧诊断有 `control_has_interval=false`，且保留原已提交状态。

## 证据

21 个 C01 试次共复算 525 个样本和 420 个控制帧，无首差异。代表轨迹、时序及逐试次结果见本地 `runs/controller-separation/c04-v1/dispatch.json`，同目录含轨迹 NPZ 和测试日志。研究 PID 的命令行归档通过现有读者重新打开。

研究组现支持同进程内存续跑。完整历史包含采集时刻、到达时刻、指令来源、保持起点与末帧区间标记。文件检查点、独立观测回放和独立指令回放见[断点恢复与双向回放](control-input-replay.md)。
