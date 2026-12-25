# C03 控制器迁移和旁路验收

`prepare_control` 在 `research_v1` 中支持 `pid`、`load_aware` 和用于接线的 `hold_example`。决策输入使用相同的 `ControlFrame`，输出按机型冻结顺序排列四路 ESC 占空比。C03 的研究入口独立运行，C04 将端口接入正式闭环调度。

- **PID** 沿用原高度积分、姿态混控、静态桨表反查和电气限幅。研究协议按物理步补算开关保持段，使用 0.5 阈值。首个有效开关样本初始化检测值。涉水静力和附加质量根据受限位姿及名义几何估计。历史回归由 `HistoricalPID` 接收历史滤波值和原载荷。
- **load_aware** 在纯空气模式采用零水相权重。涉水模式使用冻结的 4 环 × 12 盘点先验、名义轴系、电压和 T/Q。差分使用轴速采样间隔，滤波使用控制周期。重复包保持估计权重，依然执行当期控制律。抗饱和反馈读取名义分配后的推力。
- **状态与替换** 使用 `encode_state`、`decode_state` 持久化带版本的候选状态。可将 `LoadAwarePolicy.law` 替换为实现 `request` 的适配器，继续使用原估计、分配、反查及反馈顺序。整套替换通过控制登记项的工厂装配。使用 `bind_control_snapshot` 从名义快照、`tuning_snapshot()` 和 `parameters_snapshot()` 重建控制器。

## 复算

在内层项目根目录执行。输出使用独立文件名。

```bash
conda run --no-capture-output -n amphisim python -m amphisim.validation.control_migration \
  runs/controller-separation/c01-v1 runs/controller-separation/c03-v1/parity.json --workers 4
```

C01 归档对照核验试次文件哈希。历史理想 PID 的 C01 帧含分类结果，完整静水试次额外取原逐步滤波值验证分类。C01 旧帧记录采样时刻及决策时的可见性，旁路以决策时刻作为已到达的上界。该复算只验证独立策略及其状态，不认证原到达时刻。完整受限 PID 对照从传感器已有的开关测量压缩保持段。计算候选状态、积分和上次指令都留在旁路。

首差异报告包括步号、时刻、字段、期望、实际和适用的桨号。比较使用同算法、同输入，连续量容差为 `atol=rtol=1e-12`。用于闭环性能比较的任务判定留在后续研究组。

## 验收结果

| 对照 | 控制帧数 | 结果 |
| --- | ---: | --- |
| C01 冻结快照，21 个试次 | 420 | PID 260 帧和 load_aware 160 帧均无差异 |
| 静水入水、出水 | 20,002 | PID 积分、湿干判定及名义指令等价 |
| 倾斜出水上层透传 | 10,001 | 估计、分配、反查、反馈和四路指令等价 |
| 倒置恢复 | 10,001 | 其中 773 帧进入恢复状态，等价 |
| 种子 17 波谱 | 10,001 | 包含 M2 局部面约 3.952 s 再浸，等价。开关通道在该事件上未翻转 |
| 电压与桨表扰动，disk_shallow | 49 | 24 个重复轴速包。控制侧仍使用 16.8 V 和原静态表，对象使用 15.12 V 和扰动表，旁路无差异 |
| 多速率受限 PID | 2,000 | 1 ms 物理步、2 ms 采样、1 ms 延迟、5 ms 控制周期，等价 |

结果文件保存在 [parity.json](../runs/controller-separation/c03-v1/parity.json)。全量 [312 项测试](../runs/controller-separation/c03-v1/tests.log)通过。旧基准无法提供原始到达时间的帧按已记录观测复算，后续归档能力由 C05 实现。
