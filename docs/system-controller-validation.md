# R16 整机复核与 R17 控制器对照

[本地清单](../runs/shallow-recovery/system-v1/) · [前置物理验证](platform-validation.md) · [R16](../../.scratch/shallow-recovery/issues/16-system-uncertainty.md) · [R17](../../.scratch/shallow-recovery/issues/17-controller-comparison.md)

## 复算

在 Git 根目录使用 amphisim 环境。保留 platform-v2、R05 和 followup/acceptance/final/R06。已有主试次按任务键及轨迹摘要复用。复算前先校验 manifest.json 并单独保留历史批次，重跑控制对照会写入同名目录。全程使用生产装配和仿真入口，仅在 validation 中更改对象或反馈增益。无默认切换。

```bash
export OPENBLAS_NUM_THREADS=1
python -m amphisim.validation.system_scope
python -m amphisim.validation.system_replay
python -m amphisim.validation.system_refinement
python -c 'from amphisim.validation.system_refinement import extra; extra()'
python -c 'from amphisim.validation.system_refinement import escalate; escalate()'
python -m amphisim.validation.system_evidence
python -m amphisim.validation.controller_scope
python -m unittest discover -s tests
python -m amphisim.validation.system_report
```

已有全量轨迹时，最后一条命令可回读配对与细化。system_evidence 可由原始轨迹重建物理核对表与冻结清单，重新冻结前须保留原摘要。每个目录的 trial.json 和 history.npz 分别记录有效参数、结果和全时程，feedback 目录通过 parent 与 frozen 绑定原始初态及物理环境，override 为实际反馈增益。代码及数据版本见提交和本地 manifest。历史研究记录独立保留。

## R16 判读

- system-plan.json 含原 67 项。16 个标准场景分别装配两模型共 32 项。22 项沿用 PID，10 项使用 load_aware。两种纯空中悬停共四项未激活水接触，不能视作水载荷验证。标准配置全部完成任务。无闭环规定运动另见 R12–R14。
- 种子 17、48 分量波谱为主对照。约 120 rpm 水中初速覆盖低速区间。共同外部初态与独立配平各 16 项，内部记忆按各自模型初始化。另有种子 15、静水倾斜、5 ms 延迟。bias-plan.json 另登记偏置 0.001，按各通道原单位加到位置、速度、四元数、角速及轴速，四元数重新归一化。偏置仅作压力测试。
- V 和 G 将开路电压和 ESC 增益分别乘 0.9，J 和 Q 将轴惯量和水中阻矩分别乘 1.3 和 1.1，D 和 A 将阻力和附加质量分别乘 1.2，N 关闭近水，F 关闭桨膜惯性和阻矩，W 关闭尾流配置，S 选择 disk_shallow。其它采用 hub_curve。每对按联合减两个单因素再加基准计算。组内峰值可能出现在不同桨、不同时刻，交互差仅描述统计量。
- 68 条轨迹通过已记录的数值、物理边界及电气轴系能量检查。合力分项和最大偏差 2.85×10⁻¹⁴ N 以内，质心矩 2.67×10⁻¹⁵ N·m 以内。由角速差分、含附加项的有效惯量和干体陀螺项核对角方程，最大残差 1.12×10⁻¹⁴ N·m 以内。变质量输运和外界水体能量未闭合。干侧记忆按全部盘点净空超过软带且任一通道权重大于 10⁻¹² 的桨帧计数。
- 8 条任务失败对应两种初始化下的 V、G、VG、N。名义桨心与桨盘峰值分别为 5.423 和 4.140 N，干侧记忆分别为 1801 和 0 桨帧。静态表不足以确认哪条峰值更接近实物。
- 种子 17 并行轨迹与串行第 5000 步续跑全部 125 个字段相同。种子 15、17 和三组降额与 R05 时钟、T/Q、轴速、占空比、位置和姿态按 10⁻¹² 核对后关联 R06。降额既有细化超线，禁止按粗档峰值排序。
- N 组 1 ms、48 点时因末秒水平保持失败。单独改成 0.5 ms 或 192 点均通过。网格对照中力矩差先在 4.070 s 超过 0.001 N·m，位置差在 5.952 s 超过 5 mm。时间先后不能证明因果。refinement.csv 中各桨最大比值以细档峰值 5%、左端冲量 2% 为调查线，T 和 Q 绝对下限分别为 10⁻⁴ 和 10⁻⁶。末位置及峰值倾角另按 5 mm、0.5° 判断。保留未复核组合和临界事件的不确定性。

## R17 判读

控制侧仅改变轴速反馈系数，名义为 0.7，诊断为 0.35。协议限定受限机体和轴速观测、湿干开关及过去指令。每对先核验对象、初态、波相位、控制时钟及参考。允许响应轨迹分叉。controller-pairs.csv 单列穿越、末段保持及恢复。tracking-diagnostics.csv 按全程与含两端的末秒统计，gap 为逐桨目标减实际推力再求和，demand_minus_allocated 为控制需求减分配，限流按任一桨触发计帧。failures.json 指向未删减的失败轨迹。

双降额原控制在 9.25 s 需求 18.076 N，分配到位，实际 13.654 N。R10 同力矩稳态纯空气试算能达到需求，目标转速与表反查相差不到 0.002 rpm。该试算所需平均占空比比实际命令高 0.118，施加试算值 30 ms 后仍差 1.770 N。应优先调查名义驱动映射与降额对象失配。单次可达样本无法给出动态上界。末秒积分触顶 1001 帧且无限流，积分因果需要独立干预。R15 同观测重放 M3 再浸窗开关无误报漏报，几何不一致 74/200 帧。禁止把桨心与盘点定义差异直接计作传感故障。

### 八组实跑结果

两档全部完成双面穿越。倾斜、种子 15、种子 17、延迟和桨盘候选均完成任务。三个降额条件均未保持末段。下表为相对目标的末高度偏差与末秒平均目标减实际推力。

|条件|0.7 偏差 mm|0.35 偏差 mm|0.7 缺口 N|0.35 缺口 N|
|---|---:|---:|---:|---:|
|电压 90%|−47.45|−65.16|2.182|2.708|
|ESC 增益 90%|−46.08|−63.52|2.148|2.666|
|双降额|−146.70|−239.17|4.428|5.480|

两种单降额末秒均未触及积分限幅，不能统一归因为积分饱和。降低反馈在三组均扩大缺口。保留 0.7，禁止将该结果用于推断更高增益必然更优。诊断增益、传感器偏置与未细化的单因素仅支持本次离散条件下的差异。
