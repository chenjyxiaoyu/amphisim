# R26 联合证据与受限冻结

[批次](../runs/shallow-recovery/integrated-v2/R26/) 只供 R27 仿真归因。原 hub_curve、load_aware 0.7、独立 PID 不变。没有新实测支持改变默认值。原 0.35 反馈仅作历史诊断。计算结果是离散样本范围，不具有概率含义。

## 复算与使用

在子工程目录用 amphisim Conda 环境运行。需要同级 paper、system-v1、external-resolution-v1、transfer-v1 和 drive-clocks-v1。旧批次只读。规划及原始身份不同应另开批次。运行中断后重复对应命令，完整闭环按试次键及哈希复用，强制重放和汇总重算。两份计划预留 3 和 2 GiB，实际约 1.9 GiB。

```bash
export OPENBLAS_NUM_THREADS=1
python -m amphisim.validation.integrated_jobs
python -m amphisim.validation.integrated_signs
python -m amphisim.validation.integrated_audit
python -m amphisim.validation.integrated_report
python -c "from amphisim.validation.integrated_report import reopen; model,state,trim=reopen('trim-VG')"
python -m unittest discover -s tests
```

system-plan-v2.json 登记原始归档和新增组合，sign-plan.json 登记补跑。frozen-environment-v2.json 存 8 个原始对象和两个诊断对象 NS、S15，绑定名义侧、对象侧、控制配置、激励、初始状态、时钟、来源和报告摘要。reopen 复核身份、重新装配并返回独立初态。按子工程相对路径读取，需随附原归档。退出诊断时加载 trim-。失败时检查 failures.json 与 rerun.json，禁止用缺样结果替代。首个任务偏差与干侧记忆分列。

## 覆盖与检查

- R16 的 68 条加 R17 另 8 条反馈历史，共覆盖 R17 的 16 条配对记录。另有 10 条 NS/S15 和 10 条单因素细化，共 96 条归档，85 条任务通过，11 条失败。包含相同历史和不同初态口径，不宜统计为独立成功率。R16 中 V、G、VG 与 N 各两条失败，另有 0.35 反馈的 V、G、VG 三条失败。
- paired-models.csv 覆盖 16 场景两模型，另列种子 15、17。独立配平后逐对核对外部位姿、轴速、占空比和上步母线。标准场景共 22 条 PID。两种空中悬停与近水悬停均无盘点入湿。physical-ranges.csv 中 contact_active 表示装配涉水路径，contact_seen 表示实际检测到入湿。各工况保留原控制器。
- 同指令用种子 17 原机体和占空比重放，释放轴系，含基准、10 个单因素及 NS。forced 数组列为 M1–M4 的推力 N、阻矩 N·m、转速 rpm，随后为世界系合力与机体系质心矩。关近水修正 N 后峰值从 5.423 变为 5.423 N，联合切换桨盘模型 NS 得 3.892 N。自由闭环相应为 5.423、30.430、9.931 N。轨迹和控制反馈参与了峰值形成。各峰值可发生在不同桨和时刻，不能当作同一事件的载荷差。
- 记录重算合力、力矩、角动量方程、母线和轴功，检查分段携水质量总和并以拾取减质量变化反推排出量。排出速度、动量和环境功仍无法独立闭合。最严高度门槛负例改变任务判定，物理结果不变。串行在 NS 第 5265 步断点重启，与并行 125 个字段严格一致。
- R18 复核原文件摘要及分组，R20 外桨留出仅限趋势，R21 接触边界仅作诊断，R22 近水与尾流仅限给定波相，R23 不重复加冲击，R24 动态可达只支持离线反算，R25 异步时钟单独保留。未把这些来源转为新实物参数。75 条有 Fr 或近水域外暴露，仅作压力试验。其余 21 条也无本机实测等级，缺域数据不代表域内。详见 [R20–23](transfer-validation.md) 和 [R24–25](drive-clock-validation.md)。

## 分辨率与未决项

四角交互按联合减两单项再加基准。V、G 为开路电压、ESC 增益各乘 0.9，J 为惯量乘 1.3，Q 为水阻矩乘 1.1，D、A 为阻力和附加质量各乘 1.2，N、F、W 分别关闭近水修正、叶膜惯量与阻矩、尾流，S 切换 disk_shallow。两种初始化下分别计算 VG、JQ、DA、NF、WS、NS。独立配平和共同外部初值的细化记录仅在首帧物理量及完整下一状态一致时共享。各档单独形成交互差。

- [R19 判据](external-resolution.md) 沿用 2 ms、5% 峰值、2% 冲量及原绝对下限、5 mm 末位置与 0.5° 峰值倾角。原 70 对及 N 的两次翻转仍有效。NS 和种子 15 桨盘模型分别取 1、0.5、0.25 ms 和 48、192、768 点。8 对状态均在线内，无任务翻转。全程 128 项载荷均在线内，128 组事件有 9 组未分辨。960 项局部指标中种子 15 的 M3 在 4.427–4.519 s 从 48 到 192 点的两种推力冲量超线。
- sign-check.csv 中 NS 全程最大推力交互差从 −19.216 N 到 0.5 ms 的 −18.992 N、192 点的 −17.984 N。NF 推力和阻矩峰值交互差变号，不能判定改善方向。补跑的十对单因素无任务翻转，32/160 组事件未分辨，局部 6/1200 项超线。全程 2/160 项超线均为 J 的 M2 在 48→192 点的推力与阻矩峰值。只做两档复查的组合保留未分辨，不继承其他轨迹细化结论。优先加密这些窗口及同步测量逐轴转速、电压、电流和过水载荷。
