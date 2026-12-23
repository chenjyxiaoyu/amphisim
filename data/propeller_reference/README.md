# BEMT 静态桨表与辅助参考资料

本目录用于离线核对。标准运行从项目根目录的 `configs/` 加载配置和曲线。基础输入还包括 `data/measurements/figure_samples.csv` 和固定波分量。移走本目录不影响运行。

## 本桨的理论数据

- `static_bemt_7x4p5.npz` 是 7×4.5 英寸双叶桨的静止流体 BEMT 计算表。rpm、thrust_air、thrust_water、torque_air、torque_water 各 401 点，与 `configs/calibrations/static_reference_v1.json` 五列逐点一致。推力单位 N，负载阻矩单位 N·m。0–40000 rpm、步距 100 rpm 只说明计算网格。两介质的实测覆盖和逐叶素收敛报告均缺失。
- `blade_geometry_model_61.csv` 按面积比归一化经验弦长，用恒定螺距推算安装角。61 个径向点描述模型几何，未测量实际截面。
- `*_propulsion.json` 保留计算时的配置副本。运行以 `configs/propulsion/drive_7in.json` 为准。电机、电调、轴系和电池系数为名义参数，不能从静态 T、Q 反推出实物电气性能。

## 其他桨型的曲线

- `figure_samples.csv` 为半径 0.064 m 的出水图线数字化样本，与基础输入同名 CSV 逐字节一致。fig2_train 只用于复算归一化卸载曲线，四组 fig3 用于检查有观测的通道。NaN 表示缺测。四组均无扭矩，fig3_fast 无深水参考转速。
- `near_water_bai_v1.json` 为近水经验修正，参考半径 0.125 m 和 0.28 m。与运行配置的坐标和系数一致，来源文字有差别。来源 DOI 10.7638/kqdlxxb-2023.0108。

## 文件核验

原始 BEMT 缓存键为 `324efcbfa75e2493fef637fd55dfaeff7f120ef2075dcc9553fc8fc288ed7df3`。本目录 NPZ 文件的 SHA-256 为 `6891f8754b0ae1ce2df64ebcdda3e8f6bc102911155d6527ca64daa62ed8e821`。摘要用于识别文件，不能用于判定预测精度。
