# C02 受限控制端口

在 AmphiSim 项目根目录用 `amphisim` Conda 环境执行下面的例子。配置只选择研究控制器。调用 `prepare_control` 后，用同一个接口执行首次决策与状态恢复。

```python
import json
from pathlib import Path

from amphisim.configuration import ScenarioResolver
from amphisim.core.control_port import ControlFrame, Stamp
from amphisim.core.types import BodyState, Reference
from amphisim.simulation.build import prepare_control

root = Path.cwd()
config = ScenarioResolver(root).resolve("still_exit", overrides={
    "control_protocol": "research_v1",
    "control_mode": "hold_example",
    "observation_mode": "limited",
})
controller = prepare_control(config, root)
duty = [0.10, 0.20, 0.30, 0.40]
dry_switches = (False,) * 4

def observation(time_s):
    stamp = Stamp(time_s, time_s)
    return ControlFrame(
        time_s, 0.001, Reference(time_s, [0, 0, 1], [0, 0, 0], 0),
        BodyState([0, 0, 1], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0]),
        [100, 200, 300, 400], dry_switches, stamp, stamp, stamp,
        duty, 0.0, ((dry_switches, 1),),
    )

first = controller.compute(observation(0.001), controller.initial_state(duty, 0.0))
saved = json.loads(json.dumps(controller.encode_state(first.next_state)))
second = controller.compute(observation(0.002), controller.decode_state(saved))
print(controller.nominal.rotor_ids, second.duty.tolist(), second.next_state)
print(controller.nominal.sha256)
```

示例的桨序为 M1 至 M4，占空比为 `[0.1, 0.2, 0.3, 0.4]`，第二次决策的状态计数为 `2`。名义摘要覆盖桨序、几何、质量惯量、纯相静态表、名义电气、静水先验和时间基准，可经 `controller.nominal.export()` 导出数值快照。用 `amphisim.nominal.build_nominal` 从快照重建静态表和反查、名义母线、布置、盘点网格及静水估计。研究组默认用一个桨半径作为名义水面不确定度，可通过 `nominal_water_uncertainty_m` 显式覆盖。改变实际波况不会自动改变这个先验。

`prepare_control` 可独立装配控制器。当前版本也已将 `research_v1` 接入[正式闭环调度](control-dispatch.md)，支持 PID、`load_aware` 和 `hold_example`。参见[运行示例](../README.md#控制器对照)。

验收覆盖未来数据、时间倒置、错误维度、越界占空比、工作区别名、状态版本和非法桨序。权限测试在独立装配边界使用读取轴速和名义电压的探针。改变观察到的轴速会改变输出。改变实际对象的电压、桨表、附加质量或接触模型时，同一输入的探针结果与名义摘要一致。
