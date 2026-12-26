# AmphiSim · Amphibious Quadrotor Simulator

**English** · [简体中文](README.zh-CN.md)

Simulate a quadrotor leaving the water, entering it, or hovering in air. Choose still water or waves, then replay the flight in 3D to see how the water surface and thrust change at each rotor.

![A quadrotor emerging from waves with a live view of rotor thrust](docs/amphisim.gif)

[Quick start](#quick-start) · [Choose a scenario](#choose-a-scenario) · [Change the controller](#change-the-controller) · [Set the vehicle mass](#set-the-vehicle-mass) · [Change the propeller](#change-the-propeller)

## Quick start

On Linux with Conda installed, run the following commands. If you already have the repository and environment, open the repository root and run `conda activate amphisim`.

```bash
git clone https://github.com/chenjyxiaoyu/amphisim.git
cd amphisim
conda create -n amphisim python=3.12 -y
conda activate amphisim
python -m pip install -r requirements.txt
```

**Start with a still-water exit.** From the directory containing `simulation.json`, run the simulation and open its 3D replay.

```bash
python -m amphisim.six_dof --scenario still_exit --output-dir runs/exit01
python -m amphisim.visualization.replay --run-dir runs/exit01
```

- `"status": "complete"` means the simulation finished. `passed` tells you whether the vehicle met the scenario goals. For another run, replace `exit01` in both commands with a new directory name.
- Replay starts paused. Press **Space** to play, **C** to jump to the first crossing, **G** to view rotor thrust, or **W** to inspect the water surface.
- Without a desktop, export plots with `python -m amphisim.visualization.replay --run-dir runs/exit01 --plots-dir runs/plots01`. See the [replay and video export guide (Chinese)](REPLAY.md) for more options.

For a desktop interface, run `python -m amphisim.interactive`, select a scenario, click **Run**, then click **Replay** when the simulation finishes.

## Choose a scenario

Replace `still_exit` in the simulation command with a name below. The `--scenario` option loads a [scenario preset](configs/scenarios/) directly and skips the overrides in `simulation.json`.

| Scenario | Name |
| --- | --- |
| Hover in air | `hover` |
| Exit or enter still water | `still_exit`, `still_entry` |
| Exit while tilted | `attitude_priority_inclined_exit` |
| Exit in regular traveling waves | `travel_exit` |
| Exit in irregular waves with coupled effects | `spectrum_coupled_exit` |

**To customize waves or use your own vehicle configuration**, edit [simulation.json](simulation.json) and run both commands without arguments.

```bash
python -m amphisim.six_dof
python -m amphisim.visualization.replay
```

The default scenario simulates 10 seconds of flight in irregular waves. Under `water_surface`, adjust `significant_height_m` (significant wave height in meters), `period_s` (period in seconds), or `seed` (random seed). When switching to a different preset such as still water, remove the top-level `environment` and `water_surface` fields to use that preset’s environment.

The terminal prints the results directory as `output_dir`. By default, replay opens the latest complete replayable run in `runs/json/`. A full recording of the default scenario takes about 800 MiB. Set `recording.level` to `summary` to save space or `full` for 3D replay.

## Change the controller

### Switch algorithms and tune gains

The [still-water exit preset](configs/scenarios/still_exit.json) uses `pid` with ideal observations. The [coupled wave preset](configs/scenarios/spectrum_coupled_exit.json) uses `load_aware` with limited observations. To compare controllers, run both on the same scenario with the same sensor settings.

Save the following as `control-run.json` in the repository root. It inherits the vehicle, reference trajectory, and duration from `still_exit` and runs independently of `simulation.json`.

```json
{
  "scenario": "still_exit",
  "control_protocol": "research_v1",
  "control_mode": "load_aware",
  "observation_mode": "limited",
  "limited_sensor": {"period_s": 0.001, "delay_s": 0.0, "max_age_s": 0.008},
  "timing": {"dt_s": 0.001, "control_period_s": 0.001},
  "control": {"kp_per_s2": 8.0, "kd_per_s": 5.0, "ki_per_s3": 2.0},
  "recording": {"level": "full", "plots": false},
  "output_root": "runs/control"
}
```

```bash
python -m amphisim.six_dof --config control-run.json
```

Note the printed `output_dir`, change only `control_mode` to `"pid"`, and repeat the command. Each run creates a new directory under `runs/control/`. Keep `research_v1` and `limited` so both controllers use the same restricted observation interface.

| What to tune | Where to change it |
| --- | --- |
| Height tracking | In the `control` section of `control-run.json`, `kp_per_s2` acts on height error, `kd_per_s` on vertical velocity error, and `ki_per_s3` on accumulated height error. Try changing only `kp_per_s2` from 8 to 9 and compare overshoot and settling time. |
| Update rate | Set `timing.control_period_s` to a positive integer multiple of the physics step `dt_s`. With a 1 ms step, a period of `0.005` gives 200 Hz. The simulator holds the last command between updates. |
| Attitude response | In the shared [configs/controller.json](configs/controller.json), `pid` uses `attitude_kp` and `attitude_kd`. The `load_aware` controller uses `priority_attitude_kp` and `priority_attitude_kd`. Each array follows body X, Y, Z order. |
| Horizontal position hold | Add `"horizontal_position_hold": true` at the top level of the run file. Tune the scenario’s `position_control` for `pid`, or the shared `priority_xy_pid` (P, D, I order) and `priority_tilt_deg` for `load_aware`. |

Omit `controller_params` for the built-in controllers. They accept only an empty object there. Save the original shared settings before editing them, as changes affect other scenarios.

### Add your own algorithm

To edit an existing algorithm, start with [AirPID.compute()](amphisim/control/controller.py) for PID or [AttitudePriority.request()](amphisim/control/attitude_priority.py) for the upper law in `load_aware`. For changes to the lower stages, see the [rotor load estimator](amphisim/control/load_aware.py), [thrust allocator](amphisim/control/allocation.py), and [duty conversion](amphisim/control/command.py).

**To replace only the upper control law**, reuse the load estimator, thrust allocation, and duty conversion in `load_aware`. Register a copy that reproduces the original outputs before changing the law.

<details>
<summary>Show the working my_load_aware example</summary>

In [registry.py](amphisim/control/registry.py), insert the following code **before** `RESEARCH_CONTROLLERS = MappingProxyType({`. The file already imports the required classes and functions.

```python
class MyLaw:
    def __init__(self, base):
        self.base = base

    def request(self, observation, reference, state, dt, *, buoyancy_N, added_mass_kg):
        demand = self.base.request(
            observation, reference, state, dt,
            buoyancy_N=buoyancy_N, added_mass_kg=added_mass_kg,
        )
        return demand


def make_my_controller(setup, params):
    args = setup.load_aware_arguments()
    args["law"] = MyLaw(args["law"])
    return LoadAwarePolicy(**args)
```

Add this entry **inside** the `RESEARCH_CONTROLLERS` dictionary in the same file. Keep the existing entries.

```python
    "my_load_aware": Registration(
        1, 1, LoadAwareState, empty_parameters, make_my_controller,
        encode_state, decode_load_aware, 0.008, load_aware_status,
    ),
```

Set `control_mode` to `"my_load_aware"` in `control-run.json` and rerun with identical settings. Check that all four duty commands match `load_aware`, then edit `MyLaw.request()`. Follow [AttitudePriority.request()](amphisim/control/attitude_priority.py) to return a complete `Demand`, including total thrust (N), body moments (N·m), and the state needed for integral feedback after allocation. See [LoadAwarePolicy](amphisim/control/policies.py) for the call sequence.

Replace the paths below with the original and custom run directories. Run this Python check from the repository root. Once you change the law, the commands may differ.

```python
from pathlib import Path
import numpy as np

def duties(run):
    with np.load(Path(run) / "history.npz") as history:
        return history["duty"]

a = duties("runs/control/still_exit_BASE")
b = duties("runs/control/still_exit_CUSTOM")
np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
print("Commands match")
```

</details>

**To replace the whole controller**, follow [HoldExample](amphisim/control/registry.py). Implement `initial_state(initial_duty, start_s)` to initialize the controller state. In `compute(frame, state)`, read the reference, body measurements, shaft speeds (rad/s), wet switches, and previous command from [ControlFrame](amphisim/core/control_port.py). Return `Decision(duty, next_state)` with four ESC duty fractions in [0, 1], ordered by `rotor_ids` in `config.json`. Register a new name, factory, parameter validator, and state encoder and decoder. The built-in `hold_example` simply holds the command for interface checks.

### Verify your changes

Check `resolved_config.controller_id`, `resolved_config.scenario.control`, and `runtime.control_period_s` in the run’s `config.json`. Compare crossing times and mission checks in `assessment.json`, then inspect height (`position_world_m[:, 2]`), rotor speed (`rpm`), and commands (`duty`) in `history.npz`.

Use the command below to replay recorded observations through the current controller. Replace the sample path with the printed `output_dir` and keep `full` recording enabled. A successful replay confirms command reproducibility. Use the flight trajectory to judge control performance.

```bash
python -m amphisim.replay_inputs control runs/control/still_exit_XXXXXXXX
```

## Set the vehicle mass

Weigh the dry vehicle with the battery, propellers, and payload installed. **The default mass of 1.4 kg includes the battery.** For a vehicle weighing 1,500 g, use 1.5 kg.

1. Copy [quad_x_1400.json](configs/vehicles/quad_x_1400.json) to `quad_custom.json` in the same directory.
2. In the copy, set the top-level `id` to `"quad_custom"` and `mass_properties.dry_mass_kg` to `1.5`. Keep the other fields unchanged.
3. In [simulation.json](simulation.json), add `"vehicle": "quad_custom",` just before `"scenario"`. Run `python -m amphisim.six_dof` and check that `vehicle_id` in the resulting `config.json` is `quad_custom`.

Changing mass alone gives a first estimate of the effect of added weight. If you move the battery or add an off-center payload, also check the center of mass (`center_of_mass_mount_m`) and inertia tensor (`inertia_com_kg_m2`). Keep `hull.displacement_m3` unchanged if the sealed exterior stays the same. Remove the `vehicle` override to restore the preset.

## Change the propeller

**This version uses fixed theoretical air and water tables for a two-blade 7 × 4.5 inch propeller.** The tables come from blade element momentum theory (BEMT). The simulator checks the propeller specifications and table contents. Changing the dimensions alone or overwriting the reference data will fail validation. Direct CSV import is currently unsupported.

Check `propeller.params` in [drive_7in.json](configs/propulsion/drive_7in.json). Multiply inches by 0.0254 to get meters.

| Specification | Field | Default |
| --- | --- | --- |
| Diameter | `D` | 0.1778 m (7 in) |
| Pitch | `P` | 0.1143 m (4.5 in) |
| Blade count | `B` | 2 |

For a different propeller, prepare its dimensions and two sets of static measurements, one in air and one fully submerged. Record **actual shaft speed (rpm), thrust per propeller (N), and resisting torque (N·m)**. Keep the valid speed range for each medium separate. Leave missing water measurements unfilled.

Adding a propeller also requires registering its table in the [table loader](amphisim/calibration/build_tables.py) and [model builder](amphisim/simulation/build.py). Set `propeller` in all four vehicle `rotors` entries to match `propeller.id` in the new propulsion configuration. After a run, check `resolved_config.static_table.id` in `config.json`. A value of `static_reference_v1` means the original theoretical table is still in use.
