# AmphiSim · Amphibious Quadrotor Simulator

**English** · [简体中文](README.zh-CN.md)

Simulate a quadrotor leaving the water, entering it, or hovering in air. Choose still water or waves, then replay the flight in 3D to see how the water surface and thrust change at each rotor.

![A quadrotor emerging from waves with a live view of rotor thrust](docs/amphisim.gif)

[Quick start](#quick-start) · [Choose a scenario](#choose-a-scenario) · [Change the controller](#change-the-controller) · [Set the vehicle mass](#set-the-vehicle-mass) · [Change the propeller](#change-the-propeller) · [Architecture and theory](#architecture-and-theory)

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

- The terminal shows live progress and an estimated time remaining, followed by `Saving results...`. The final two lines show `Run` (execution status) and `Output` (archive path). For another run, choose a new directory name in both commands.
- Use `--format table` or `--format json` to select the display. Piping or redirecting stdout defaults to JSON. In table mode, a completed run exits with code 0. JSON mode retains the scenario-based exit code.
- Replay starts paused with 3D on the left and a world XY view on the right. Press **Space** to play or pause, drag **Time** to seek, or press **C** for the first local crossing.
- **G** (thrust) and **W** (waves) change only the right panel. Press the active key again for XY. **P** (projection) and **S** (water section) change only the left view. Air-only runs omit water controls.
- In `replay.json`, `target_fps` sets the window request limit (default 60, range 1–120). Both views skip frames together when rendering takes longer. `fps` controls video export only (default 24).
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

Use the path on the `Output` line to locate the run. By default, replay opens the latest complete replayable run in `runs/json/`. A full recording of the default scenario takes about 800 MiB. Set `recording.level` to `summary` to save space or `full` for 3D replay.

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

Note the path on the `Output` line, change only `control_mode` to `"pid"`, and repeat the command. Each run creates a new directory under `runs/control/`. Keep `research_v1` and `limited` so both controllers use the same restricted observation interface.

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

Use the command below to replay recorded observations through the current controller. Replace the sample path with the path on the `Output` line and keep `full` recording enabled. A successful replay confirms command reproducibility. Use the flight trajectory to judge control performance.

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

## Architecture and theory

<details>
<summary>Explore the simulation loop, the models and papers behind each module, and a rotor exit example</summary>

**Why can thrust keep changing after a rotor hub clears the water?** As one rotor emerges, the load on its shaft changes and the motor speeds up or slows down. Unequal thrust tilts the vehicle, changing how deeply each rotor sits in the water on the next step. The motors also share a battery, so a change in current on one channel affects the voltage available to all four.

The diagram follows the default [coupled wave scenario](configs/scenarios/spectrum_coupled_exit.json). Solid arrows show the main data dependencies. The dotted arrow leads to post-processing. Start with [run.py](amphisim/simulation/run.py) for the time loop and [step.py](amphisim/simulation/step.py) for the order of calculations within one step.

```mermaid
flowchart TD
    A["Scenario and trim"] --> S["Body, shafts and water at step k"]
    S --> G["Geometry and surface samples"]
    G --> H["Hull loads"]
    G --> P["Rotor contact and loads"]
    G -->|wet switches| O["Sensors and delay"]
    S -->|body and rpm| O
    O --> C["Controller or held command"]
    R["Reference"] --> C
    C -->|four duties| M["Shared bus and shafts"]
    P -->|Q| M
    P -->|T| B["Six DOF dynamics"]
    H --> B
    M -->|reaction torque| B
    B --> N["Check and record sample k"]
    M -->|next rpm| N
    P -->|wake and memory| N
    N -->|commit next state| S
    N -.-> D["Assessment and replay"]
```

**Actual speed comes first.** At sample k, the simulator uses the current shaft speed to calculate thrust T and resisting torque Q. A new command affects current and shaft reaction torque during this step. The updated speed enters the thrust calculation at the next sample. To study lag, compare the target `command_rpm` with the actual `rpm`.

**Where to make a change.** [RunState](amphisim/simulation/state.py) carries the vehicle, water and controller history between steps. To try a control law, change the [registered policy](amphisim/control/registry.py) and keep the physics fixed. To test a contact assumption, change `contact_model` and keep the policy fixed. The [calibration tools](amphisim/calibration/) prepare and check curves offline so a comparison can reuse the same tables.

### 1. From configuration to initial state

The [CLI](amphisim/six_dof.py), [interactive app](amphisim/interactive.py) and [batch runner](amphisim/simulation/batch.py) share scenario settings. The [resolver](amphisim/configuration/resolve.py) merges presets and overrides. The [builder](amphisim/simulation/build.py) connects the vehicle, propulsion system, controller and environment, loads the propeller tables and prepares sampling grids. This keeps setup work out of the time loop and makes it easier to hold inputs fixed across trials.

[Initialization](amphisim/simulation/initialize.py) estimates shaft speeds and duties before the first command. Trim follows force and moment balance. In symmetric, level hover in air, each rotor carries about `mg/4`, or 3.43 N for a 1.4 kg vehicle. In water, buoyancy also contributes. The [reference trajectory](amphisim/simulation/reference.py) gives the controller a target. The dynamics determine the actual height.

### 2. Vehicle geometry, waves and wake

- **Geometry.** The [frame conventions](amphisim/core/frames.py) use world Z up and `w, x, y, z` quaternion order. [Rigid-body kinematics](amphisim/vehicle/geometry.py) maps hubs and hull sections into world coordinates. The rotational velocity term `ω × r` lets opposite hubs rise and fall even when the center of mass stays at the same height.
- **Background waves.** The [spectrum module](amphisim/environment/spectrum.py) superposes linear waves. Angular frequency ω, wavenumber k and depth d satisfy `ω² = gk tanh(kd)`. The default settings load [48 fixed components](data/spectrum_48_seed15.json). Changing the seed generates new components scaled to the significant wave height. [Bouws et al. on the TMA spectrum](https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/jc090ic01p00975) explain the finite-depth correction. Even in the same wave field, different flight paths encounter different crests.
- **Local surface.** The [surface sampler](amphisim/environment/local_surface.py) adds the wake to the background for the wet/dry switches, then adds a vortex depression for local immersion. Downwash drives a damped two-dimensional wave on the [wake grid](amphisim/environment/wake_grid.py) so disturbances can reach neighboring rotors. To keep computation manageable, water particle velocities and accelerations come from the background waves. Breaking waves, entrained air and spray remain unresolved.

### 3. Hull buoyancy, hydrodynamics and retained water

The [buoyancy model](amphisim/hydrodynamics/buoyancy.py) cuts each equivalent ellipsoid with a local tangent plane. By Archimedes’ principle, an upward force `ρgV` acts at the centroid of submerged volume V. Its lever arm about the center of mass determines the moment. Two immersion patterns with equal total buoyancy can therefore produce different roll moments.

[Hull loads](amphisim/hydrodynamics/hull_loads.py) include quadratic drag based on section velocity relative to water, wave pressure and [added inertia](amphisim/hydrodynamics/added_inertia.py). Added inertia accounts for water accelerated with the hull. See [Fossen and Fjellstad on six-degree-of-freedom dynamics](https://www.fossen.biz/publications/1995%20Fossen%20and%20Fjellstad%20JMMS.pdf) and [Wang and Shang on amphibious quadrotors](https://arxiv.org/abs/2507.03869). Summing sections neglects some flow interactions. Drag coefficients still need checking on this vehicle.

The [retained-water model](amphisim/hydrodynamics/hull_film.py) estimates pickup from newly exposed area, drains water exponentially and accounts for its mass, weight and pickup momentum. [Ashraf et al.](https://arxiv.org/abs/2406.16445) observed approximately exponential early drainage on a cylinder, followed by a different regime. A single time constant simplifies short exits. The cylinder experiments cannot determine film thickness on this hull.

### 4. From air and water data to loads on each rotor

The [static table](configs/calibrations/static_reference_v1.json) supplies T and Q in air and fully submerged. Blade element momentum theory integrates axial force along the blade for thrust and tangential force times radius for torque. Momentum balance constrains the induced flow. See [Giljarhus on BEMT](https://joss.theoj.org/papers/10.21105/joss.02480). The runtime [interpolates at actual rpm](amphisim/propeller/static_map.py) to avoid solving blade elements at every step. The grid ends at 40,000 rpm. Whether a motor can reach a given speed underwater depends on the drive system.

The [transition model](amphisim/propeller/transition.py) computes separate water weights `wT` and `wQ` for thrust and torque. The [water step](amphisim/simulation/water.py) adds near-surface and blade-film corrections. At a given shaft speed, each rotor produces

```text
T = T_air + wT × (T_water − T_air) + ΔT_near
Q = Q_air + wQ × (Q_water − Q_air) + ΔQ_near + Q_film
```

This blend preserves both static endpoints before corrections. A weight of 0 selects air and 1 selects water. The applied weight can lag its target to represent gradual unloading. The lag is a modeling choice. A disk that is half wet need not produce half the difference between the two thrust values.

| `contact_model` | How the model sets the weights | Evidence and limits |
| --- | --- | --- |
| [hub_curve](amphisim/propeller/hub_curve.py) (default) | On exit, reference rpm sets the Froude number Fr, which scales the [unloading curves](amphisim/propeller/exit.py) queried by hub clearance. Entry accounts for ventilation. In coupled mode, hub height limits how much previous weight can persist after the target reaches zero. | [Honts et al.](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/free-surface-vortex-dynamics-during-watertoair-amphibious-rotor-transitions/658E6F1F0CAE3C01CB7DB15632A7B7AE) found that vortex formation and unloading depth depend on operating conditions. The [samples used for fitting](data/measurements/figure_samples.csv) came from another propeller. Curve transfer and memory times remain uncertain. |
| [disk_shallow](amphisim/propeller/disk_shallow.py) | Local immersion determines load recovery at [4 rings × 12 sectors](amphisim/propeller/disk.py) per rotor by default. Radial weights scale with radius for T and radius squared for Q. Direct contact increments and memory vanish once every sample clears the surface by at least 5 mm. | A tilted disk can have a submerged tip, and torque depends on lever arm. The nominal recovery depth of one radius, shallow coefficient of 0.01 and exponent of 1 are engineering assumptions. Static endpoints cannot identify them. |

The [near-water correction](amphisim/propeller/near_water.py) uses relative height and disk loading to adjust T and Q, drawing on [Bai et al.](https://kqdlxxb.xml-journal.net/article/doi/10.7638/kqdlxxb-2023.0108). The [blade film](amphisim/propeller/blade_film.py) adds shaft inertia and resisting torque. Recording these terms separately helps isolate direct contact after exit. The experiments establish the effect on other rotors. Its magnitude on this propeller still needs measurement.

### 5. Observations, control and allocation

[Sensors](amphisim/simulation/sensors.py) handle sampling and delay. The [scheduler](amphisim/simulation/dispatch.py) issues commands at control ticks and holds them between ticks, a zero-order hold. Physics and control both default to 1 ms. Under `research_v1`, [ControlFrame](amphisim/core/control_port.py) exposes body observations, shaft speeds, wet/dry switches, the current reference and the previous command. The simulated local surface and true loads stay private. Ideal PID presets can read true buoyancy and serve as regression cases.

- [PID](amphisim/control/controller.py) uses height error, accumulated error and vertical velocity error to request lift. The terms correct deviations, remove steady offsets and damp overshoot. Attitude feedback and mixing distribute the demand across the four rotors.
- [load_aware](amphisim/control/policies.py) uses a [load estimator](amphisim/control/load_aware.py) to infer motor torque from issued commands. It estimates `Q ≈ mean motor torque − J ΔΩ/Δt` and combines this with disk immersion inferred from pose over nominal still water. At low speed or under current limiting, drive errors can look like changes in water resistance, so the estimator discounts shaft evidence.
- [Attitude control](amphisim/control/attitude_priority.py) converts position demand into a desired thrust axis. [Allocation](amphisim/control/allocation.py) and [inverse mapping](amphisim/control/command.py) produce four duty cycles. If voltage or current limits prevent a solution, the controller reduces yaw first, then collective thrust, then roll and pitch. [Lee et al.](https://mleok.science/pdf/LeLeMc2010_quadrotor.pdf) discuss thrust direction and [Smeur et al.](https://repository.tudelft.nl/file/File_15d75891-ef9a-4639-bf15-78300ea76577?preview=1) discuss allocation priorities. AmphiSim uses its own estimator and staged reductions. Stability guarantees from other controllers do not transfer automatically.

### 6. Shared power, shafts and six-degree-of-freedom motion

The [motor model](amphisim/motor.py) solves all four currents together using `bus voltage = open-circuit voltage − internal resistance × battery current`, accounting for back EMF and current limits. [Dai et al.](https://arxiv.org/pdf/1809.02472) describe the battery, ESC and motor equivalent circuits. Fixed open-circuit voltage and resistance approximate short runs. The model omits temperature and state-of-charge effects on discharge.

For a spinning rotor, `J ΔΩ/Δt = drive torque − load torque over the step`. The solver holds the quadratic drag coefficient fixed over the step and takes the nonnegative speed solution to avoid numerical reversal. [Load assembly](amphisim/vehicle/assembly.py) combines rotor thrust, lever-arm moments, shaft reactions including rotor acceleration, and hull loads. The [numerical solver](amphisim/backends/numpy_backend.py) applies the Newton–Euler equations with added inertia to three translational and three rotational degrees of freedom. It updates the quaternion with midpoint angular velocity and normalizes it.

### 7. Recording, replay and interpretation

The solver checks bus and rigid-body residuals before [recording the current sample](amphisim/results/recording.py). It commits the next state only after recording and callbacks succeed, keeping the state aligned with the output if a write fails. [Checkpoints](amphisim/simulation/checkpoint.py) include controller state, sensor queues and water history. [Crossing detection](amphisim/results/crossing.py) looks for sign changes in each hub clearance and interpolates between samples. [3D replay](amphisim/visualization/replay.py) reads the archive. With complete inputs, [independent replay](amphisim/replay_inputs.py) can reproduce commands from observations or motion from issued commands to isolate discrepancies.

**Follow rotor M1 through two samples.** Run the default [simulation.json](simulation.json) with the coupled spectrum, seed 15 and `hub_curve`. In a full `history.npz` archive, check `height_local_m`, `disk_wet_fraction`, `weight_target`, `weight_used` and `T` for M1. The last index of each weight array selects thrust (0) or torque (1). With the default 1 ms step, `weight_used[4500, 0, 0]` gives the applied thrust weight for M1 at 4.500 s.

| Time | Local hub clearance | Disk wetting | Target thrust weight | Applied thrust weight | Total thrust |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3.850 s | +12.96 mm | 56.19% | 0% | 16.14% | 0.077 N |
| 4.500 s | +74.99 mm | 0% | 0% | 1.75% | 0.387 N |

At the first sample, the hub is clear while part of the disk is wet. By the second, the disk is dry, the hub model retains a small weight and speed has risen from about 116 to 796 rpm. Of the 0.387 N, about 0.025 N comes from the air table, 0.360 N from mixing and 0.002 N from the near-water term. To check for reentry between the samples, inspect the full clearance trace for a positive-to-negative crossing. Thrust alone cannot establish contact.

**Separate three questions when interpreting a run.** [Task assessment](amphisim/results/assessment.py) checks whether the controller met its objective. For [numerical checks](amphisim/validation/), refine the time step and disk grid separately and compare crossing times, peaks and impulse over the event window. Physical accuracy requires independent measurements of speed, thrust, torque and relative water level. See [Oberkampf and Trucano on verification and validation](https://www.sandia.gov/research/publications/details/verification-and-validation-in-computational-fluid-dynamics-2002-03-01/).

</details>
