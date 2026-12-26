# AmphiSim · Amphibious Quadrotor Simulator

**English** · [简体中文](README.zh-CN.md)

Simulate a quadrotor leaving the water, entering it, or hovering in air. Choose still water or waves, then replay the flight in 3D to see how the water surface and thrust change at each rotor.

![A quadrotor emerging from waves with a live view of rotor thrust](docs/amphisim.gif)

[Quick start](#quick-start) · [Choose a scenario](#choose-a-scenario) · [Set the vehicle mass](#set-the-vehicle-mass) · [Change the propeller](#change-the-propeller)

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
