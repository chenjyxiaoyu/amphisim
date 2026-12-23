"""Compare explicitly selected interpolation strategies on matched scenarios."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from amphisim.results.crossing import detect_crossings
from amphisim.results.domains import static_contribution_domains
from amphisim.simulation.build import prepare_scenario
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.simulation.step import Workspace, step
from amphisim.validation.paired_trials import write


SQUARED = "linear_rpm_squared_v1"
SCENES = ("hover", "still_exit", "still_entry", "spectrum_coupled_exit")
FIELDS = ("t","position_world_m","rpm","T","Q","bus","duty","target_thrust_clipped","inverse_requested_thrust_N")


def common_speed(model, start, *, full):
    state, _ = initialize(model)
    state = replace(state, shaft_speed_radps=start)
    workspace = Workspace()
    rows = []
    samples = model.clock.intervals + 1 if full else min(25,model.clock.intervals)
    for index in range(samples):
        view, state = step(model,state,None,workspace,advance=index < model.clock.intervals)
        rows.append(dict(t=view.t_s,rpm=view.current.shaft_speed_radps*30/np.pi,
                         bus=view.electrical.bus.bus_V,duty=view.duty,
                         T=view.propeller.T_N,Q=view.propeller.Q_Nm,
                         position_world_m=view.current.body.position_W,
                         local_clearance=(view.kinematics.hub_W[:,2] if view.wet_diagnostics is None
                                          else view.wet_diagnostics.hub_clearance_m)))
    return {key:np.array([row[key] for row in rows]) for key in rows[0]}


def run(root, output, *, scenes=SCENES, shared_full=False):
    output.mkdir(parents=True)
    report = {}
    for scene in scenes:
        variants = {
            "baseline": {},
            "plant_only": dict(plant_interpolation=SQUARED),
            "synchronized": dict(plant_interpolation=SQUARED,controller_interpolation=SQUARED),
        }
        report[scene] = {}
        start, _ = initialize(prepare_scenario(root, scene, {}, {}))
        baseline = None
        for name, options in variants.items():
            model = prepare_scenario(root, scene, {}, {}, **options)
            common = common_speed(model,start.shaft_speed_radps,full=shared_full)
            result = None if shared_full else simulate(model)
            entry = dict(sides=model.manifest()["propulsion_sides"],digest=model.model_digest,
                         common_speed_samples=len(common["t"]),
                         common_speed_events=[dict(rotor_id=e.rotor_id,direction=e.direction,time_s=e.time_s)
                             for e in detect_crossings(common["t"],common["local_clearance"],model.geometry.rotor_ids)]
                             if model.wet_step is not None else [])
            report[scene][name] = entry
            np.savez_compressed(output/f"{scene}-{name}-common.npz", **common)
            if name == "baseline":
                common_baseline = common
            else:
                entry["common_speed_max_differences"] = {
                    key: np.max(abs(value-common_baseline[key]),axis=0) for key,value in common.items()
                }
            if result is None:
                continue
            entry.update(status=result.status,
                         failure=str(result.report.failure) if result.report.failure else None,
                         acceptance=result.report.acceptance)
            if result.history is None:
                continue
            data = result.history.arrays
            traces = {key: data[key] for key in FIELDS}
            for key in ("target_thrust_N","command_rpm","control_updated"):
                traces[key]=data[key]
            np.savez_compressed(output/f"{scene}-{name}.npz", **traces)
            entry.update(trim_rpm=None if result.trim is None else result.trim.rpm, clip_count=np.sum(data["target_thrust_clipped"],axis=0),
                         bus_min=data["bus"].min(), bus_residual=np.max(abs(data["bus_residual_V"])),
                         final_position=data["position_world_m"][-1])
            prop = model.propeller_map
            loads = np.stack([np.stack((p.T_N,p.Q_Nm),axis=-1) for p in
                              (prop.lookup(data["rpm"],"air"),prop.lookup(data["rpm"],"water"))],axis=-2)
            fallback = np.zeros_like(loads[...,0,:])
            if model.wet_step is not None:
                fallback.fill(np.nan)
            weights = data.get("weight_used",fallback)
            domains = static_contribution_domains(data["t"],model.geometry.rotor_ids,data["rpm"],loads,
                                                   weights,[0,prop.table.rpm_grid[-1]])
            for row in domains.values():
                row.pop("requested_rpm")
                row.pop("adopted_rpm")
            entry["domains"] = domains
            if name == "baseline":
                baseline = traces
            elif baseline is not None and np.array_equal(baseline["t"],traces["t"]):
                entry["max_differences"] = {key: np.max(abs(traces[key]-baseline[key]),axis=0)
                                            for key in FIELDS if key != "target_thrust_clipped"}
        write(output/"report.json",report)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--scene", action="append", choices=SCENES)
    parser.add_argument("--shared-full",action="store_true", help="run complete trajectories from the common initial shaft speed")
    args=parser.parse_args()
    run(args.root,args.output,scenes=args.scene or SCENES,shared_full=args.shared_full)
