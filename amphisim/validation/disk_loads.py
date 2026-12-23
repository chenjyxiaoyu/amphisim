"""Prescribed crossings with disk quadrature and per-channel memory."""
import argparse
from pathlib import Path
import numpy as np

from amphisim.core.types import BodyState
from amphisim.propeller.transition import DirectionalMemory
from amphisim.simulation.build import prepare_scenario
from amphisim.simulation.prescribed import evaluate_prescribed
from amphisim.validation.load_matrix import trajectory
from amphisim.validation.paired_trials import write


def run(root, output, memory=False):
    model = prepare_scenario(root, "still_exit", {}, {})
    output.mkdir(parents=True)
    radius = model.propeller_map.params.D/2
    t, h, v = trajectory(radius, .25, -.25)
    if memory:
        # Append a short asymmetric excursion across the surface.
        extra = np.r_[np.linspace(h[-1], .008, 80)[1:], np.linspace(.008, -.008, 10)[1:],
                      np.linspace(-.008, .04, 22)[1:]]
        t = np.r_[t, t[-1] + np.cumsum(abs(np.diff(np.r_[h[-1], extra]))/.25)]
        v = np.r_[v, np.sign(np.diff(np.r_[h[-1], extra]))*.25]
        h = np.r_[h, extra]
    report = dict(model_digest=model.model_digest, scope="prescribed motion", cases={})
    reductions = {}
    comparisons = {}
    mirrored = {}
    for tilt in (0., .23, -.23):
        bodies = [BodyState([0, 0, z - model.geometry.hub_arm_B[0, 2]], [0, 0, dz],
                            [np.cos(tilt/2), np.sin(tilt/2), 0, 0], [0, 0, 0]) for z,dz in zip(h,v,strict=True)]
        rpm = np.full((len(t),4),119.88777823023764)
        baseline_events = None
        if memory:
            variants = [("radial",4,12,None,1),
                        ("legacy",4,12,"legacy",1)]
            variants += [("radial",4,12,DirectionalMemory((k,k),(k,k)),stride)
                         for k in (0,.25,.5,1) for stride in (1,2)]
            variants += [("radial",4,12,DirectionalMemory(enter,exit),1)
                         for enter,exit in (((.5,0),(0,0)),((0,.5),(0,0)),
                                            ((0,0),(.5,0)),((0,0),(0,.5)))]
        else:
            variants = [(weight,rings,sectors,None,1) for weight in ("legacy","area","radial")
                        for rings,sectors in ((4,12),(8,24),(16,48))]
        for i,(weight,rings,sectors,memory_policy,stride) in enumerate(variants):
            indices = np.unique(np.r_[np.arange(0,len(t),stride),len(t)-1])
            times=t[indices]
            legacy = memory_policy == "legacy"
            samples, events = evaluate_prescribed(
                model, model.wet_step.curve, times, [bodies[j] for j in indices], rpm[indices],
                initial_reference_rpm=rpm[0], weighting=weight, rings=rings, sectors=sectors,
                coupled=legacy, memory_scale=.5 if legacy else 0.,
                directional_memory=None if legacy else memory_policy,
            )
            if baseline_events is None:
                baseline_events = events
            if stride == 1:
                assert events == baseline_events
            case_id=f"{tilt:+.2f}-{i:02d}"
            loads = {name: np.array([getattr(sample.loads,name) for sample in samples])
                     for name in ("T_N","Q_Nm","target","used","next_weight")}
            np.savez_compressed(output/(case_id+".npz"),t=times,
                wet=np.array([s.disk_wetting.wet_fraction for s in samples]),
                clearance=np.array([s.hub_clearance_m[2] for s in samples]), **loads)
            if not memory and tilt != 0.:
                if tilt > 0.:
                    mirrored[i] = loads
                elif weight != "legacy":
                    arms = model.geometry.hub_arm_B
                    reflection = arms * [1,-1,1]
                    indices_mirror = np.argmin(np.linalg.norm(reflection[:,None]-arms[None,:],axis=2),axis=1)
                    for name in ("T_N","Q_Nm","target"):
                        np.testing.assert_allclose(loads[name],mirrored[i][name][:,indices_mirror],atol=1e-12)
            summaries = {name: dict(peak=abs(loads[name]).max(axis=0),
                              impulse=np.trapz(loads[name],times,axis=0),
                              wet_window_impulse=np.sum(.5*(loads[name][1:]+loads[name][:-1]) * np.diff(times)[:, None]
                                     * ((abs(h[indices][1:]) <= radius) & (abs(h[indices][:-1]) <= radius))[:, None],axis=0))
                        for name in ("T_N","Q_Nm")}
            event_impulses = {}
            occurrences = {}
            for event in events:
                col = model.geometry.rotor_ids.index(event.rotor_id)
                group=(event.rotor_id,event.direction)
                occurrences[group]=occurrences.get(group,0)+1
                a,b = event.time_s-.1,event.time_s+.1
                if a < times[0] or b > times[-1]:
                    continue
                window = np.r_[a,times[(times > a) & (times < b)],b]
                key_event = f"{event.rotor_id}.{event.direction}.{occurrences[group]}"
                event_impulses[key_event] = {
                    name: np.trapz(np.interp(window,times,loads[name][:,col]),window)
                    for name in ("T_N","Q_Nm")
                }
            summaries["event_impulses"] = event_impulses
            if memory:
                compare_key = (tilt, str(memory_policy))
                if stride == 1:
                    comparisons[compare_key] = (times, loads, summaries)
                else:
                    fine_t, fine_loads, fine_summary = comparisons[compare_key]
                    fine_indices = np.searchsorted(fine_t,times)
                    summaries["fine_coarse_max_abs"] = {
                        key: abs(values-fine_loads[key][fine_indices]).max(axis=0)
                        for key,values in loads.items() if key != "next_weight"
                    }
                    summaries["fine_coarse_impulse_delta"] = {
                        key: summaries[key]["impulse"]-fine_summary[key]["impulse"] for key in ("T_N","Q_Nm")
                    }
                    summaries["investigation"] = {}
                    for key in ("T_N","Q_Nm"):
                        fine = fine_summary[key]
                        coarse = summaries[key]
                        summaries["investigation"][key] = {
                            metric: abs(coarse[metric]-fine[metric]) >
                                np.maximum(1e-4 if key == "T_N" else 1e-6, rate*abs(fine[metric]))
                            for metric,rate in (("peak",.05),("impulse",.02),("wet_window_impulse",.02))
                        }
                    summaries["unpaired_event_windows"] = sorted(
                        event_impulses.keys() ^ fine_summary["event_impulses"].keys()
                    )
                    for event in sorted(event_impulses.keys() & fine_summary["event_impulses"].keys()):
                        for name in ("T_N","Q_Nm"):
                            fine_impulse=fine_summary["event_impulses"][event][name]
                            delta=event_impulses[event][name]-fine_impulse
                            summaries["investigation"][name][event] = abs(delta) > max(
                                1e-4 if name == "T_N" else 1e-6,.02*abs(fine_impulse))
            endpoint = {}
            if not memory:
                for name in ("T_N","Q_Nm"):
                    for index,medium in ((0,"water"),(len(t)//2,"air"),(-1,"water")):
                        pure = getattr(model.propeller_map.lookup(rpm[0],medium),name)
                        delta = loads[name][index] - pure
                        endpoint[f"{name}.{index}"] = delta
                        if weight != "legacy" or tilt == 0:
                            np.testing.assert_allclose(delta,0,atol=1e-13)
                previous = reductions.get((tilt,weight))
                if previous is not None:
                    summaries["delta_from_coarser"] = {name:
                        {metric: summaries[name][metric]-previous[name][metric] for metric in summaries[name]}
                        for name in ("T_N","Q_Nm")}
                reductions[tilt,weight] = summaries
            report["cases"][case_id] = dict(weight=weight, grid=[rings,sectors], stride=stride,
                                        memory=str(memory_policy), event_count=len(events),
                                        endpoints_from_pure=endpoint, **summaries)
    write(output/"report.json",report)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--memory",action="store_true")
    args=parser.parse_args()
    run(args.root,args.output,args.memory)
