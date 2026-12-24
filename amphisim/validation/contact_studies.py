"""Prescribed contact and shared-bus comparisons on the T01 frozen inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from amphisim.motor import advance
from amphisim.propeller.disk import DiskGrid, load_targets, sampled_wetting
from amphisim.propeller.entry import VentilationParams, cavitation_diagnostic, wet_fraction
from amphisim.propeller.hub_curve import ventilation_target
from amphisim.propeller.load_memory import MemoryState, sample
from amphisim.results.reader import read_history
from amphisim.validation.contact_baseline import sha256, verify_identity
from amphisim.validation.contact_inputs import nominal_plant, verify_plant
from amphisim.validation.drive_energy import audit_energy
from amphisim.validation.drive_response import response
from amphisim.validation.film_study import run as film_study
from amphisim.validation.paired_trials import write


DT = .001
KINDS = ("W", "N", "L")


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def static(prop, rpm):
    air = prop.lookup(rpm, "air")
    water = prop.lookup(rpm, "water")
    base = np.stack((air.T_N, air.Q_Nm), axis=-1)
    return base, np.stack((water.T_N, water.Q_Nm), axis=-1) - base


def replay(kind, target, contrast, clearance, radius, gravity, alpha=None, start=None):
    state = start
    rows = []
    for i, (a, d, h) in enumerate(zip(target, contrast, clearance, strict=True)):
        row = sample(kind, a, d, h, state, DT, radius, gravity,
                     alpha=None if alpha is None else alpha[i])
        rows.append(row[:-1] + (row[-1].value,))
        if i + 1 < len(target):
            state = row[-1]
    return tuple(np.stack(values) for values in zip(*rows, strict=True))


def memory_study(output, h, contrast, base, radius, gravity):
    target, clearance = h["weight_target"], h["height_local_m"]
    w = replay("W", target, contrast, clearance, radius, gravity)
    n = replay("N", target, contrast, clearance, radius, gravity)
    l = replay("L", target, contrast, clearance, radius, gravity, w[3])
    np.testing.assert_allclose(w[1], h["weight_used"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(w[4], h["weight_next"], atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(n[1], target)
    constant = np.broadcast_to([2., .03], contrast.shape)
    cw = replay("W", target, constant, clearance, radius, gravity)
    cl = replay("L", target, constant, clearance, radius, gravity, cw[3])
    np.testing.assert_allclose(cw[0], cl[0], atol=1e-12)
    cut = 3934
    saved = MemoryState("L", np.asarray(l[4][cut-1].tolist()))
    resumed = replay("L", target[cut:], contrast[cut:], clearance[cut:], radius, gravity, w[3][cut:], saved)
    np.testing.assert_array_equal(resumed[0], l[0][cut:])
    snapshot = saved.value.copy()
    for _ in range(2):
        result = sample("L", target[cut], contrast[cut], clearance[cut], saved, DT, radius, gravity,
                        alpha=w[3][cut])
        np.testing.assert_array_equal(result[0], l[0][cut])
        np.testing.assert_array_equal(saved.value, snapshot)
    try:
        sample("W", target[cut], contrast[cut], clearance[cut], saved, DT, radius, gravity)
    except ValueError:
        pass
    else:
        raise AssertionError("cross-type checkpoint was accepted")
    cases = {
        "release_and_rewet": ([1, 0, 0, 0, 1, 1, 1], [1, 2, 5, 0, 3, 1, 1]),
        "water": ([1]*7, [1, 2, 5, 0, 3, 1, 1]),
        "air": ([0]*7, [1, 2, 5, 0, 3, 1, 1]),
    }
    fixtures = {}
    for name, (a, d) in cases.items():
        a = np.broadcast_to(np.asarray(a)[:, None, None], (7, 1, 2))
        d = np.asarray(d)[:, None, None] * np.array([1., .02])
        value = replay("L", a, d, np.zeros((7, 1)), radius, gravity)[0]
        assert np.all((value >= 0) & (value <= d)) and not value[3].any()
        fixtures[name] = {"increment": value, "static_target": a*d}
    assert not fixtures["air"]["increment"].any()
    assert np.max(abs(fixtures["water"]["increment"] - fixtures["water"]["static_target"])) > 0
    records = {}
    for kind, arm in zip(KINDS, (w, n, l), strict=True):
        records[kind] = {}
        for name, start, stop in (("M1_mechanism", 3820, 3934), ("common", 3700, 5000)):
            values = (base+arm[0])[start:stop]
            records[kind][name] = dict(peak=values.max(axis=0), impulse=values.sum(axis=0)*DT,
                                      delta_vs_W_impulse=(arm[0]-w[0])[start:stop].sum(axis=0)*DT)
    np.savez_compressed(output/"memory.npz", t=h["t"], target=target, contrast=contrast,
                        W=w[0], N=n[0], L=l[0], L_next=l[4], ceiling=l[2], alpha=l[3],
                        equivalent_weight=l[1], equivalent_weight_valid=contrast>0)
    write(output/"memory.json", dict(windows=records, fixtures=fixtures, split_resume_sample=cut,
          scope="prescribed only; L changes pure-water acceleration response, retain as diagnostic",
          terminal_sample_committed=False, hub_curve_used_and_next_match=True))


def contact_study(output, root, model, h, radius, gravity):
    prop, grid = model.propeller_map, model.wet_step.grid
    # A fixed plane, rigid tilted disks, and one identical exit/re-entry height history.
    heights = np.interp(np.arange(501), [0,200,300,400,500],
                        [-2*radius,2*radius,-.02,.02,2*radius])
    speed_cases = {f"fixed_{n}_rpm": np.full(501,n) for n in (120,1500,3000,5000)}
    speed_cases["archived_M1_speed_on_plane"] = h["rpm"][3700:4201,0]
    contrasts = {name: static(prop, rpm[:, None])[1] for name,rpm in speed_cases.items()}
    rows = []
    for angle in (0., -.23, .23):
        for rings,sectors in ((4,12),(8,24),(16,48)):
            disk = DiskGrid.build(model.shaft_layout.axis_B,radius,prop.params.hubR,rings=rings,sectors=sectors)
            for phase in (0., np.pi/sectors):
                offset = disk.offset_B
                x = offset[...,0]*np.cos(phase)-offset[...,1]*np.sin(phase)
                # All runs sample the same plane, including runs on refined grids.
                points = heights[:,None,None] + x[None]*np.sin(angle)
                for band in (.0025,.005,.01):
                    targets = {"area": [], "radial": []}
                    for height, points_k in zip(heights, points, strict=True):
                        wet = sampled_wetting(points_k,np.full(4,height),band)
                        for key in targets:
                            targets[key].append(load_targets(disk,wet,key))
                    for key, values in targets.items():
                        np.testing.assert_allclose(values[0],1.)
                        np.testing.assert_allclose(values[-1],0.)
                    grid_default = rings==4 and phase==0 and band==.005
                    for label,rpm in speed_cases.items():
                        ref = np.full(501,120.)
                        exiting = np.r_[True,np.diff(heights)>=0]
                        exit_weight, _, _ = model.wet_step.curve.target(heights, ref, radius_m=radius,
                            gravity_mps2=gravity, band_m=prop.params.band_m, strategy="linear")
                        shape = (501,4)
                        params = VentilationParams(cavitation=False)
                        wet = wet_fraction(heights,prop.params.band_m)
                        risk = cavitation_diagnostic(params,heights,rpm,wet,radius_m=radius,
                                                     gravity_mps2=gravity,water_density=prop.water_density_kg_m3)
                        entry = ventilation_target(params,heights,wet,risk,radius_m=radius,
                                    air_density=prop.air_density_kg_m3,water_density=prop.water_density_kg_m3)
                        hub_curve = np.where(exiting[:,None],exit_weight,entry[:,None])
                        targets["hub_curve"] = np.broadcast_to(hub_curve[:,None,:],(*shape,2))
                        for policy,target in targets.items():
                            target=np.asarray(target)
                            d=np.broadcast_to(contrasts[label],target.shape)
                            for kind in (KINDS if grid_default else ("N",)):
                                load = target*d if kind == "N" else replay(kind,target,d,np.broadcast_to(heights[:,None],shape),radius,gravity)[0]
                                for j,rotor in enumerate(model.shaft_layout.rotor_ids):
                                    rows.append(dict(policy=policy,memory=kind,speed=label,rotor=rotor,
                                        tilt_rad=angle,rings=rings,sectors=sectors,phase_rad=phase,band_m=band,
                                        peak_delta_T_N=load[:,j,0].max(),peak_delta_Q_Nm=load[:,j,1].max(),
                                        impulse_delta_T_Ns=load[:-1,j,0].sum()*DT,
                                        impulse_delta_Q_Nms=load[:-1,j,1].sum()*DT))
    save_csv(output/"contact.csv",rows)
    radial = np.linalg.norm(grid.offset_B,axis=-1)
    inner = sampled_wetting(np.where(radial<np.median(radial),-1.,1.),np.zeros(4),.005)
    outer = sampled_wetting(np.where(radial>np.median(radial),-1.,1.),np.zeros(4),.005)
    np.testing.assert_array_equal(inner.wet_fraction,outer.wet_fraction)
    assert np.all(grid.radial_weights(outer)>grid.radial_weights(inner))
    film_study(root,root/"runs/optimization-05-final",output/"film")
    film = json.loads((output/"film/film.json").read_text())
    entry = {}
    uncorrected = None
    for ventilation in ("off","typical"):
        for cavitation in (False,True):
            params=VentilationParams(ventilation=ventilation,cavitation=cavitation)
            clear=h["height_local_m"]
            wet=wet_fraction(clear,prop.params.band_m)
            wet=np.where(h["regime"]==1,wet,0.)
            risk=cavitation_diagnostic(params,clear,h["rpm"],wet,radius_m=radius,gravity_mps2=gravity,
                                       water_density=prop.water_density_kg_m3)
            target=ventilation_target(params,clear,wet,risk,radius_m=radius,
                            air_density=prop.air_density_kg_m3,water_density=prop.water_density_kg_m3)
            replay_target=np.where((h["regime"]==1)[...,None],target[...,None],h["weight_target"])
            _,d=static(prop,h["rpm"])
            values=replay("W",replay_target,d,clear,radius,gravity)[0]
            if uncorrected is None:
                uncorrected = values
            tail=h["regime"]!=1
            entry[f"{ventilation}_{cavitation}"]=dict(valid=int(risk.valid.sum()),
                target_sum=target.sum(),increment_impulse=values[:-1].sum(axis=0)*DT,
                outside_entry_effect_impulse=((values-uncorrected)*tail[...,None])[:-1].sum(axis=0)*DT)
    exit_outside = h["exit_fr_outside"][:-1] & (h["regime"][:-1] == 3)
    _, contrast = static(prop, h["rpm"])
    magnitude = np.abs(h["weight_used"] * contrast)[:-1]
    write(output/"corrections.json",dict(film=film,entry=entry,rows=len(rows),
          archived_exit_fr_outside_duration_s=exit_outside.sum(axis=0)*DT,
          archived_exit_fr_outside_abs_increment_impulse=(magnitude*exit_outside[...,None]).sum(axis=0)*DT,
          area_and_radial_entry_correction="not applicable", equal_area_ring_fixture=True,
          speed_scope="prescribed shaft speed represents load demand",
          hub_curve_scope="fixed reference and direction, no dynamic wake on the plane"))

def drive_study(output, model, h, radius, gravity):
    prop = model.propeller_map
    initial = h["rpm"][0]*np.pi/30
    result, old, energy = response(model, initial, h["duty"][:-1], h["Q"][:-1],
                                 energy=True, film=h["blade_film_inertia_kg_m2"])
    np.testing.assert_allclose(old["rpm"], h["rpm"], rtol=1e-9, atol=1e-8)
    for key in ("I", "Ibat", "bus", "effective_duty"):
        np.testing.assert_allclose(old[key][:-1], h[key][:-1], rtol=1e-9, atol=1e-8)
    assert energy["status"]=="passed"
    rows, reports = [], {}
    for kind in KINDS:
        speed, state, voltage = initial, None, None
        account = []
        for index, (duty,target,clearance,film) in enumerate(zip(
            h["duty"][:-1],h["weight_target"][:-1],h["height_local_m"][:-1],
            h["blade_film_inertia_kg_m2"][:-1],strict=True,
        )):
            rpm = speed*30/np.pi
            base, contrast = static(prop,rpm)
            increment, _, _, _, state = sample(kind,target,contrast,clearance,state,DT,radius,gravity)
            near = h["near_torque_Nm"][index]
            film_q = h["blade_film_torque_Nm"][index]
            q = base[:,1]+increment[:,1]+near+film_q
            solved = advance(duty,speed,q,DT,model.powertrain,model.shaft_layout,
                             film_inertia_kg_m2=film,previous_bus_V=voltage,step=index,time_s=index*DT)
            b,s = solved.bus,solved.shaft
            assert b.converged and abs(b.residual_V)<1e-8
            account.append(dict(t=index*DT,rpm=rpm,I=b.I_A,Ibat=b.pack_A,bus=b.bus_V,
                effective_duty=b.effective_duty,esc_loss_W=b.esc_loss_W,shaft_stop_Nm=s.stop_reaction_Nm,
                shaft_drive_Nm=b.drive_Nm,Q=q,step_load_torque_Nm=s.Qstep_Nm,
                effective_shaft_inertia_kg_m2=s.effective_inertia_kg_m2))
            for j,rotor in enumerate(model.shaft_layout.rotor_ids):
                rows.append(dict(arm=kind,t_s=index*DT,rotor=rotor,rpm=rpm[j],
                                 next_rpm=s.omega_next_radps[j]*30/np.pi,bus_V=b.bus_V,
                                 pack_A=b.pack_A,current_A=b.I_A[j],duty=duty[j],
                                 effective_duty=b.effective_duty[j],limited=b.current_limited[j],
                                 Q_Nm=q[j],Qstep_Nm=s.Qstep_Nm[j],bus_residual_V=b.residual_V))
            speed,voltage=s.omega_next_radps,b.bus_V
        account.append(dict(account[-1],t=h["t"][-1],rpm=speed*30/np.pi,
            effective_shaft_inertia_kg_m2=model.powertrain.shaft_inertia_kg_m2+h["blade_film_inertia_kg_m2"][-1]))
        history={key:np.array([row[key] for row in account]) for key in account[0]}
        audit=audit_energy(history,model.powertrain)
        assert audit["status"]=="passed",audit["channels"]
        if kind=="W":
            np.testing.assert_allclose(history["rpm"],h["rpm"],rtol=1e-9,atol=1e-8)
        omega = history["rpm"] * np.pi / 30
        momentum = history["effective_shaft_inertia_kg_m2"][:-1] * np.diff(omega, axis=0)
        moment_impulse = (history["shaft_drive_Nm"] - history["step_load_torque_Nm"]
                          + history["shaft_stop_Nm"])[:-1] * DT
        np.testing.assert_allclose(momentum, moment_impulse, rtol=1e-9, atol=1e-13)
        reports[kind]=dict(max_abs_shaft_momentum_error_Nms=float(np.max(abs(momentum-moment_impulse))),channels=audit["channels"],intervals=audit["intervals"],
            unresolved_film_energy_J=audit["unresolved_film_energy_J"].sum(axis=0),
            unresolved_film_momentum=audit["unresolved_film_momentum"].sum(axis=0),
            load_sampling_difference_J=audit["load_sampling_difference_J"].sum(axis=0))
    fixture, _, fixture_audit = response(model,np.zeros(4),np.array([[1.]*4,[0.]*4]),
                                        np.array([[0.]*4,[.01]*4]),energy=True)
    assert fixture_audit["status"]=="passed" and fixture["limited"][0].any()
    swapped=dict(old,Q=old["step_load_torque_Nm"],step_load_torque_Nm=old["Q"])
    wrong_pack=dict(old,Ibat=old["I"].sum(axis=1))
    assert audit_energy(swapped,model.powertrain)["status"]=="failed"
    assert audit_energy(wrong_pack,model.powertrain)["status"]=="failed"
    duplicate={key:np.concatenate((value,value[-1:])) for key,value in old.items()}
    try:
        audit_energy(duplicate,model.powertrain)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate terminal sample accepted")
    save_csv(output/"shaft.csv",rows)
    write(output/"energy.json",dict(arms=reports,reference_reproduced=True,
          negative_controls=["Q/Qstep swap","duplicate terminal time","unweighted pack current"],
          fixture="zero shaft speed, limited start, then power off",
          scope="prescribed targets and archived additive near/film loads and film inertia; shaft speed is solved",
          film_exchange="unresolved; separate variable-inertia terms, not energy residuals"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("stage",choices=("memory","contact","drive"))
    args=parser.parse_args()
    root=Path.cwd()
    frozen=json.loads(args.frozen.read_text())
    archive=root/frozen["archive"]
    for key in ("history.npz","config.json"):
        assert sha256(archive/key)==frozen["archive_sha256"][key]
    config=json.loads((archive/"config.json").read_text())
    verify_identity(config)
    h=read_history(archive/"history.npz",config)
    model = nominal_plant(root)
    verify_plant(model, frozen["resolved_config"])
    radius=model.propeller_map.params.D/2
    gravity=model.dry_body.gravity_mps2
    args.output.mkdir(parents=True)
    if args.stage=="memory":
        base,contrast=static(model.propeller_map,h["rpm"])
        memory_study(args.output,h,contrast,base,radius,gravity)
    elif args.stage=="contact":
        contact_study(args.output,root,model,h,radius,gravity)
    else:
        drive_study(args.output,model,h,radius,gravity)
    write(args.output/"provenance.json",dict(frozen_sha256=sha256(args.frozen),
          archive=frozen["archive"],rotor_ids=config["rotor_ids"],model_digest=model.model_digest,
          stage=args.stage,command=["python","-B","-m","amphisim.validation.contact_studies",
                                   str(args.frozen),str(args.output),args.stage]))


if __name__=="__main__":
    main()
