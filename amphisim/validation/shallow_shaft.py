"""S06 prescribed-kinematics, recorded-duty shaft and correction audit."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from amphisim.core.frames import rotation_WB
from amphisim.motor import advance
from amphisim.propeller import blade_film, near_water
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_boundary import load, protocol
from amphisim.validation.contact_closed import WAVE, make_model
from amphisim.validation.contact_control import read_json
from amphisim.validation.contact_inputs import nominal_plant
from amphisim.validation.drive_energy import audit_energy
from amphisim.validation.paired_trials import write
from amphisim.validation.shallow_contact import history_weights


def simulate_shafts(model, h, weights, *, near, film, zero_thickness=False, initial_state=None):
    water = model.wet_step.water
    radius = model.propeller_map.params.D / 2
    band = model.propeller_map.params.band_m
    dt = model.clock.dt_s
    params = replace(water.blade, inertia=water.blade.inertia and film,
                     torque=water.blade.torque and film,
                     thickness_m=0. if zero_thickness else water.blade.thickness_m)
    initial = h["rpm"][0] * np.pi / 30
    speed, voltage, wetness = initial, None, None
    if initial_state is not None:
        speed = np.asarray(initial_state["shaft_speed_radps"])
        voltage = initial_state["previous_bus_V"]
        wetness = initial_state["medium"]["film_wetness"]
    rows = []
    up = np.asarray([max(0., rotation_WB(q)[2,2]) for q in h["quaternion_wxyz"]])
    prop = model.propeller_map
    density = model.wet_step.hull.water_density_kg_m3
    for i, (t, duty, w) in enumerate(zip(h["t"], h["duty"], weights, strict=True)):
        rpm = speed * (30 / np.pi)
        air, wet = prop.lookup(rpm, "air"), prop.lookup(rpm, "water")
        fraction = h["disk_wet_fraction"][i]
        local = h["height_local_m"][i]
        correction = near_water.evaluate(water.near if near else None,
            background_clearance_m=h["height_background_m"][i], radius_m=radius,
            air_thrust_N=air.T_N, air_torque_Nm=air.Q_Nm,
            thrust_water_weight=w[:,0], torque_water_weight=w[:,1],
            wet_fraction=fraction, up_cosine=up[i])
        raw = blade_film.evaluate(params, wetness, fraction, speed, local, w[:,1],
            air.Q_Nm, np.zeros(4), radius=radius, band=band, density=density, dt_s=dt)
        adopted = np.maximum(0., raw.torque_Nm - np.maximum(correction.torque_increment_Nm, 0.))
        direct_T = w[:,0]*(wet.T_N-air.T_N)
        direct_Q = w[:,1]*(wet.Q_Nm-air.Q_Nm)
        thrust = air.T_N + direct_T + correction.thrust_increment_N
        torque = air.Q_Nm + direct_Q + correction.torque_increment_Nm + adopted
        result = advance(duty, speed, torque, dt, model.powertrain, model.shaft_layout,
            film_inertia_kg_m2=raw.inertia_kg_m2, previous_bus_V=voltage, step=i, time_s=t,
            solve_bus=model.implementations[("powertrain", "shared_bus")])
        b, s = result.bus, result.shaft
        bad = ((abs(s.residual_Nm) > 1e-10) | (b.I_A < -1e-12)
               | (b.I_A > model.powertrain.current_limit_A + 1e-10)
               | (b.effective_duty < 0) | (b.effective_duty > duty + 1e-12)
               | (duty < 0) | (duty > 1))
        if not b.converged or abs(b.residual_V) >= 1e-8 or bad.any():
            raise ValueError(f"interval {i}, t={t}: bus residual {b.residual_V}, shaft residuals "
                             f"{s.residual_Nm}, current {b.I_A}, requested duty {duty}, "
                             f"effective duty {b.effective_duty}")
        rows.append(dict(t=t, rpm=rpm, duty=duty, T=thrust, Q=torque, I=b.I_A, Ibat=b.pack_A,
            bus=b.bus_V, bus_residual_V=b.residual_V, effective_duty=b.effective_duty,
            esc_loss_W=b.esc_loss_W, shaft_drive_Nm=b.drive_Nm, shaft_stop_Nm=s.stop_reaction_Nm,
            step_load_torque_Nm=s.Qstep_Nm,
            shaft_reaction_x_Nm=s.reaction_torque_B_Nm[:,0],
            shaft_reaction_y_Nm=s.reaction_torque_B_Nm[:,1],
            shaft_reaction_z_Nm=s.reaction_torque_B_Nm[:,2],
            effective_shaft_inertia_kg_m2=s.effective_inertia_kg_m2, residual_Nm=s.residual_Nm,
            direct_T=direct_T, direct_Q=direct_Q, near_T=correction.thrust_increment_N,
            near_Q=correction.torque_increment_Nm, film_raw_Q=raw.torque_Nm,
            film_deduction_Q=raw.torque_Nm-adopted, film_Q=adopted,
            film_mass_kg=raw.mass_kg, film_inertia_kg_m2=raw.inertia_kg_m2))
        if i + 1 < len(weights):
            speed, voltage, wetness = s.omega_next_radps, b.bus_V, raw.next_wetness
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def validate_energy(h, model):
    result = audit_energy(h, model.powertrain)
    mid = (h["rpm"][1:] + h["rpm"][:-1]) * np.pi / 60
    dt = np.diff(h["t"])[:,None]
    momentum = h["effective_shaft_inertia_kg_m2"][:-1] * np.diff(h["rpm"], axis=0) * np.pi/30
    applied = (h["shaft_drive_Nm"] - h["step_load_torque_Nm"] + h["shaft_stop_Nm"])[:-1] * dt
    tolerance = (1e-10 * np.maximum(1., np.abs(applied)/dt) * dt +
        8*np.finfo(float).eps * (np.abs(h["rpm"][:-1])+np.abs(h["rpm"][1:])) * np.pi/30
        * h["effective_shaft_inertia_kg_m2"][:-1])
    bad = np.argwhere(np.abs(momentum - applied) > tolerance)
    if result["status"] != "passed" or bad.size:
        raise ValueError(f"energy audit failed {result['channels']}; first momentum interval/rotor {bad[:1]}")
    result.update(momentum_error_Nms=momentum-applied, midpoint_radps=mid)
    return result


def negative_controls(h, model):
    swapped = dict(h, Q=h["step_load_torque_Nm"], step_load_torque_Nm=h["Q"])
    wrong = dict(h, Ibat=h["I"].sum(axis=1))
    found = {}
    for name, bad in (("swap_Q_and_Qstep", swapped), ("incorrect_pack_current", wrong)):
        result = audit_energy(bad, model.powertrain)
        assert result["status"] == "failed", name
        found[name] = {key: value["first_failure"] for key, value in result["channels"].items()
                       if value["first_failure"] is not None}
    try:
        audit_energy({k: np.concatenate((v,v[-1:])) for k,v in h.items()}, model.powertrain)
    except ValueError as error:
        found["duplicate_terminal"] = str(error)
    else:
        raise ValueError("repeated terminal interval was accepted")
    return found


def emit(writer, name, h, audited, ids):
    keys = [key for key in h if key != "t"]
    energy = [key for key in audited if key.endswith("_J") and isinstance(audited[key],np.ndarray)]
    if writer is None:
        raise ValueError("missing shaft CSV writer")
    for i,t in enumerate(h["t"][:-1]):
        for j,ident in enumerate(ids):
            vals = [h[k][i,j] if h[k].ndim == 2 else h[k][i] for k in keys]
            joules = [audited[k][i,j] if audited[k].ndim == 2 else audited[k][i] for k in energy]
            writer.writerow(dict(arm=name, interval=i, t_s=t, rotor=ident, next_rpm=h["rpm"][i+1,j],
                                **dict(zip(keys, vals, strict=True)),
                                **dict(zip(energy,joules,strict=True)),
                                load_W=h["step_load_torque_Nm"][i,j]*audited["midpoint_radps"][i,j],
                                motor_W=h["shaft_drive_Nm"][i,j]*audited["midpoint_radps"][i,j],
                                momentum_error_Nms=audited["momentum_error_Nms"][i,j]))


def run(source, replay, bounds, output):
    candidate = read_json(bounds)
    if (not candidate["passed"] or candidate["replay_sha256"] != sha256(replay/"replay.json")
            or candidate["source_sha256"] != sha256(source/"peaks.json")
            or candidate["matrix_sha256"] != sha256(bounds.with_name("target-matrix.csv"))):
        raise ValueError("S05 evidence is missing or incompatible")
    h, trial = load(source, replay, "H15")
    model = nominal_plant(Path.cwd())
    protocol(h, trial, model)
    output.mkdir(parents=True)
    reference = simulate_shafts(model, h, h["weight_used"], near=True, film=True)
    for key in ("rpm", "T", "Q", "I", "bus", "Ibat", "effective_duty"):
        np.testing.assert_allclose(reference[key], h[key], atol=1e-8, rtol=1e-9, err_msg=key)
    corrections = {}
    reports = {}
    switches = {}
    props = model.propeller_map.params
    w = history_weights(h["disk_point_clearance_m"], model.wet_step.grid, props.band_m,
                        props.D/2, model.dry_body.gravity_mps2, model.clock.dt_s)
    joint, joint_trial = load(source, replay, "joint17")
    joint_model = make_model(Path.cwd(), WAVE, "joint", .001, 1., 17)
    protocol(joint, joint_trial, joint_model)
    with (output/"shaft.csv").open("x",newline="") as stream:
        writer = None
        for name, current_model, current_h, weights, near, film, zero in (
            ("H_reference",model,h,h["weight_used"],True,True,False),
            ("near0_film0",model,h,w,False,False,False),
            ("near0_film1",model,h,w,False,True,False),
            ("near1_film0",model,h,w,True,False,False),
            ("near1_film1",model,h,w,True,True,False),
            ("zero_thickness",model,h,w,True,True,True),
            ("joint17_reference",joint_model,joint,joint["weight_used"],True,True,False)):
            trace = reference if name == "H_reference" else simulate_shafts(
                current_model,current_h,weights,near=near,film=film,zero_thickness=zero)
            audit = validate_energy(trace,current_model)
            if writer is None:
                fields = ["arm","interval","t_s","rotor","next_rpm",*[k for k in trace if k!="t"],
                          *[k for k in audit if k.endswith("_J") and isinstance(audit[k],np.ndarray)],
                          "load_W","motor_W","momentum_error_Nms"]
                writer = csv.DictWriter(stream,fields)
                writer.writeheader()
            emit(writer,name,trace,audit,trial["rotor_ids"])
            reports[name] = dict(status=audit["status"],intervals=audit["intervals"],channels=audit["channels"],
                max_bus_residual_V=np.max(abs(trace["bus_residual_V"][:-1])),
                max_shaft_residual_Nm=np.max(abs(trace["residual_Nm"][:-1])),
                max_momentum_error_Nms=np.max(abs(audit["momentum_error_Nms"])),
                unresolved_film_energy_J=audit["unresolved_film_energy_J"].sum(axis=0),
                unresolved_film_momentum=audit["unresolved_film_momentum"].sum(axis=0))
            if name.startswith("near") or zero:
                keys = ("T","Q","effective_shaft_inertia_kg_m2","film_raw_Q","film_deduction_Q",
                        "film_Q","film_mass_kg","film_inertia_kg_m2","near_T","near_Q")
                corrections[name] = {k: np.max(np.abs(trace[k]),axis=0) for k in keys}
                switches[name]={k:trace[k] for k in keys[:3]}
                if zero:
                    for k in keys[3:8]:
                        np.testing.assert_array_equal(trace[k],0.)
            if name == "joint17_reference":
                np.testing.assert_allclose(trace["rpm"],joint["rpm"],atol=1e-8,rtol=1e-9)
                i = np.argmin(abs(joint["t"]-5.365))
                j = trial["rotor_ids"].index("M3")
                assert trace["I"][i,j] == 0 and trace["rpm"][i+1,j] < trace["rpm"][i,j]
                reports[name]["M3_reimmersion"] = dict(t_s=joint["t"][i], current_A=trace["I"][i,j],
                    Q_Nm=trace["Q"][i,j],Qstep_Nm=trace["step_load_torque_Nm"][i,j],
                    rpm_before=trace["rpm"][i,j],rpm_after=trace["rpm"][i+1,j],
                    shaft_delta_J=audit["shaft_delta_J"][i,j],drive_J=audit["drive_J"][i,j],
                    discrete_load_J=audit["discrete_load_J"][i,j], idle_loss_J=audit["idle_loss_J"][i,j],
                    unresolved_film_energy_J=audit["unresolved_film_energy_J"][i,j])
    interaction = {k: switches["near1_film1"][k]-switches["near1_film0"][k]
                       -switches["near0_film1"][k]+switches["near0_film0"][k]
                   for k in switches["near1_film1"]}
    identity = dict(command=sys.argv,bounds_sha256=sha256(bounds),replay_sha256=sha256(replay/"replay.json"),
                    shaft_sha256=sha256(output/"shaft.csv"))
    write(output/"corrections.json",dict(identity, arms=corrections,
        interaction_scope="own shaft speed and own film for each arm", interaction_peak={k: np.max(abs(v),axis=0)
        for k,v in interaction.items()}, interaction_integral={k: np.diff(h["t"]) @ v[:-1] for k,v in interaction.items()}))
    write(output/"energy.json",dict(identity, arms=reports, historical_rpm_reproduced=True,
        unknown_film_flux="variable inertia terms are reported separately; physical flux is unknown",
        negative_controls=negative_controls(reference,model)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "replay", "bounds", "output"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
