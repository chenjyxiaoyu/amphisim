"""Replay closed-loop samples at identical committed states and isolate model contributions."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.types import BodyState
from amphisim.results.reader import open_archive
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.simulation.step import Workspace, step
from amphisim.simulation.checkpoint import checkpoint_snapshot
from amphisim.validation.wave_crossings import _prescribed


SCENARIO = "spectrum_coupled_exit"
ABLATIONS = {
    "wake": {"wake_model": "off"},
    "vortex": {"rotor_vortex": False},
    "rotor_memory": {"rotor_memory_scale": 0.},
    "rotor_coupling": {"rotor_transition_model": "quasisteady"},
    "distributed_pressure": {"wave_load_model": "central"},
    "sectional": {"hull_hydro_model": "central"},
    "retained_water": {"hull_film_model": "off"},
    "near_water": {"near_water_model": "off"},
    "blade_inertia": {"blade_film_inertia": False},
    "blade_torque": {"blade_film_torque": False},
    "horizontal_hold": {"horizontal_position_hold": False},
}


def _channels(view, candidate):
    water = view.wet_diagnostics.water
    return {
        "local_clearance_m": water.local, "detection_clearance_m": water.detection,
        "water_weights": view.propeller.used, "rotor_thrust_N": view.propeller.T_N,
        "rotor_torque_Nm": view.propeller.Q_Nm, "wake_source_m": water.head,
        "carried_mass_kg": water.carried_mass, "blade_inertia_kg_m2": water.film.inertia_kg_m2,
        "blade_torque_Nm": water.film.torque_Nm, "force_W_N": view.loads.force_W,
        "moment_B_Nm": view.loads.moment_B, "extra_inertia": view.loads.extra_inertia,
        "duty": view.duty, "bus_V": view.electrical.bus.bus_V, "current_A": view.electrical.bus.I_A,
        "shaft_next_radps": candidate.shaft_speed_radps, "velocity_next_mps": candidate.body.velocity_W,
    }


def _adopted(view):
    terms = {}
    for group in view.loads.terms:
        for i, term_id in enumerate(group.ids):
            if group.adopted[i]:
                if term_id in terms:
                    raise ValueError(f"duplicate load {term_id}")
                terms[term_id] = np.r_[group.force_W[i], group.moment_B[i]]
    np.testing.assert_allclose(np.sum(list(terms.values()), axis=0),
                               np.r_[view.loads.force_W, view.loads.moment_B], atol=2e-12, rtol=0)
    water = view.wet_diagnostics.water
    extra = np.diag([water.carried_mass + view.wet_diagnostics.added_mass_kg] * 3 + [0.] * 3)
    if water.added_matrix is not None:
        assert view.wet_diagnostics.added_mass_kg == 0.
        extra += water.added_matrix
    np.testing.assert_allclose(view.loads.extra_inertia, extra, atol=2e-12, rtol=0)
    assert not ("incident.central" in terms and any(i.startswith("incident.section") for i in terms))
    assert not ("drag.water" in terms and any(i.startswith("drag.section") for i in terms))
    return terms


def _replays(root, coupled_archive, output):
    resolver = ScenarioResolver(root)
    def model(overrides):
        return prepare(resolver.resolve(SCENARIO, overrides=overrides), root)
    baseline = model({})
    variants = {name: model(overrides) for name, overrides in ABLATIONS.items()}
    history = coupled_archive.history
    masks = [history["blade_film_torque_Nm"], history["blade_film_inertia_kg_m2"],
             history["hull_pickup_kg"], history["near_thrust_N"], history["carried_water_kg"]]
    critical = {int(np.argmax(abs(values).reshape(len(values), -1).max(axis=1))) for values in masks}
    events = coupled_archive.assessment["crossings"]["local"]
    event_steps = {round(item["time_s"] / baseline.clock.dt_s) for items in events.values() for item in items}
    wanted = sorted({0, 2000, 7000, *range(3000, 5201, 20), *critical, *event_steps})
    snapshots = {}
    def retain(checkpoint):
        if checkpoint.state.step in wanted:
            snapshots[checkpoint.state.step] = checkpoint
    result = simulate(baseline, cancelled=lambda: wanted[-1] in snapshots, record=False, on_checkpoint=retain)
    assert result.status == "cancelled"
    initial, _ = initialize(baseline)
    states = {0: initial, **{i: item.state for i, item in snapshots.items()}}
    comparisons = {name: {"first_differences": {}, "first_changed_load_rows": {}} for name in variants}
    for k, state in sorted(states.items()):
        current, candidate = step(baseline, state, None, Workspace(), advance=True)
        reference, next_state = step(baseline, state, None, Workspace(), advance=True)
        assert current.t_s == history["t"][k]
        np.testing.assert_array_equal(current.duty, history["duty"][k])
        channels = _channels(current, candidate)
        equal = _channels(reference, next_state)
        for field in channels:
            np.testing.assert_array_equal(channels[field], equal[field], err_msg=field)
        base_terms = _adopted(current)
        for name, variant in variants.items():
            report = comparisons[name]
            # The wake-off variant owns no grid. All shared variables retain their source values.
            inputs = replace(state, medium=replace(state.medium, frame=None)) if name == "wake" else state
            changed, after = step(variant, inputs, None, Workspace(), advance=True)
            outputs, trial_terms = _channels(changed, after), _adopted(changed)
            for field, value in channels.items():
                report_fields = report["first_differences"]
                if field not in report_fields and not np.array_equal(value, outputs[field]):
                    report_fields[field] = {"step": k, "time_s": current.t_s,
                                            "baseline": np.asarray(value).tolist(),
                                            "variant": np.asarray(outputs[field]).tolist()}
            for field in base_terms.keys() | trial_terms.keys():
                a, b = base_terms.get(field), trial_terms.get(field)
                rows = report["first_changed_load_rows"]
                if field not in rows and not np.array_equal(a, b):
                    rows[field] = {"step": k, "time_s": current.t_s,
                                   "baseline": None if a is None else a.tolist(),
                                   "variant": None if b is None else b.tolist()}
    critical_step = max(critical)
    (output / "coupled-replay-checkpoint.json").write_text(
        json.dumps(checkpoint_snapshot(snapshots[critical_step]), allow_nan=False), encoding="utf-8",
    )
    return {"sample_steps": wanted, "scope": "first difference among sampled fixed states",
            "exact_replay": True, "adopted_load_sum_and_inertia_verified": True,
            "checkpoint_step": critical_step, "overrides": ABLATIONS, "variants": comparisons}


def _travel(root):
    settings = {"blade_film_inertia": False, "blade_film_torque": False}
    without, manifest = _prescribed(root, settings, scenario="travel_exit")
    inertia, _ = _prescribed(root, {**settings, "blade_film_inertia": True}, scenario="travel_exit")
    torque, _ = _prescribed(root, {**settings, "blade_film_torque": True}, scenario="travel_exit")
    both, _ = _prescribed(root, {}, scenario="travel_exit")
    np.testing.assert_array_equal(inertia["torque"], without["torque"])
    np.testing.assert_array_equal(both["torque"], torque["torque"])
    np.testing.assert_array_equal(both["thrust"], without["thrust"])
    resolved = ScenarioResolver(root).resolve("travel_exit")
    model = prepare(resolved, root)
    params = manifest["background_wave"]
    k = np.asarray(params["wavevector_radpm"])[0]
    speed = params["omega_radps"][0]
    height = params["amplitude_m"][0]
    phase = params["phase_rad"][0]
    points = np.array([[.14, -.14, -.1], [.3, .09, -.02]])
    for time in (0., .125, .5):
        independently = height * np.sin(speed * time + phase - points[:, :2] @ k)
        actual = model.wet_step.water.surface.sample(points, time).eta_m
        np.testing.assert_allclose(actual, independently, atol=2e-15, rtol=0)
    return {"physical_dt_s": model.clock.dt_s, "fixture_rpm": 1900., "sample_count": len(both["thrust"]),
            "phase_error_m_within": 2e-15, "wake_mode": model.wet_step.water.wake,
            "peak_disk_wet_fraction_change": float(np.ptp(both["disk_wet_fraction"], axis=0).max()),
            "peak_water_weight_change": float(np.ptp(both["used"], axis=0).max()),
            "peak_film_mass_kg": float(both["film_mass"].max()),
            "peak_torque_channel_difference_Nm": float(abs(torque["torque"] - without["torque"]).max()),
            "peak_inertia_channel_shaft_acceleration_difference_radps2":
                float(abs(inertia["shaft_acceleration"] - without["shaft_acceleration"]).max())}


def _near(root):
    resolver = ScenarioResolver(root)
    enabled = prepare(resolver.resolve("near_water_hover"), root)
    disabled = prepare(resolver.resolve("near_water_hover", overrides={"near_water_model": "off"}), root)
    a, _ = initialize(enabled)
    b, _ = initialize(disabled)
    radius = enabled.propeller_map.params.D / 2
    # Change altitude only. Replay at the same shaft speeds in both models.
    scan = {}
    for ratio in (1., 2., 4., .48 / radius):
        body = BodyState([0., 0., radius * ratio - .08], np.zeros(3), [1, 0, 0, 0], np.zeros(3))
        x, _ = step(enabled, replace(a, body=body), None, Workspace(), advance=False)
        y, _ = step(disabled, replace(b, body=body, shaft_speed_radps=a.shaft_speed_radps), None, Workspace(), advance=False)
        near = x.wet_diagnostics.water.near
        scan[str(ratio)] = {"height_clipped": near.height_clipped.tolist(),
                            "delta_thrust_N": (x.propeller.T_N - y.propeller.T_N).tolist(),
                            "delta_torque_Nm": (x.propeller.Q_Nm - y.propeller.Q_Nm).tolist()}
    assert all(scan[str(.48 / radius)]["height_clipped"])
    return scan


def _archive_summary(archive):
    history, config = archive.history, archive.config["resolved_config"]
    result = {"samples": len(history["t"]), "checks": archive.assessment["checks"],
              "metrics": archive.assessment["metrics"], "crossings": archive.assessment["crossings"]}
    cap = config["propulsion"]["motor"]["params"]["current_limit_A"]
    dt = archive.config["runtime"]["dt_s"]
    result["current_limit_active_s"] = float((history["I"][:-1] >= cap - 1e-9).any(axis=1).sum() * dt)
    if "desired_thrust_axis_world" in history:
        z = history["desired_thrust_axis_world"][history["control_updated"], 2]
        limit = config["controller"]["priority_tilt_rad"]
        tilt = np.arccos(np.clip(z, -1., 1.))
        assert (tilt <= limit + 1e-10).all()
        result.update(peak_requested_tilt_deg=float(np.rad2deg(tilt.max())),
                      requested_tilt_limit_deg=float(np.rad2deg(limit)),
                      initial_command_wrench=history["requested_wrench"][0].tolist(),
                      initial_allocated_wrench=history["allocated_wrench"][0].tolist())
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    options.output.mkdir(parents=True, exist_ok=True)
    baseline = open_archive(options.archive_root / SCENARIO)
    scenarios = ("attitude_priority_hover", "near_water_hover", "near-off", "attitude_priority_inverted",
                 "attitude_priority_inclined_exit", "inclined-no-hold", "travel_exit", SCENARIO)
    archives = {name: baseline if name == SCENARIO else open_archive(options.archive_root / name)
                for name in scenarios}
    summary = {"closed_loop": {name: _archive_summary(archive) for name, archive in archives.items()},
               "near_water_fixed_state": _near(root), "travel_prescribed": _travel(root),
               "coupled_replays": _replays(root, baseline, options.output)}
    (options.output / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
