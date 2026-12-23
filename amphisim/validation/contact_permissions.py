"""Verify historical and limited observation permissions for the contact study."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.control.observations import ObservationTimeout
from amphisim.results.reader import read_history
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step
from amphisim.validation.contact_baseline import sha256, verify_identity
from amphisim.validation.model_uncertainty import pair


DT = .001


def models(root, delay=0., max_age=.008, plant_trial=None):
    entry = json.loads((root / "simulation.json").read_text())
    scenario, surface = entry.pop("scenario"), entry.pop("water_surface")
    del entry["_说明"], entry["output_root"]
    resolver = ScenarioResolver(root)
    historical = resolver.resolve(scenario, overrides=entry, water_surface=surface)
    entry.update(observation_mode="limited", limited_sensor={
        "period_s": DT, "delay_s": delay, "max_age_s": max_age,
        "noise_std": 0., "bias": 0., "seed": 0,
    })
    limited = resolver.resolve(scenario, overrides=entry, water_surface=surface)
    return prepare(historical, root), prepare(limited, root, plant_trial=plant_trial)


def historical_replay(model, history):
    state, _ = initialize(model)
    workspace = Workspace()
    maximum = {"duty": 0., "command_curve_weights": 0.}
    for index, stamp in enumerate(history["t"]):
        view, state = step(model, state, None, workspace, advance=index < model.clock.intervals)
        assert view.t_s == stamp and view.control_updated == history["control_updated"][index]
        for key, value in (("duty", view.duty), ("command_curve_weights", view.command_weights)):
            archived = history[key][index]
            np.testing.assert_allclose(value, archived, rtol=1e-12, atol=1e-12,
                                       err_msg=f"{key}, sample {index}")
            maximum[key] = max(maximum[key], float(np.max(np.abs(value - archived))))
    return {"samples": len(history["t"]), "max_abs_difference": maximum}


def isolation(limited, perturbed):
    state, _ = initialize(limited)
    reference = limited.reference(0.)
    baseline, next_baseline = step(limited, state, reference, Workspace(), advance=True)

    evaluate = perturbed.wet_step.evaluate

    def with_hidden_changes(*args):
        loads = evaluate(*args)
        prop = replace(loads.propeller, used=np.full((4, 2), .37))
        return replace(loads, propeller=prop, local_clearance=loads.local_clearance + .2)

    changed = replace(perturbed, wet_step=replace(perturbed.wet_step, evaluate=with_hidden_changes))
    alternate, next_alternate = step(changed, state, reference, Workspace(), advance=True)
    np.testing.assert_array_equal(alternate.duty, baseline.duty)
    np.testing.assert_array_equal(alternate.command_weights, baseline.command_weights)
    np.testing.assert_array_equal(alternate.control_command.rpm, baseline.control_command.rpm)
    assert next_alternate.priority == next_baseline.priority
    assert next_alternate.height_integral_m_s == next_baseline.height_integral_m_s
    assert not np.array_equal(alternate.propeller.used, baseline.propeller.used)
    assert not np.array_equal(alternate.wet_diagnostics.hub_clearance_m,
                              baseline.wet_diagnostics.hub_clearance_m)
    assert alternate.electrical.bus.bus_V != baseline.electrical.bus.bus_V

    def with_dry_switch(*args):
        loads = evaluate(*args)
        return replace(loads, detection_clearance=np.full(4, .1))

    dry = replace(perturbed, wet_step=replace(perturbed.wet_step, evaluate=with_dry_switch))
    observed, _ = step(dry, state, reference, Workspace(), advance=True)
    assert baseline.command_weights.all() and not observed.command_weights.any()
    assert not np.array_equal(observed.duty, alternate.duty)
    return {"hidden_changes": ["actual T/Q weights", "local clearance", "object battery voltage"],
            "control_and_candidate_unchanged": True, "wet_switch_changes_command": True,
            "baseline_bus_V": float(baseline.electrical.bus.bus_V),
            "perturbed_bus_V": float(alternate.electrical.bus.bus_V)}


def timing(model, delay_steps):
    state, _ = initialize(model)
    initial_duty = state.duty.copy()
    workspace = Workspace()
    for index in range(delay_steps + 1):
        view, state = step(model, state, None, workspace, advance=True)
        assert view.control_updated == (index == delay_steps)
        if index < delay_steps:
            np.testing.assert_array_equal(view.duty, initial_duty)
            assert view.observed_time_s == -1.
        else:
            assert view.observed_time_s == 0.
    return {"delay_s": delay_steps * DT, "held_steps": delay_steps,
            "first_update_s": view.t_s, "first_measurement_s": view.observed_time_s}


def audit(root, frozen_path):
    frozen = json.loads(frozen_path.read_text())
    archive = root / frozen["archive"]
    for name in ("config.json", "history.npz"):
        if sha256(archive / name) != frozen["archive_sha256"][name]:
            raise ValueError(f"frozen archive mismatch: {name}")
    config = json.loads((archive / "config.json").read_text())
    verify_identity(config)
    historical, limited = models(root)
    h, c = historical.manifest(), limited.manifest()
    assert h["model_digest"] == frozen["resolved_config"]["model_digest"]
    assert h["observations"] == config["resolved_config"]["observations"]
    assert historical.uses_exit_weights and not limited.uses_exit_weights
    assert h["propulsion_sides"]["controller"] == c["propulsion_sides"]["controller"]
    assert c["observations"]["sensor_timing"] == limited.sensor.settings(DT)
    _, perturbed = models(root, plant_trial={"factor": "open_circuit_voltage_V", "multiplier": .9})
    assert perturbed.manifest()["propulsion_sides"]["controller"] == c["propulsion_sides"]["controller"]
    report = isolation(limited, perturbed)
    delays = [timing(limited if delay == 0 else models(root, delay * DT)[1], delay)
              for delay in (0, 2, 5)]
    _, expires = models(root, delay=.005, max_age=.002)
    state, _ = initialize(expires)
    for _ in range(3):
        _, state = step(expires, state, None, Workspace(), advance=True)
    try:
        step(expires, state, None, Workspace(), advance=True)
    except ObservationTimeout as exc:
        timeout = {"step": state.step, "reason": str(exc)}
    else:
        raise AssertionError("expected observation timeout")
    rejected = pair({"status": "complete", "manifest": h}, {"status": "complete", "manifest": c})
    assert rejected == {"valid": False, "reason": "observations mismatch"}
    return {
        "frozen_manifest_sha256": sha256(frozen_path), "archive": frozen["archive"],
        "H": h, "C": c, "isolation": report, "timing": delays, "timeout": timeout,
        "comparison": rejected,
        "C_controller_inputs": {
            "motion_and_rpm": "latest timestamped position, velocity, attitude, angular velocity and shaft speed",
            "wet_switch": "detection-surface hub clearance < 0, filtered then thresholded at 0.5",
            "hydrostatics": "nominal calm-water estimate from observed pose",
            "other": "reference, committed controller history, nominal propulsion and gains",
        },
        "historical_replay": historical_replay(historical, read_history(archive / "history.npz", config)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(Path.cwd(), args.frozen_manifest)
    report["command"] = ["python", "-B", "-m", "amphisim.validation.contact_permissions",
                         str(args.frozen_manifest), str(args.output)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write("\n")


if __name__ == "__main__":
    main()
