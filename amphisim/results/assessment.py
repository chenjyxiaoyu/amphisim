"""Scenario acceptance and independent read-only evidence."""

import numpy as np

from amphisim.results.evaluation import evaluate
from amphisim.results.crossing import detect_crossings
from amphisim.results.domains import assess_domains, unknown_domains
from amphisim.results.still_water import assess_still, object_current_limit


def assess(history, manifest: dict, rules=None) -> dict:
    """Evaluate numeric health and evidence domains without re-running physics."""
    history = {k:v for k,v in history.items() if k != "step_t"}
    if rules and set(rules) - {"height_m"}:
        raise ValueError("unknown mission rule")
    height = (rules or {}).get("height_m", .025)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("height_m must be finite and positive")
    resolved = manifest.get("resolved_config", {})
    ids = resolved.get("rotor_ids", manifest.get("rotor_ids", ()))
    reason = None
    try:
        report = _assess_acceptance(history, manifest)
    except (KeyError, IndexError, ValueError, np.linalg.LinAlgError) as error:
        reason = f"unavailable: {error}"
        report = dict(passed=False, checks={}, crossings={}, metrics={}, first_failure=None,
                      rules_version="incomplete_evidence", warnings=[reason])
    if manifest.get("status") != "complete":
        domains = unknown_domains(ids, "incomplete_run")
    else:
        try:
            domains = assess_domains(history, resolved)
        except (KeyError, ValueError, IndexError) as error:
            domains = unknown_domains(ids, str(error))
    report["domains"] = domains
    report["evaluation"] = evaluate(history, manifest, report, height, reason)
    return report


def _assess_acceptance(history, manifest: dict) -> dict:
    scenario = manifest["resolved_config"]["scenario"]
    if scenario["crossing"] != "hover":
        return assess_still(history, manifest)
    checks = {}
    failures = []
    evidence = {"evidence_level": "numerical_dry_hover", "warnings": []}
    metrics = {}
    runtime = manifest["runtime"]
    dt = runtime["dt_s"]

    def rule(name, good, channel):
        bad = np.flatnonzero(~np.asarray(good, dtype=bool))
        checks[name] = not bad.size
        if bad.size:
            index = int(bad[0])
            failures.append({"check": name, "step": index, "time_s": index * dt, "channel": channel})

    if manifest["status"] != "complete":
        rule("run_complete", False, "runtime")
        failure = manifest.get("failure")
        if manifest["status"] == "cancelled":
            index = min(runtime["intervals"], (manifest.get("last_valid_step") if manifest.get("last_valid_step") is not None else -1) + 1)
            failures[0].update(step=index, time_s=index * dt)
        if failure is not None:
            failures[0] = {"check": "run_complete", **failure}
        return {"passed": False, "checks": checks, "crossings": {}, "metrics": metrics,
                "first_failure": failures[0], "rules_version": "dry_hover_v1", **evidence}

    count = len(history["t"])
    rule("sample_count", count == runtime["intervals"] + 1, "t")
    usable = count
    for name, array in history.items():
        rule(f"finite_{name}", np.isfinite(array).reshape(len(array), -1).all(axis=1), name)
        if not checks[f"finite_{name}"]:
            usable = min(usable, failures[-1]["step"])
    if usable:
        history = {name: array[:usable] for name, array in history.items()}
        count = usable
        rule("physics_clock", history["t"] == np.arange(count) * dt, "t")
        rule("unit_attitude", abs(np.linalg.norm(history["quaternion_wxyz"], axis=1) - 1) <= 1e-9,
             "quaternion_wxyz")
        rule("positive_effective_inertia", np.linalg.eigvalsh(history["effective_inertia"])[:, 0] > 0,
             "effective_inertia")
        rule("shaft_speed_in_map", (~history["rpm_clipped"] & (history["rpm"] >= 0)).all(axis=1), "rpm")
        current_limit = object_current_limit(manifest["resolved_config"])
        rule("winding_current_in_range", ((history["I"] >= 0) & (history["I"] <= current_limit)).all(axis=1), "I")
        rule("bus_converged", history["bus_converged"] & (history["bus"] >= 0)
             & (abs(history["bus_residual_V"]) < 1e-8), "bus")
        rule("body_residual", (history["solve_residual"] >= 0) & (history["solve_residual"] <= 1e-10),
             "solve_residual")
        rule("duty_in_range", ((history["duty"] >= 0) & (history["duty"] <= 1)).all(axis=1), "duty")
        position = history["position_world_m"]
        scenario = manifest["resolved_config"]["scenario"]
        held = scenario["horizontal_position_hold"]
        horizontal = np.linalg.norm(position[:, :2] - (0 if held else position[0, :2]), axis=1)
        height_error = abs(position[:, 2] - scenario["reference"]["target_z_m"])
        if held:
            rule("horizontal_tracking", horizontal[-1] <= 0.01, "position_world_m")
            if not checks["horizontal_tracking"]:
                failures[-1].update(step=count - 1, time_s=(count - 1) * dt)
        else:
            rule("horizontal_drift", horizontal <= 0.001, "position_world_m")
        rule("height_tracking", height_error < 0.025, "position_world_m")
        tilt = np.arccos(np.clip(1 - 2 * np.sum(history["quaternion_wxyz"][:, 1:3]**2, axis=1), -1, 1))
        metrics.update(horizontal_drift_m=float(horizontal.max()),
                       max_height_error_m=float(height_error.max()),
                       peak_current_A=float(history["I"].max()),
                       rpm_clipped_fraction=float(history["rpm_clipped"].mean()),
                       peak_bus_residual_V=float(abs(history["bus_residual_V"]).max()),
                       peak_tilt_rad=float(tilt.max()),
                       peak_tilt_time_s=float(history["t"][tilt.argmax()]), assessed_samples=count)
        if "near_outside" in history:
            rotor_ids = manifest["resolved_config"]["rotor_ids"]
            events = detect_crossings(history["t"], history["height_local_m"], rotor_ids)
            rule("no_unintended_crossing", not events and (history["disk_min_clearance_m"] > 0).all(),
                 "disk_min_clearance_m")
            radius = manifest["resolved_config"]["propulsion"]["propeller"]["params"]["D"] / 2
            metrics.update(
                initial_hub_clearance_m=history["height_background_m"][0].tolist(),
                initial_height_over_radius=(history["height_background_m"][0] / radius).tolist(),
                near_water_clipped_s_per_rotor=(history["near_outside"][:-1].sum(axis=0) * dt).tolist(),
                peak_near_thrust_increment_N=float(abs(history["near_thrust_N"]).max()),
                peak_near_torque_increment_Nm=float(abs(history["near_torque_Nm"]).max()),
                unintended_crossings=len(events),
            )
    trim = manifest.get("trim")
    trim_fields = ("force_residual_W_N", "moment_residual_B_Nm", "shaft_torque_residual_Nm")
    tolerances = (1e-5, 1e-6, 1e-8)
    rule("trim_balance", trim is not None and all(
        np.max(np.abs(trim[field])) <= limit for field, limit in zip(trim_fields, tolerances, strict=True)
    ), "trim")
    return {"passed": all(checks.values()), "checks": checks, "crossings": {}, "metrics": metrics,
            "first_failure": min(failures, key=lambda item: item["step"]) if failures else None,
            "rules_version": "dry_hover_v1", **evidence}
