"""Read-only evidence on the original sample clock, independent of scenario success."""

from dataclasses import asdict

import numpy as np

from amphisim.results.crossing import detect_crossings

VERSION = "physics_assessment_v1"


def item(status, basis, unit="1", scope="recorded samples", *, reason=None, first=None, **values):
    return dict(status=status, basis=basis, unit=unit, scope=scope, reason=reason,
                first_anomaly=first, **values)


def aggregate(parts, basis):
    failed = [v for v in parts.values() if v["status"] == "failed"]
    missing = [k for k, v in parts.items() if v["status"] == "unknown"]
    first = min((v["first_anomaly"] for v in failed if v["first_anomaly"]),
                key=lambda x: x["step"], default=None)
    return item("failed" if failed else "unknown" if missing else "passed", basis,
                reason=", ".join(missing) or None, first=first, checks=parts)


def location(t, index, channel, offset, rotor=None):
    return dict(step=int(index + offset), time_s=float(t[index]) if np.isfinite(t[index]) else None,
                channel=channel, rotor=rotor)


def check(h, key, invalid, unit, bound, offset, ids):
    if key not in h or not len(h[key]):
        return item("unknown", key, unit, bound, reason="missing_samples")
    if bound != "finite" and not np.isfinite(h[key]).all():
        return item("unknown", key, unit, bound, reason="nonfinite_input")
    bad = np.asarray(invalid(h[key]))
    if not bad.any():
        return item("passed", key, unit, bound)
    index = np.unravel_index(bad.argmax(), bad.shape)
    rotor = ids[index[1]] if bad.ndim >= 2 and len(ids) == bad.shape[1] and key != "quaternion_wxyz" else None
    return item("failed", key, unit, bound, first=location(h["t"], index[0], key, offset, rotor))


def residual_valid(values):
    return (values >= 0) & (values <= 1e-10)


def diagnostics(h, offset, ids, dt, limit, wet):
    def rule(key, mask, unit, bound):
        return check(h, key, mask, unit, bound, offset, ids)

    numerical = {
        "clock": rule("t", lambda t: t != (offset + np.arange(len(t))) * dt, "s", "integer clock"),
        "bus": rule("bus_converged", np.logical_not, "1", "true"),
        "bus_residual": rule("bus_residual_V", lambda x: abs(x) >= 1e-8, "V", "abs < 1e-8"),
        "body": rule("solve_residual", lambda x: ~residual_valid(x), "1", "[0,1e-10]"),
        "attitude": rule("quaternion_wxyz", lambda q: abs(np.linalg.norm(q, axis=1)-1) > 1e-9,
                         "1", "unit norm within 1e-9"),
    }
    for key in ("position_world_m", "velocity_world_mps", "rpm", "T", "Q"):
        if key not in h:
            numerical[key] = item("unknown", key, reason="missing_samples")
    for key, values in h.items():
        if not np.isfinite(values).all():
            numerical["finite_" + key] = rule(key, lambda x: ~np.isfinite(x), "1", "finite")
    physics = {
        "speed": rule("rpm", lambda x: x < 0, "rpm", ">= 0"),
        "duty": rule("duty", lambda x: (x < 0) | (x > 1), "1", "[0,1]"),
        "bus": rule("bus", lambda x: x < 0, "V", ">= 0"),
        "current": (rule("I", lambda x: (x < 0) | (x > limit), "A", f"[0,{limit}]")
                    if limit is not None else item("unknown", "I", "A", reason="missing_limit")),
        "inertia": rule("effective_inertia", lambda x: np.linalg.eigvalsh(x)[:, 0] <= 0,
                        "kg, kg·m, kg·m²", "positive definite"),
    }
    if wet:
        for key in ("disk_wet_fraction", "weight_target", "weight_used"):
            physics[key] = rule(key, lambda x: (x < 0) | (x > 1), "1", "[0,1]")
    return aggregate(numerical, "solver and finite samples"), aggregate(physics, "recorded physical bounds")


def geometry(h, ids, dry):
    result = {}
    for surface in ("background", "local"):
        field = "height" if dry else f"height_{surface}_m"
        if field not in h or not len(h[field]) or not ids:
            result[surface] = item("unknown", field, "s", reason="missing_clearance_or_clock")
            continue
        try:
            events = detect_crossings(h["t"], h[field], ids)
        except ValueError:
            result[surface] = item("unknown", field, "s", reason="invalid_clearance_or_clock")
            continue
        result[surface] = item("observed" if events else "no_event", field, "s",
                               "hub sign change", events=[asdict(e) for e in events], rotor_ids=list(ids))
    return result


def mission(h, scenario, report, height, offset, reason, local):
    if reason:
        return item("not_evaluable", "scenario task", reason=reason)
    hover = scenario["crossing"] == "hover"
    t = h["t"]
    checks = report["checks"]
    error = abs(h["position_world_m"][:, 2] - scenario["reference"]["target_z_m"])
    bad = np.flatnonzero(error >= height) if hover else ([len(t)-1] if error[-1] >= height else [])
    parts = {"height": item("failed" if len(bad) else "passed", "position_world_m", "m",
                            "whole hover" if hover else "terminal", limit_exclusive=height,
                            error=float(error.max() if hover else error[-1]),
                            first=location(t, bad[0], "height", offset) if len(bad) else None)}
    if hover and scenario.get("near_water_model", "off") != "off":
        if local["status"] == "unknown" or "disk_min_clearance_m" not in h:
            return item("not_evaluable", "scenario task", reason="missing_contact_evidence", checks=parts)
        contact = check(h, "disk_min_clearance_m", lambda x: x <= 0, "m", "> 0", offset, local["rotor_ids"])
        if local["events"]:
            event = local["events"][0]
            index = int(np.searchsorted(t, event["time_s"]))
            first = contact["first_anomaly"]
            if not first or event["time_s"] < first["time_s"]:
                contact.update(status="failed", basis="height_local_m sign change",
                               first_anomaly=dict(step=index+offset, time_s=event["time_s"],
                                                  channel="height_local_m", rotor=event["rotor_id"]))
        parts["no_unintended_crossing"] = contact
    for key in ("horizontal_tracking", "horizontal_drift",
                "background_crossing", "local_crossing", "final_horizontal_error", "stable_final_second"):
        if key not in checks:
            continue
        index = len(t)-1
        if key == "horizontal_drift":
            p = h["position_world_m"][:, :2]
            index = int(np.argmax(np.linalg.norm(p-p[0], axis=1) > .001))
        first = None if checks[key] else location(t, index, key, offset)
        if key == "stable_final_second":
            first = report["metrics"].get("stability_first_anomaly")
        parts[key] = item("passed" if checks[key] else "failed", report["rules_version"]+"."+key,
                          scope="final second" if key == "stable_final_second" else "decision sample",
                          first=first)
    if report.get("stability") == "insufficient_window":
        return item("not_evaluable", "scenario task", reason="insufficient_window",
                    checks={k:v for k,v in parts.items() if k != "stable_final_second"})
    result = aggregate(parts, "scenario task")
    result["stability_criteria"] = report["metrics"].get("stability_criteria")
    return result


def history_support(level):
    return "available" if level == "full" else f"{level}: no native diagnostics; no full reassessment"


def evaluate(h, meta, report, height, unavailable=None):
    cfg = meta.get("resolved_config", {})
    scenario = cfg.get("scenario", {})
    ids = tuple(cfg.get("rotor_ids", meta.get("rotor_ids", ())))
    runtime = meta.get("runtime", {})
    offset = runtime.get("first_sample_step", 0)
    dt = runtime.get("dt_s")
    n = len(h.get("t", ()))
    expected = runtime.get("intervals")
    complete = meta.get("status") == "complete"
    truncated = expected is not None and n != expected + 1 - offset
    empty = not n or not dt
    integrity = item("failed" if not complete else "unknown" if empty or expected is None else
                     "failed" if truncated else "passed", "runtime", "samples", "recorded segment",
                     reason=meta.get("status") if not complete else "missing_clock" if empty else
                     "sample_count" if truncated else None, samples=n or None,
                     first=meta.get("failure") or (report.get("first_failure") if not complete else None))
    if empty:
        h = {}
    dry = scenario.get("crossing") == "hover" and scenario.get("near_water_model", "off") == "off"
    limit = cfg.get("drive_source", {}).get("object_current_limit_A")
    if limit is None:
        limit = cfg.get("propulsion", {}).get("motor", {}).get("params", {}).get("current_limit_A")
    numerical, physics = diagnostics(h, offset, ids, dt, limit, not dry)
    failure = meta.get("failure") or {}
    if failure.get("phase") == "step" and failure.get("error_type") in {
        "StepError", "FloatingPointError", "LinAlgError", "OverflowError", "BusSolveError", "ShaftSolveError"
    }:
        numerical.update(status="failed", reason=failure["error_type"], first_anomaly=failure)
    elif not complete and numerical["status"] == "passed":
        numerical.update(status="unknown", reason="partial_history")
    if not complete and physics["status"] == "passed":
        physics.update(status="unknown", reason="partial_history")
    reason = unavailable
    if integrity["status"] != "passed":
        reason = integrity["reason"] or "incomplete"
    elif numerical["status"] != "passed":
        reason = "numerical_" + numerical["status"]
    if scenario.get("crossing") != "hover" and "height_local_m" not in h:
        reason = reason or "missing_local_clearance"
    metrics = report.get("metrics", {})
    control = {}
    for key, unit in (("command_saturated_s","s"), ("allocation_infeasible_ticks","ticks"),
                      ("peak_current_A","A"), ("peak_tilt_deg","deg"), ("peak_tilt_rad","rad")):
        control[key] = item("observed" if key in metrics else "unknown", "metrics."+key, unit,
                            value=metrics.get(key), reason=None if key in metrics else "not_recorded")
    ticks = h.get("control_updated")
    if ticks is not None and len(ticks):
        for field, mask in (("command_limited", lambda a: a.any(axis=1)),
                            ("allocation_stage", lambda a: a == 4)):
            if field in h:
                hit = ticks & mask(h[field])
                control[field] = item("observed", field, "ticks", "control updates",
                                      value=int(hit.sum()), first=location(h["t"], hit.argmax(), field, offset)
                                      if hit.any() else None)
            else:
                control[field] = item("unknown", field, "ticks", reason="not_recorded")
    table = cfg.get("static_table") or {}
    domains = {}
    for name, data in report["domains"].items():
        d = data["all_rotors"]
        first = d.get("first_outside")
        if first:
            first = dict(first, step=first["step"]+offset, channel=name)
        domains[name] = item("outside" if d["outside_s"] else d["status"], "domains."+name, "s",
                             "union of active intervals", reason=d["reason"], outside_s=d["outside_s"],
                             first=first)
    sources = {}
    for key in ("static_table", "drive_source", "exit_curve_source", "near_water_source"):
        src = cfg.get(key) or {}
        sources[key] = item("recorded" if src else "unknown", "resolved_config."+key,
                            reason=None if src else "missing_source", kind=src.get("source_kind"), active=src.get("active"),
                            sha256=src.get("sha256"))
    sources["static_table"].update(grid_rpm=table.get("grid_rpm"), unit="rpm")
    for name in ("same_propeller", "whole_vehicle"):
        sources[name] = item("unknown", "independent measurement", reason="no_holdout_evidence")
    for key, label in (("L1", "geometry"), ("L2", "kinematics"), ("L3", "dynamics"),
                       ("L4", "coupling"), ("L5", "prediction")):
        sources[key] = item("not_assessed" if key != "L5" else "unknown", label,
                            reason="single_run_only" if key != "L5" else "no_holdout_evidence")
    level = meta.get("recording_level", scenario.get("recording", {}).get("level", "full"))
    surfaces = geometry(h, ids, dry)
    return dict(native_history=history_support(level), version=VERSION, passed_semantics="scenario_composite", integrity=integrity,
                numerical=numerical, physics=physics, domains=domains, sources=sources,
                convergence=item("not_assessed", "paired refinement", reason="no_refinement_pair"),
                geometry=surfaces, control=control,
                mission=mission(h, scenario, report, height, offset, reason, surfaces["local"]))
