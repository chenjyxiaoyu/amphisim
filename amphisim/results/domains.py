"""Post-run evidence diagnostics on the original, undiscarded sample clock."""

from dataclasses import asdict

import numpy as np

from amphisim.results.crossing import detect_crossings
from amphisim.results.schema import REGIME_CODE


RULES = ("rpm_lookup", "thrust_inverse", "entry_depth", "exit_fr", "near_water",
         "current_limited", "overcurrent", "measured_air_rpm", "measured_water_rpm")


def _unknown(reason):
    return {"status": "unknown", "reason": reason, "active_s": None, "known_s": None,
            "unknown_s": None, "outside_s": None, "outside_load_fraction": {"T": None, "Q": None},
            "events": []}


def unknown_domains(rotor_ids, reason):
    return {name: {"all_rotors": _unknown(reason),
                   "rotors": {rotor: _unknown(reason) for rotor in rotor_ids}} for name in RULES}


def summarize_rule(t, rotor_ids, thrust, torque, events, *, outside=None, active=None,
                   known=None, enabled=True, reason=None):
    """Summarize one rule from sample masks. The rightmost sample has no interval."""
    shape = (len(t), len(rotor_ids))
    dt = np.diff(t)
    if not enabled or (outside is None and active is None):
        status = "unknown" if enabled else "not_applicable"
        result = _unknown(reason or ("missing_diagnostics" if enabled else "model_disabled"))
        result.update(status=status)
        return {
            "all_rotors": result,
            "rotors": {
                rotor: {**result, "events": [{**asdict(event), "status": status, "outside": None}
                                             for event in events if event.rotor_id == rotor]}
                for rotor in rotor_ids
            },
        }

    active = np.ones(shape, dtype=bool) if active is None else np.broadcast_to(active, shape)
    known = np.broadcast_to(outside is not None if known is None else known, shape)
    outside = np.zeros(shape, dtype=bool) if outside is None else np.broadcast_to(outside, shape)
    active = active[:-1]
    valid = active & known[:-1]
    missed = active & ~valid
    hit = outside[:-1] & valid
    loads = {"T": abs(thrust[:-1]) * dt[:, None], "Q": abs(torque[:-1]) * dt[:, None]}

    def summarize(on, verified, exceeded, load_valid, load_hit, integrals):
        active_s = float(dt[on].sum())
        known_s = float(dt[verified].sum())
        status = "known" if verified.any() else "unknown" if on.any() else "not_applicable"
        fractions = {}
        for name, integral in integrals.items():
            denominator = np.nansum(integral[load_valid])
            fractions[name] = (float(np.nansum(integral[load_hit]) / denominator)
                               if status == "known" and denominator > 0 else None)
        return {
            "status": status,
            "reason": (reason or "missing_diagnostics" if status == "unknown" else
                       "no_active_intervals" if status == "not_applicable" else
                       "partial_coverage" if (on & ~verified).any() else None),
            "active_s": active_s, "known_s": known_s,
            "unknown_s": float(dt[on & ~verified].sum()),
            "outside_s": float(dt[exceeded].sum()) if status == "known" else None,
            "outside_load_fraction": fractions,
            "known_abs_load_integral": {name: float(np.nansum(value[load_valid]))
                                        for name, value in integrals.items()},
            "events": [],
        }

    union_hit = hit.any(axis=1)
    union_active = active.any(axis=1)
    union_known = union_active & (~missed.any(axis=1) | union_hit)
    union = summarize(union_active, union_known, union_hit, valid, hit, loads)
    if union["status"] == "known" and missed.any():
        union["reason"] = "partial_coverage"
    if union_hit.any():
        i = int(union_hit.argmax())
        union["first_outside"] = dict(time_s=float(t[i]), step=i, rotor=rotor_ids[int(hit[i].argmax())])
    rotors = {}
    for col, rotor in enumerate(rotor_ids):
        rotors[rotor] = summarize(active[:, col], valid[:, col], hit[:, col], valid[:, col], hit[:, col],
                                 {name: integral[:, col] for name, integral in loads.items()})
    for event in events:
        col = rotor_ids.index(event.rotor_id)
        interval = min(int(np.searchsorted(t, event.time_s, side="right")) - 1, len(dt) - 1)
        status = ("unknown" if interval < 0 or event.time_s > t[-1] else "known" if valid[interval, col] else
                  "unknown" if active[interval, col] else "not_applicable")
        rotors[event.rotor_id]["events"].append({
            **asdict(event), "status": status, "outside": bool(hit[interval, col]) if status == "known" else None,
        })
    return {"all_rotors": union, "rotors": rotors}


def assess_domains(history, resolved):
    rotor_ids = tuple(resolved.get("rotor_ids", ()))
    scenario = resolved["scenario"]
    t = history.get("t")
    if t is None or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return unknown_domains(rotor_ids, "no_usable_sample_clock")
    h = history.get("height_local_m")
    events = detect_crossings(t, h, rotor_ids) if h is not None and np.isfinite(h).all() else ()
    regime = history.get("regime")
    control = history.get("control_updated")
    control_mode = resolved.get("active_capabilities", {}).get("control_mode", scenario.get("control_mode"))
    wet_model = scenario["crossing"] != "hover" or scenario.get("near_water_model", "off") != "off"
    curve_active = (scenario.get("contact_model", "hub_curve") == "hub_curve"
                    and resolved.get("disk_loads", {}).get("weighting", "model") in ("model", "legacy"))
    entering = None if regime is None else regime == REGIME_CODE["entering"]
    exiting = None if regime is None else regime == REGIME_CODE["exiting"]
    current_limit = resolved.get("drive_source", {}).get("object_current_limit_A")
    current = history.get("I")
    wet_reference = history.get("wet_reference_rpm", 0.)
    fr_computable = np.isfinite(wet_reference) & (np.asarray(wet_reference) > 0)
    thrust = np.where(np.isfinite(history["T"]), history["T"], np.nan)
    torque = np.where(np.isfinite(history["Q"]), history["Q"], np.nan)

    def summarize(field, *, outside=None, active=None, known=None, enabled=True, reason=None):
        flags = history.get(field) if field is not None else outside
        return summarize_rule(t, rotor_ids, thrust, torque, events, outside=flags, active=active,
                              known=known, enabled=enabled, reason=reason)

    return {
        "rpm_lookup": summarize("rpm_clipped", known=np.isfinite(history["rpm"])),
        "thrust_inverse": summarize("target_thrust_clipped",
                                     active=None if control is None else control[:, None],
                                     enabled=control_mode != "fixed_duty"),
        "entry_depth": summarize("entry_depth_outside_history" if entering is not None else None, active=entering,
                                 enabled=wet_model and curve_active and
                                 scenario["transition"]["entry_model"] == "density_curve"),
        "exit_fr": summarize("exit_fr_outside" if exiting is not None else None, active=exiting,
                             known=fr_computable, enabled=wet_model and curve_active,
                             reason="deep_water_reference_unavailable"),
        "near_water": summarize("near_outside" if "near_water_applicable" in history else None,
                                active=history.get("near_water_applicable"),
                                enabled=scenario.get("near_water_model", "off") != "off"),
        "current_limited": summarize("current_limited", known=None if current is None else np.isfinite(current)),
        "overcurrent": summarize(None, outside=None if current_limit is None or current is None else current > current_limit,
                                 known=None if current is None else np.isfinite(current)),
        "measured_air_rpm": summarize(None, reason="no_same_propeller_measurements"),
        "measured_water_rpm": summarize(None, reason="no_same_propeller_measurements"),
    }


def static_contribution_domains(t, rotor_ids, rpm, pure_loads, weights, rpm_bounds):
    """Assess requests and each medium's adopted T/Q contributions independently.

    Inputs use axes sample, rotor, medium, quantity for loads and bounds broadcast
    to sample, rotor, medium, quantity, endpoint. NaN carries unknown evidence.
    """
    rpm = np.asarray(rpm, dtype=float)
    weights = np.asarray(weights, dtype=float)
    loads = np.asarray(pure_loads, dtype=float)
    bounds = np.broadcast_to(rpm_bounds, (*loads.shape, 2))
    clock = np.asarray(t, dtype=float)
    if (rpm.shape != (len(clock), len(rotor_ids)) or weights.shape != (*rpm.shape, 2)
        or loads.shape != (*rpm.shape, 2, 2) or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0)):
        raise ValueError("invalid static domain sample axes")
    output = {}
    for medium, name in enumerate(("air", "water")):
        for channel, quantity in enumerate(("T", "Q")):
            factor = weights[..., channel] if medium else 1-weights[..., channel]
            requested = abs(rpm)
            lo, hi = np.moveaxis(bounds[..., medium, channel, :], -1, 0)
            adopted = np.clip(requested, lo, hi)
            known = np.isfinite(requested) & np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
            outside = known & (requested != adopted)
            contribution = factor * loads[..., medium, channel]
            active = (factor > 0) | ~np.isfinite(factor)
            thrust = contribution if channel == 0 else np.full_like(contribution, np.nan)
            torque = contribution if channel == 1 else np.full_like(contribution, np.nan)

            def summarize(active, known):
                summary = summarize_rule(clock, rotor_ids, thrust, torque, (), active=active,
                                         known=known, outside=outside)
                other = "Q" if channel == 0 else "T"
                for row in (summary["all_rotors"], *summary["rotors"].values()):
                    for key in ("known_abs_load_integral", "outside_load_fraction"):
                        row.get(key, {}).pop(other, None)
                return summary

            output[name + "_" + quantity] = dict(
                requested_rpm=requested, adopted_rpm=np.where(known, adopted, np.nan),
                requests=summarize(None,known),
                effective=summarize(active,known & np.isfinite(contribution)),
            )
    return output
