"""Assess numerical health, geometric crossings and terminal stability independently."""

from dataclasses import asdict
from math import radians

import numpy as np

from amphisim.results.crossing import detect_crossings


def object_current_limit(resolved):
    return resolved.get("drive_source", {}).get(
        "object_current_limit_A", resolved["propulsion"]["motor"]["params"]["current_limit_A"])


def assess_still(history, manifest):
    resolved = manifest["resolved_config"]
    scenario = resolved["scenario"]
    reference = scenario["reference"]
    direction = scenario["crossing"]
    ids = tuple(resolved["rotor_ids"])
    dt = manifest["runtime"]["dt_s"]
    expected = manifest["runtime"]["intervals"] + 1 - manifest["runtime"].get("first_sample_step", 0)
    checks = {"run_complete": manifest["status"] == "complete"}
    failure = manifest.get("failure")
    term_ids = resolved.get("history", manifest.get("manifest", {}).get("history", {})).get("term_ids", ())
    metrics, crossings = {}, {}
    stability = "unavailable"
    solver_healthy = None
    if "height_local_m" in history and len(history["t"]):
        t = history["t"]
        n = len(t)
        current_limit = object_current_limit(resolved)
        healthy = t == (round(t[0] / dt) + np.arange(n)) * dt
        for values in history.values():
            healthy &= np.isfinite(values).reshape(n, -1).all(axis=1)
        inertia_finite = np.isfinite(history["effective_inertia"]).all(axis=(1, 2))
        inertia_positive = np.zeros(n, dtype=bool)
        inertia_positive[inertia_finite] = np.linalg.eigvalsh(history["effective_inertia"][inertia_finite])[:, 0] > 0
        healthy &= (
            (abs(np.linalg.norm(history["quaternion_wxyz"], axis=1) - 1) <= 1e-9)
            & inertia_positive
            & ((history["I"] >= 0) & (history["I"] <= current_limit)).all(axis=1)
            & history["bus_converged"] & (abs(history["bus_residual_V"]) < 1e-8)
            & (abs(history["solve_residual"]) <= 1e-10)
            & ((history["duty"] >= 0) & (history["duty"] <= 1)).all(axis=1)
        )
        solver_healthy = bool(healthy.all())
        healthy &= (~history["rpm_clipped"] & (history["rpm"] >= 0)).all(axis=1)
        checks["numerical_health"] = bool(healthy.all())
        if not checks["numerical_health"] and failure is None:
            first = int(np.flatnonzero(~healthy)[0])
            failure = {"check": "numerical_health", "step": round(t[first] / dt), "time_s": t[first]}
        for name in ("background", "local"):
            events = detect_crossings(t, history[f"height_{name}_m"], ids)
            by_rotor = {rotor: [] for rotor in ids}
            for event in events:
                batch = by_rotor[event.rotor_id]
                occurrence = 1 + sum(item["direction"] == event.direction for item in batch)
                batch.append({**asdict(event), "occurrence": occurrence})
            crossings[name] = by_rotor
            checks[f"{name}_crossing"] = all(any(event["direction"] == direction for event in batch)
                                              for batch in by_rotor.values())
        checks["sample_count"] = n == expected
        for surface_name, by_rotor in crossings.items():
            metrics[f"{surface_name}_reverse_crossing_counts"] = {
                rotor: sum(item["direction"] != direction for item in events)
                for rotor, events in by_rotor.items()
            }
        checks["final_height"] = bool(checks["run_complete"] and
                                      abs(history["position_world_m"][-1, 2] - reference["target_z_m"]) < 0.025)
        sign = 1 if direction == "exit" else -1
        clearance = history["disk_min_clearance_m"] if sign > 0 else -history["disk_max_clearance_m"]
        error = history["position_world_m"] - history["reference_position_world_m"]
        vz = history["velocity_world_mps"][:, 2]
        q = history["quaternion_wxyz"]
        tilt = np.arccos(np.clip(1 - 2 * np.sum(q[:, 1:3]**2, axis=1), -1, 1))
        def stability_masks(clearances, differences, speed, angle):
            masks = {"target_side": (clearances > 0).all(axis=-1),
                     "vertical_error": abs(differences[..., 2]) <= .05,
                     "vertical_speed": abs(speed) <= .10,
                     "tilt": angle <= radians(10)}
            if scenario["horizontal_position_hold"]:
                masks["horizontal_error"] = np.linalg.norm(differences[..., :2], axis=-1) <= .10
            return masks

        finish = reference["reference_start_s"] + (0. if reference["reference_mode"] == "step" else reference["reference_duration_s"])
        start = t[-1] - 1
        if start + 1e-12 >= max(finish, t[0]) and checks["run_complete"]:
            k = int(np.searchsorted(t, start))
            if k == 0 or t[k] == start:
                at_start = [value[k] for value in (clearance, error, vz, tilt)]
            else:
                ratio = (start - t[k - 1]) / (t[k] - t[k - 1])
                at_start = [value[k-1] + ratio * (value[k] - value[k-1])
                            for value in (clearance, error, vz, tilt)]
            initial = stability_masks(*at_start)
            window = stability_masks(clearance[k:], error[k:], vz[k:], tilt[k:])
            criteria = {key: bool(initial[key] and window[key].all()) for key in initial}
            stability = "passed" if all(criteria.values()) else "failed"
            if stability == "failed":
                violations = []
                for channel, good in criteria.items():
                    if good:
                        continue
                    index = k if not initial[channel] else k + int(np.argmax(~window[channel]))
                    time = start if not initial[channel] else float(t[index])
                    rotor = None
                    if channel == "target_side":
                        values = at_start[0] if not initial[channel] else clearance[index]
                        rotor = ids[int(np.argmin(values))]
                    violations.append(dict(step=round(t[index] / dt), time_s=float(time),
                                           channel=channel, rotor=rotor))
                metrics["stability_first_anomaly"] = min(violations, key=lambda x: x["time_s"])
            metrics["stability_criteria"] = criteria
            metrics["stability_window_start_s"] = float(start)
            metrics["stability_max_vertical_error_m"] = float(max(abs(at_start[1][2]), abs(error[k:, 2]).max()))
            metrics["stability_max_abs_vertical_speed_mps"] = float(max(abs(at_start[2]), abs(vz[k:]).max()))
            metrics["stability_max_tilt_deg"] = float(np.rad2deg(max(at_start[3], tilt[k:].max())))
        else:
            stability = "insufficient_window"
        checks["stable_final_second"] = stability == "passed"
        last_event = max((e["time_s"] for batch in crossings["local"].values() for e in batch), default=None)
        recovered = None
        if last_event is not None:
            all_good = np.logical_and.reduce(tuple(stability_masks(clearance, error, vz, tilt).values()))
            tail_good = np.logical_and.accumulate(all_good[::-1])[::-1]
            candidates = t[tail_good & (t >= last_event)]
            if candidates.size:
                recovered = float(candidates[0] - last_event)
        metrics.update(
            minimum_vertical_speed_mps=float(vz.min()), minimum_vertical_speed_time_s=float(t[vz.argmin()]),
            final_height_error_m=float(abs(history["position_world_m"][-1, 2] - reference["target_z_m"])),
            recovery_after_last_crossing_s=recovered,
            peak_added_mass_kg=float(history["added_mass_kg"].max()),
        )
        horizontal = np.linalg.norm(error[:, :2], axis=1)
        metrics.update(final_horizontal_error_m=float(horizontal[-1]),
                       last_two_seconds_horizontal_rms_m=float(np.sqrt(np.mean(horizontal[t >= t[-1] - 2]**2))),
                       final_vertical_speed_mps=float(vz[-1]), peak_tilt_deg=float(np.rad2deg(tilt.max())),
                       overcurrent_s=float(((history["I"][:-1] > current_limit).any(axis=1)).sum() * dt),
                       peak_current_A=float(history["I"].max()))
        if scenario["horizontal_position_hold"]:
            checks["final_horizontal_error"] = bool(horizontal[-1] < .10)
        if "allocation_stage" in history:
            tick = np.flatnonzero(history["control_updated"])
            if tick.size:
                periods = np.diff(np.r_[t[tick], t[-1]])
                metrics["command_saturated_s"] = float(periods[history["command_limited"][tick].any(axis=1)].sum())
                metrics["allocation_infeasible_ticks"] = int((history["allocation_stage"][tick] == 4).sum())
            metrics["recovery_active_s"] = float(history["recovering"][:-1].sum() * dt)
        for field in ("near_outside", "exit_fr_outside", "rpm_clipped"):
            if field in history:
                metrics[f"{field}_s_per_rotor"] = (history[field][:-1].sum(axis=0) * dt).tolist()
        local = [e["time_s"] for batch in crossings["local"].values() for e in batch]
        if direction == "exit" and local:
            weight = resolved["vehicle"]["mass_properties"]["dry_mass_kg"] * resolved["environment"]["gravity_mps2"]
            upward = (1 - 2 * np.sum(q[:, 1:3]**2, axis=1)) * history["T"].sum(axis=1)
            # Start the recovery search as the first disk reaches the surface.
            low = np.flatnonzero((t >= min(local) - 0.15) & (upward < weight))
            recovery = None
            if low.size:
                above = np.flatnonzero((np.arange(n) > low[0]) & (upward >= weight))
                for segment in np.split(above, np.flatnonzero(np.diff(above) != 1) + 1):
                    if segment.size and t[segment[-1]] - t[segment[0]] >= 0.05 - 1e-12:
                        recovery = float(t[segment[0]])
                        break
            metrics["dry_weight_thrust_recovery_time_s"] = recovery
            metrics["dry_weight_thrust_recovery_delay_s"] = None if recovery is None else recovery - float(t[low[0]])
        if local:
            left = max(0, np.searchsorted(t, min(local) - 0.15))
            right = min(n, np.searchsorted(t, max(local) + 0.15, side="right"))
            if direction == "entry" and "transport.central" in term_ids:
                transport = history["force_terms_world_N"][left:right, term_ids.index("transport.central"), 2]
                peak = left + int(transport.argmax())
                metrics["peak_entry_growth_force_N"] = float(transport.max())
                metrics["entry_growth_peak_time_s"] = float(t[peak])
                metrics["added_mass_at_entry_growth_peak_kg"] = float(history["added_mass_kg"][peak])
                metrics["crossing_peak_added_mass_kg"] = float(history["added_mass_kg"][left:right].max())
            metrics["crossing_window"] = {"first_step": round(t[left] / dt), "last_step": round(t[right-1] / dt),
                                          "first_time_s": t[left], "last_time_s": t[right-1]}
            metrics["rotor_extrema"] = {}
            for name, channel in (("T", "T"), ("Q", "Q"), ("rpm", "rpm"), ("minimum_rpm", "rpm"), ("I", "I")):
                window = history[channel][left:right]
                extrema = np.argmin(window, axis=0) if name == "minimum_rpm" else np.argmax(window, axis=0)
                metrics["rotor_extrema"][name] = {
                    rotor: {"value": float(window[k, j]), "time_s": float(t[left + k]),
                            "step": round(t[left + k] / dt)}
                    for j, (rotor, k) in enumerate(zip(ids, extrema, strict=True))
                }
            peak = left + np.argmax(abs(history["acceleration_world_mps2"][left:right, 2]))
            metrics["crossing_rpm_drop"] = {
                rotor: float(history["rpm"][left, j] - metrics["rotor_extrema"]["minimum_rpm"][rotor]["value"])
                for j, rotor in enumerate(ids)
            }
            metrics["vertical_acceleration_extremum"] = {
                "value": float(history["acceleration_world_mps2"][peak, 2]), "time_s": float(t[peak]),
                "step": round(t[peak] / dt),
            }
    else:
        checks.update(numerical_health=False, background_crossing=False, local_crossing=False,
                      final_height=False, stable_final_second=False)
    if failure is None and not all(checks.values()):
        failed = next(name for name, finite in checks.items() if not finite)
        step = manifest.get("last_valid_step")
        failure = {"check": failed, "step": step, "time_s": None if step is None else step * dt}
    return {"passed": all(checks.values()), "checks": checks, "crossings": crossings, "metrics": metrics,
            "first_failure": failure, "rules_version": "still_water_v1", "stability": stability, "solver_healthy": solver_healthy,
            "evidence_level": ("numerical_wave_crossing" if resolved.get("model_version") == "wave_crossing_v1"
                               else "numerical_still_water"), "warnings": []}
