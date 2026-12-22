"""Cross-field rules for resolved configuration, before model assembly."""

from math import isclose, isfinite


def validate_scenario(scenario, environment, fail):
    timing = scenario["timing"]
    if timing["dt_s"] <= 0:
        fail("scenario.timing.dt_s", "must be positive")
    ratio = timing["duration_s"] / timing["dt_s"]
    if not isfinite(ratio) or ratio < 1 or not isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-9):
        fail("scenario.timing.duration_s", "must be a positive integer multiple of dt_s")
    reference = scenario["reference"]
    crossing = scenario["crossing"]
    delta = reference["target_z_m"] - reference["initial_z_m"]
    if {"hover": delta != 0, "exit": delta <= 0, "entry": delta >= 0}[crossing]:
        fail("scenario.reference.target_z_m", "displacement sign conflicts with crossing")
    start = reference["reference_start_s"]
    duration = reference["reference_duration_s"]
    if start < 0:
        fail("scenario.reference.reference_start_s", "must be nonnegative")
    if duration <= 0 or (crossing != "hover" and start + duration > timing["duration_s"]):
        fail("scenario.reference.reference_duration_s", "trajectory must complete within the run")
    hold = scenario["horizontal_position_hold"]
    if hold and scenario["motion_mode"] != "free":
        fail("scenario.horizontal_position_hold", "incompatible with locked motion")
    if reference["reference_mode"] == "inclined":
        if scenario["motion_mode"] != "free" or not hold:
            fail("scenario.reference.reference_mode", "inclined requires free motion and horizontal hold")
        for key in ("inclination_deg", "trajectory_heading_deg"):
            if key not in reference:
                fail(f"scenario.reference.{key}", "required for inclined reference")
        if not 0 <= reference["inclination_deg"] < 90:
            fail("scenario.reference.inclination_deg", "must be in [0, 90)")
    if crossing == "hover" and environment["water_surface"]["mode"] != "still":
        fail("scenario.environment", "hover requires still water")
    for key in ("pulse_start_s", "pulse_duration_s", "hull_film_thickness_m",
                "blade_film_thickness_m", "added_mass_scale", "hydro_drag_scale",
                "rotor_memory_scale", "blade_film_torque_gain"):
        if scenario[key] < 0:
            fail(f"scenario.{key}", "must be nonnegative")
    for key in ("hull_film_drain_time_s", "blade_film_drain_time_s"):
        if scenario[key] <= 0:
            fail(f"scenario.{key}", "must be positive")
    if scenario["control"]["wet_detection_tau_s"] <= 0:
        fail("scenario.control.wet_detection_tau_s", "must be positive")
    if scenario["transition"]["critical_cavitation"] <= 0:
        fail("scenario.transition.critical_cavitation", "must be positive")


def validate_environment(environment, fail):
    if not 0 <= environment["vapor_pressure_Pa"] < environment["atmospheric_pressure_Pa"]:
        fail("environment.vapor_pressure_Pa", "must be nonnegative and below atmospheric_pressure_Pa")
    for key in ("gravity_mps2", "air_density_kg_m3", "water_density_kg_m3",
                "air_viscosity_Pas", "water_viscosity_Pas"):
        if environment[key] <= 0:
            fail(f"environment.{key}", "must be positive")
    surface = environment["water_surface"]
    mode = surface["mode"]
    components = surface.get("components")
    if components is not None:
        n = len(components["omega_radps"])
        vectors = components["wavevector_radpm"]
        rows, columns = (2, n) if components.get("wavevector_layout") == "2xn" else (n, 2)
        if (not n or any(len(components[key]) != n for key in ("phase_rad", "amplitude_m"))
            or len(vectors) != rows or any(len(values) != columns for values in vectors)):
            fail("environment.water_surface.components", "component arrays must match the declared layout")
        if "depth_m" in components and components["depth_m"] <= 0:
            fail("environment.water_surface.components.depth_m", "must be positive")
    required = {
        "still": "", "travel": "amplitude_m period_s direction_deg",
        "finite": "height_m depth_m period_s direction_deg",
        "uniform": "amplitude_m period_s",
        "random": "period_s direction_deg seed",
        "spectrum": "significant_height_m depth_m period_s direction_deg seed",
    }[mode]
    if components is not None and mode in {"random", "spectrum"}:
        required = "depth_m" if mode == "spectrum" and "depth_m" not in components else ""
    for key in required.split():
        if key not in surface:
            fail(f"environment.water_surface.{key}", f"required for {mode}")
    if mode == "random" and components is None:
        if ("amplitude_m" in surface) == ("significant_height_m" in surface):
            fail("environment.water_surface.significant_height_m", "specify exactly one wave height or amplitude")
    for key in ("period_s", "depth_m"):
        if key in surface and surface[key] <= 0:
            fail(f"environment.water_surface.{key}", "must be positive")
    for key in ("amplitude_m", "height_m", "significant_height_m"):
        if key in surface and surface[key] < 0:
            fail(f"environment.water_surface.{key}", "must be nonnegative")
    if "seed" in surface and not 0 <= surface["seed"] < 2**32:
        fail("environment.water_surface.seed", "must be uint32")


def validate_references(vehicle, propulsion, fail):
    bus = vehicle["buses"][0]
    if bus["battery"] != propulsion["battery"]["id"]:
        fail("vehicle.buses[0].battery", "battery does not match propulsion")
    if vehicle["id"] == "quad_x_1400" and [rotor["id"] for rotor in vehicle["rotors"]] != [
        "M1", "M2", "M3", "M4",
    ]:
        fail("vehicle.rotors", "quad_x_1400 requires rotor order M1, M2, M3, M4")
    seen = set()
    for index, rotor in enumerate(vehicle["rotors"]):
        if rotor["id"] in seen:
            fail(f"vehicle.rotors[{index}].id", "duplicate rotor ID")
        seen.add(rotor["id"])
        for key, expected in (
            ("bus", bus["id"]), ("propeller", propulsion["propeller"]["id"]),
            ("motor", propulsion["motor"]["id"]),
        ):
            if rotor[key] != expected:
                fail(f"vehicle.rotors[{index}].{key}", f"expected {expected!r}")
