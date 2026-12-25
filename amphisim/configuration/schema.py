"""Version 1 configuration structure. A question mark marks an optional field."""

from math import isfinite

NUMBER = (int, float)


def numbers(fields):
    return dict.fromkeys(fields.split(), NUMBER)


MODELS = {
    "static_map": "tabulated bemt bemt_residual_v1",
    "direction": "local task",
    "disk": "hub sectors",
    "water_rate": "continuous background",
    "rotational_inertia": "ellipsoid bounded",
    "allocation": "bus_checked equal_load",
    "trim": "symmetric equilibrium",
    "wake_period_s": NUMBER,
}
HEADER = {"id": str, "schema_version": int}
SCENARIO = {
    **HEADER,
    **dict.fromkeys("vehicle propulsion environment model_profile near_water_calibration".split(), str),
    **numbers("""pulse_start_s pulse_duration_s pulse_roll_Nm pulse_pitch_Nm
        hull_film_thickness_m hull_film_drain_time_s added_mass_scale hydro_drag_scale
        rotor_memory_scale blade_film_thickness_m blade_film_drain_time_s blade_film_torque_gain
        initial_roll_deg initial_pitch_deg initial_yaw_deg yaw_reference_deg?"""),
    **dict.fromkeys("horizontal_position_hold blade_film_inertia blade_film_torque".split(), bool),
    "initial_position_xy_m": [NUMBER, 2],
    "crossing": "hover entry exit",
    "motion_mode": "free locked heave",
    "buoyancy_model": "central distributed",
    "wave_load_model": "central distributed",
    "hull_hydro_model": "central sectional",
    "hull_film_model": "empirical retained off",
    "wake_model": "off analytic dynamic",
    "rotor_vortex?": bool,
    "rotor_transition_model": "quasisteady coupled",
    "near_water_model": "off bai025 bai056",
    "control_mode": str,
    "control_protocol?": "scenario_v1 research_v1",
    "controller_version?": int,
    "controller_params?": dict,
    "nominal_water_uncertainty_m?": NUMBER,
    "contact_model?": "hub_curve disk_shallow",
    "shallow_recovery?": {"law": "power smoothstep", **numbers("depth_ratio shallow_factor exponent?")},
    "observation_mode": "ideal limited",
    "limited_sensor?": {**numbers("period_s? delay_s? max_age_s? noise_std? bias?"), "seed?": int},
    "timing": numbers("dt_s duration_s control_period_s?"),
    "reference": {
        **numbers("initial_z_m target_z_m reference_start_s reference_duration_s inclination_deg? trajectory_heading_deg?"),
        "reference_mode": "smooth ramp inclined step",
    },
    "position_control": numbers("kp_per_s2 kd_per_s tilt_limit_deg"),
    "control": numbers("kp_per_s2 kd_per_s ki_per_s3 integral_limit_m_s wet_detection_tau_s"),
    "transition": {
        "entry_model": "density_curve ventilation",
        "ventilation": "off typical full",
        "cavitation": "off on",
        "depth_law": "linear edge",
        "critical_cavitation": NUMBER,
    },
    "recording": {"level": "full trajectory summary", "plots": bool},
    "wave_seed?": int,
    "model_versions": {key + "?": value for key, value in MODELS.items()},
}
SURFACE = {
    "mode": "still travel finite random spectrum uniform",
    **numbers("amplitude_m? height_m? depth_m? period_s? phase_rad? direction_deg? significant_height_m?"),
    "seed?": int,
    "components?": {
        "amplitude_m": [NUMBER], "omega_radps": [NUMBER],
        "wavevector_radpm": [[NUMBER]], "phase_rad": [NUMBER],
        "wavevector_layout?": "nx2 2xn", "depth_m?": NUMBER, "seed?": int, "algorithm?": str,
    },
}
ENVIRONMENT = {
    **HEADER,
    **numbers("""gravity_mps2 air_density_kg_m3 water_density_kg_m3 air_viscosity_Pas
        water_viscosity_Pas atmospheric_pressure_Pa vapor_pressure_Pa"""),
    "water_surface": SURFACE,
}
CONTROLLER = {
    **numbers("""priority_tilt_deg priority_xy_integral_limit_m_s recovery_enter_deg
        recovery_exit_deg recovery_exit_rate_radps engage_s speed_feedback"""),
    **dict.fromkeys("attitude_kp attitude_kd priority_xy_pid priority_attitude_kp priority_attitude_kd".split(),
                    [NUMBER, 3]),
}


def validate_shape(value, schema, path, fail, *, partial=False):
    """Validate structure and scalar types without coercion."""
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            fail(path, "expected an object")
        fields = {key.removesuffix("?"): rule for key, rule in schema.items()}
        for key, item in value.items():
            if key not in fields:
                fail(f"{path}.{key}", "unknown field")
            validate_shape(item, fields[key], f"{path}.{key}", fail, partial=partial)
        if not partial:
            for key in schema:
                if not key.endswith("?") and key not in value:
                    fail(f"{path}.{key}", "required field is missing")
    elif isinstance(schema, list):
        if not isinstance(value, list) or (len(schema) == 2 and len(value) != schema[1]):
            fail(path, "expected an array of the declared size")
        for index, item in enumerate(value):
            validate_shape(item, schema[0], f"{path}[{index}]", fail)
    elif isinstance(schema, str):
        if not isinstance(value, str) or value not in schema.split():
            fail(path, f"expected one of {schema}")
    else:
        types = schema if isinstance(schema, tuple) else (schema,)
        if type(value) not in types:
            fail(path, f"expected {' or '.join(kind.__name__ for kind in types)}")
        if type(value) in NUMBER:
            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                fail(path, "expected a finite number")

VEHICLE = {
    **HEADER,
    "mass_properties": {
        "dry_mass_kg": NUMBER, "center_of_mass_mount_m": [NUMBER, 3],
        "inertia_com_kg_m2": [[NUMBER, 3], 3],
    },
    "rotors": [{
        **dict.fromkeys(("id", "propeller", "motor", "bus"), str),
        "position_mount_m": [NUMBER, 3], "thrust_axis_body": [NUMBER, 3], "spin": int,
    }, 4],
    "buses": [{"id": str, "battery": str}, 1],
    "hull": {
        **numbers("""buoyancy_ratio central_height_m arm_volume_fraction added_mass_coefficient
            air_drag_area_m2 water_drag_area_m2 film_coefficient displacement_m3"""),
        "segments?": [{"id": str, "center_mount_m": [NUMBER, 3],
                       "semi_axes_m": [NUMBER, 3], "orientation_wxyz": [NUMBER, 4]}],
    },
}
PROPULSION = {
    **HEADER,
    "propeller": {
        "id": str, "params": {**numbers("D P BAR hubR kCal band_m"), "B": int},
        "bemt": {"stations": int, "iterations": int, "tolerance": NUMBER},
    },
    "motor": {"id": str, "params": numbers("""kv_rpm_per_V winding_resistance_ohm
        no_load_current_A shaft_inertia_kg_m2 esc_gain current_limit_A""")},
    "battery": {"id": str, "params": numbers("open_circuit_voltage_V battery_resistance_ohm")},
}
