"""Archive schema for the 125 common channels in the design inventory."""

import numpy as np

from amphisim.results.schema import Field


INVENTORY = {
    't': Field('s', "unavailable", (), 'float64', 'sample'),
    'position_world_m': Field('m', "unavailable", (3,), 'float64', 'sample'),
    'velocity_world_mps': Field('m/s', "unavailable", (3,), 'float64', 'sample'),
    'quaternion_wxyz': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'omega_body_radps': Field('rad/s', "unavailable", (3,), 'float64', 'sample'),
    'roll_pitch_yaw_rad': Field('rad', "unavailable", (3,), 'float64', 'sample'),
    'z': Field('m', "unavailable", (), 'float64', 'sample'),
    'v': Field('m/s', "unavailable", (), 'float64', 'sample'),
    'attitude_reference_rpy_rad': Field('rad', "unavailable", (3,), 'float64', 'sample'),
    'horizontal_force_demand_world_N': Field('N', "unavailable", (2,), 'float64', 'sample'),
    'recovering_attitude': Field('1', "unavailable", (), 'bool', 'sample'),
    'xy_engagement': Field('1', "unavailable", (), 'float64', 'sample'),
    'available_thrust_N': Field('N', "unavailable", (4,), 'float64', 'sample'),
    'disturbance_torque_body_Nm': Field('N·m', "unavailable", (3,), 'float64', 'sample'),
    'command_tilt_rad': Field('rad', "unavailable", (), 'float64', 'sample'),
    'actual_tilt_rad': Field('rad', "unavailable", (), 'float64', 'sample'),
    'refZ': Field('m', "unavailable", (), 'float64', 'sample'),
    'refV': Field('m/s', "unavailable", (), 'float64', 'sample'),
    'height': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'ambient_clearance_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'detection_clearance_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'vortex_depth_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'vortex_width_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'air_wake_force_N': Field('N', "unavailable", (4,), 'float64', 'sample'),
    'vortex_target_depth_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'vortex_reference_depth_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'air_surface_delta_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'vortex_surface_delta_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'thrust_water_target': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'torque_water_target': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'wake_frame': Field('1', "unavailable", (), 'int64', 'sample'),
    'wake_pit_depth_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'wake_width_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'local_water_elevation_rotor_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'local_water_elevation_center_m': Field('m', "unavailable", (), 'float64', 'sample'),
    'reference_position_world_m': Field('m', "unavailable", (3,), 'float64', 'sample'),
    'reference_velocity_world_mps': Field('m/s', "unavailable", (3,), 'float64', 'sample'),
    'rotor_position_world_m': Field('m', "unavailable", (4, 3), 'float64', 'sample'),
    'rpm': Field('rpm', "unavailable", (4,), 'float64', 'sample'),
    'rpm_clipped': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'air_rpm_outside_history': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'water_rpm_outside_history': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'entry_depth_outside_history': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'exit_fr_outside_history': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'cavitation_sigma': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'cavitation_sigma_valid': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'cavitation_factor': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'ventilation_factor': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'blade_film_mass_kg': Field('kg', "unavailable", (4,), 'float64', 'sample'),
    'blade_film_wetness': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'blade_film_inertia_kg_m2': Field('kg·m²', "unavailable", (4,), 'float64', 'sample'),
    'blade_film_torque_Nm': Field('N·m', "unavailable", (4,), 'float64', 'sample'),
    'effective_shaft_inertia_kg_m2': Field('kg·m²', "unavailable", (4,), 'float64', 'sample'),
    'near_water_thrust_gain': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'near_water_torque_gain': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'near_water_thrust_delta_N': Field('N', "unavailable", (4,), 'float64', 'sample'),
    'near_water_torque_delta_Nm': Field('N·m', "unavailable", (4,), 'float64', 'sample'),
    'near_water_extrapolated': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'command_rpm': Field('rpm', "unavailable", (4,), 'float64', 'sample'),
    'T': Field('N', "unavailable", (4,), 'float64', 'sample'),
    'Q': Field('N·m', "unavailable", (4,), 'float64', 'sample'),
    'wetRefRPM': Field('rpm', "unavailable", (4,), 'float64', 'sample'),
    'wet_detection': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'thrust_water_weight': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'torque_water_weight': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'I': Field('A', "unavailable", (4,), 'float64', 'sample'),
    'Ibat': Field('A', "unavailable", (), 'float64', 'sample'),
    'bus': Field('V', "unavailable", (), 'float64', 'sample'),
    'bus_residual_V': Field('V', "unavailable", (), 'float64', 'sample'),
    'duty': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'effective_duty': Field('1', "unavailable", (4,), 'float64', 'sample'),
    'current_limited': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'total_thrust_demand_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'target_thrust_N': Field('N', "unavailable", (4,), 'float64', 'sample'),
    'torque_command_body_Nm': Field('N·m', "unavailable", (3,), 'float64', 'sample'),
    'target_thrust_clipped': Field('1', "unavailable", (4,), 'bool', 'sample'),
    'thrust_total_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'buoyancyN': Field('N', "unavailable", (5,), 'float64', 'sample'),
    'buoyancy_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'added_mass_kg': Field('kg', "unavailable", (), 'float64', 'sample'),
    'drag_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'entry_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'film_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'hull_film_mass_sections_kg': Field('kg', "unavailable", (5,), 'float64', 'sample'),
    'hull_film_weight_sections_N': Field('N', "unavailable", (5,), 'float64', 'sample'),
    'hull_film_pickup_sections_N': Field('N', "unavailable", (5,), 'float64', 'sample'),
    'hull_film_moment_body_Nm': Field('N·m', "unavailable", (3,), 'float64', 'sample'),
    'carried_water_mass_kg': Field('kg', "unavailable", (), 'float64', 'sample'),
    'force_world_N': Field('N', "unavailable", (3,), 'float64', 'sample'),
    'rotor_torque_body_Nm': Field('N·m', "unavailable", (4, 3), 'float64', 'sample'),
    'torque_body_Nm': Field('N·m', "unavailable", (3,), 'float64', 'sample'),
    'step_load_torque_Nm': Field('N·m', "unavailable", (4,), 'float64', 'sample'),
    'acceleration_world_mps2': Field('m/s²', "unavailable", (3,), 'float64', 'sample'),
    'water_elevation_center_m': Field('m', "unavailable", (), 'float64', 'sample'),
    'water_elevation_rate_along_path_mps': Field('m/s', "unavailable", (), 'float64', 'sample'),
    'water_surface_slope_center_xy': Field('1', "unavailable", (2,), 'float64', 'sample'),
    'water_relative_velocity_center_xy_mps': Field('m/s', "unavailable", (2,), 'float64', 'sample'),
    'water_velocity_center_world_mps': Field('m/s', "unavailable", (3,), 'float64', 'sample'),
    'water_acceleration_center_world_mps2': Field('m/s²', "unavailable", (3,), 'float64', 'sample'),
    'water_elevation_rotor_m': Field('m', "unavailable", (4,), 'float64', 'sample'),
    'water_surface_slope_rotor_xy': Field('1', "unavailable", (4, 2), 'float64', 'sample'),
    'water_surface_slope_float_xy': Field('1', "unavailable", (5, 2), 'float64', 'sample'),
    'water_elevation_float_m': Field('m', "unavailable", (5,), 'float64', 'sample'),
    'buoyancy_moment_sections_body_Nm': Field('N·m', "unavailable", (5, 3), 'float64', 'sample'),
    'buoyancy_moment_body_Nm': Field('N·m', "unavailable", (3,), 'float64', 'sample'),
    'body_drag_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'hydro_added_inertia_6x6': Field('mixed SI', "unavailable", (6, 6), 'float64', 'sample'),
    'hydro_drag_generalized': Field('mixed SI', "unavailable", (6,), 'float64', 'sample'),
    'hydro_excitation_generalized': Field('mixed SI', "unavailable", (6,), 'float64', 'sample'),
    'hydro_transport_generalized': Field('mixed SI', "unavailable", (6,), 'float64', 'sample'),
    'wave_N': Field('N', "unavailable", (), 'float64', 'sample'),
    'wave_force_world_N': Field('N', "unavailable", (3,), 'float64', 'sample'),
    'wave_moment_body_Nm': Field('N·m', "unavailable", (3,), 'float64', 'sample'),
    'wave_force_sections_world_N': Field('N', "unavailable", (5, 3), 'float64', 'sample'),
    'wave_moment_sections_body_Nm': Field('N·m', "unavailable", (5, 3), 'float64', 'sample'),
    'wet_fraction_sections': Field('1', "unavailable", (5,), 'float64', 'sample'),
    'wet_volume_sections_m3': Field('m³', "unavailable", (5,), 'float64', 'sample'),
    'wet_centroid_sections_body_m': Field('m', "unavailable", (5, 3), 'float64', 'sample'),
    'clearance_sections_m': Field('m', "unavailable", (5,), 'float64', 'sample'),
    'horizontal_drag_world_N': Field('N', "unavailable", (2,), 'float64', 'sample'),
    'horizontal_wave_force_world_N': Field('N', "unavailable", (2,), 'float64', 'sample'),
    'step_t': Field('s', "unavailable", (), 'float64', 'interval'),
    'step_acceleration_world_mps2': Field('m/s²', "unavailable", (3,), 'float64', 'interval'),
    'step_actual_angular_acceleration_body_radps2': Field('rad/s²', "unavailable", (3,), 'float64', 'interval'),
    'step_actual_acceleration_world_mps2': Field('m/s²', "unavailable", (3,), 'float64', 'interval'),
}


NEUTRAL_MULTIPLIERS = {"cavitation_factor", "ventilation_factor", "near_water_thrust_gain", "near_water_torque_gain"}


ALIASES = {
    "recovering_attitude": "recovering", "available_thrust_N": "command_thrust_limit_N",
    "ambient_clearance_m": "height_background_m", "detection_clearance_m": "height_detection_m",
    "command_rpm": "command_target_rpm", "wetRefRPM": "wet_reference_rpm",
    "exit_fr_outside_history": "exit_fr_outside", "near_water_thrust_delta_N": "near_thrust_N",
    "near_water_torque_delta_Nm": "near_torque_Nm", "near_water_extrapolated": "near_outside",
    "target_thrust_N": "command_target_thrust_N", "carried_water_mass_kg": "carried_water_kg",
}


def inventory_columns(history, metadata):
    """Resolve recorded or derived channels and list explicit unavailable channels."""
    h = history
    dt = metadata["runtime"]["dt_s"]
    n = len(h["t"])
    descriptors = metadata["manifest"]["history"]["fields"]
    columns, manifest = {}, {}

    def put(name, values, source, validity="recorded"):
        field = INVENTORY[name]
        count = n - (field.axis == "interval")
        values = np.asarray(values)
        if values.shape != (count, *field.shape):
            raise ValueError(f"inventory {name}: incompatible shape {values.shape}")
        columns[name] = values.astype(field.dtype, copy=False)
        manifest[name] = {"axis": field.axis, "shape": list(values.shape), "dtype": field.dtype,
                          "unit": field.unit, "source": source, "validity": validity,
                          "time_semantics": "interval starting at t[k]" if field.axis == "interval" else "at t[k]"}

    sectional = metadata["resolved_config"]["scenario"]["hull_hydro_model"] == "sectional"
    for name in INVENTORY:
        source = name if name in h else ALIASES.get(name, name)
        if source in h and (name != "hydro_added_inertia_6x6" or sectional):
            validity = {"reference_position_world_m": "reference_valid" if "reference_valid" in h else "recorded",
                        "reference_velocity_world_mps": "reference_valid" if "reference_valid" in h else "recorded",
                        "cavitation_sigma": "cavitation_sigma_valid", "wetRefRPM": "ref_valid",
                        "command_rpm": "control_updated", "target_thrust_N": "control_updated",
                        "target_thrust_clipped": "control_updated",
                        "horizontal_force_demand_world_N": "control_updated",
                        "available_thrust_N": "control_updated"}.get(name, "recorded")
            put(name, h[source], descriptors[source]["source"], validity)
    if "wake_frame_step" in h:
        stride = metadata["resolved_config"]["wake_clock"]["stride"]
        frame = h["wake_frame_step"]
        put("wake_frame", np.where(frame < 0, -1, frame // stride), "committed frame step divided by wake stride")
    if "height_local_m" in h:
        put("height", h["height_local_m"], "height_local_m")
    q = h["quaternion_wxyz"]
    w, x, y, z = q.T
    put("roll_pitch_yaw_rad", np.column_stack((
        np.arctan2(2*(w*x + y*z), 1-2*(x*x+y*y)),
        np.arcsin(np.clip(2*(w*y-z*x), -1., 1.)),
        np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
    )), "quaternion_wxyz (ZYX)")
    put("actual_tilt_rad", np.arccos(np.clip(1 - 2*(x*x + y*y), -1., 1.)), "quaternion_wxyz")
    for name, source in (("z", "position_world_m"), ("v", "velocity_world_mps"),
                         ("refZ", "reference_position_world_m"), ("refV", "reference_velocity_world_mps")):
        if source in h:
            put(name, h[source][:, 2], f"{source}[:, 2]",
                "reference_valid" if name.startswith("ref") and "reference_valid" in h else "recorded")
    if "weight_target" in h:
        for tag, column in (("thrust", 0), ("torque", 1)):
            put(f"{tag}_water_target", h["weight_target"][:, :, column], "weight_target")
            put(f"{tag}_water_weight", h["weight_used"][:, :, column], "weight_used")
    if "height_detection_m" in h:
        put("air_surface_delta_m", h["height_background_m"] - h["height_detection_m"], "background minus detection clearance")
        put("vortex_surface_delta_m", h["height_detection_m"] - h["height_local_m"], "detection minus local clearance")
    if "rotor_position_world_m" in h and "height_local_m" in h:
        put("local_water_elevation_rotor_m", h["rotor_position_world_m"][:, :, 2] - h["height_local_m"], "hub z minus local clearance")
        put("water_elevation_rotor_m", h["rotor_position_world_m"][:, :, 2] - h["height_background_m"], "hub z minus background clearance")
    if "requested_wrench" in h:
        put("total_thrust_demand_N", h["requested_wrench"][:, 0], "requested_wrench on control update", "control_updated")
        put("torque_command_body_Nm", h["requested_wrench"][:, 1:], "requested_wrench on control update", "control_updated")
        axis = h["desired_thrust_axis_world"]
        put("command_tilt_rad", np.where(np.linalg.norm(axis, axis=1) > 0, np.arccos(np.clip(axis[:, 2], -1, 1)), 0),
            "desired thrust axis on control update", "desired axis nonzero")
    put("step_t", h["t"][:-1], "t[:-1]")
    put("step_acceleration_world_mps2", h["acceleration_world_mps2"][:-1], "acceleration_world_mps2[:-1]")
    for name, source in (("step_actual_acceleration_world_mps2", "velocity_world_mps"),
                         ("step_actual_angular_acceleration_body_radps2", "omega_body_radps")):
        put(name, np.diff(h[source], axis=0) / dt, f"diff({source}) / dt")
    put("thrust_total_N", h["T"].sum(axis=1), "sum of recorded rotor thrust")

    terms = metadata["manifest"]["history"]["term_ids"]
    force = np.where(h["active_terms"][..., None], h["force_terms_world_N"], 0.)
    moment = np.where(h["active_terms"][..., None], h["moment_terms_body_Nm"], 0.)

    def group(prefix):
        mask = [term.startswith(prefix) for term in terms]
        return force[:, mask].sum(axis=1), moment[:, mask].sum(axis=1)

    def sections(prefix, values):
        ids = metadata["float_ids"]
        channel = np.zeros((n, 5, 3))
        if len(ids) == 5:
            for i, section in enumerate(ids):
                key = prefix + section
                if key in terms:
                    channel[:, i] = values[:, terms.index(key)]
            return channel
        return None

    if all("rotor." + rotor in terms for rotor in metadata["rotor_ids"]):
        indices = [terms.index("rotor." + rotor) for rotor in metadata["rotor_ids"]]
        put("rotor_torque_body_Nm", moment[:, indices], "adopted rotor term moments")
    for names, prefix in ((("buoyancy_N", "buoyancy_moment_body_Nm"), "buoyancy."),
                          (("wave_N", "wave_moment_body_Nm"), "incident.")):
        total_f, total_m = group(prefix)
        put(names[0], total_f[:, 2], f"adopted {prefix} force")
        put(names[1], total_m, f"adopted {prefix} moment")
    wave_force, _ = group("incident.")
    drag, _ = group("drag.")
    film, film_m = group("hull_film.")
    put("wave_force_world_N", wave_force, "adopted incident wave terms")
    put("horizontal_wave_force_world_N", wave_force[:, :2], "adopted incident wave terms")
    put("horizontal_drag_world_N", drag[:, :2], "adopted drag terms")
    for name, vector in (("drag_N", drag), ("body_drag_N", drag), ("film_N", film),
                         ("entry_N", group("transport.")[0])):
        put(name, vector[:, 2], "adopted load terms, world Z")
    put("hull_film_moment_body_Nm", film_m, "adopted hull film terms")
    for name, prefix, values in (
        ("buoyancyN", "buoyancy.", force), ("buoyancy_moment_sections_body_Nm", "buoyancy.", moment),
        ("wave_force_sections_world_N", "incident.distributed.", force),
        ("wave_moment_sections_body_Nm", "incident.distributed.", moment),
    ):
        channel = sections(prefix, values)
        if channel is not None:
            if name == "buoyancyN" and "buoyancy.central" in terms:
                channel[:, 0] = force[:, terms.index("buoyancy.central")]
            put(name, channel[:, :, 2] if name == "buoyancyN" else channel, f"adopted {prefix} section terms")
    if sectional:
        for kind in ("drag", "excitation", "transport"):
            vectors = group(f"{kind}.sectional.")
            put(f"hydro_{kind}_generalized", np.column_stack(vectors), f"adopted {kind}.sectional terms")
    for name, field in INVENTORY.items():
        if name in manifest:
            continue
        shape = (n - (field.axis == "interval"), *field.shape)
        value = 1 if name in NEUTRAL_MULTIPLIERS else 0
        put(name, np.full(shape, value, dtype=field.dtype), "unavailable", "unavailable")
    return columns, manifest


def validate_inventory(arrays, metadata, count):
    descriptors = metadata["manifest"]["inventory"]
    if set(descriptors) != set(INVENTORY):
        raise ValueError("history inventory fields do not match schema")
    for name, field in INVENTORY.items():
        descriptor = descriptors[name]
        shape = (count - (field.axis == "interval"), *field.shape)
        array = arrays[name]
        if (array.shape != shape or array.dtype != np.dtype(field.dtype)
            or descriptor["shape"] != list(shape) or descriptor["dtype"] != field.dtype
            or descriptor["unit"] != field.unit or descriptor["axis"] != field.axis
            or not isinstance(descriptor["source"], str) or not descriptor["source"]
            or not np.isfinite(array).all()):
            raise ValueError(f"{name}: invalid inventory column")
        if descriptor["validity"] == "unavailable":
            fill = 1 if name in NEUTRAL_MULTIPLIERS else 0
            if descriptor["source"] != "unavailable" or not np.all(array == fill):
                raise ValueError(f"{name}: invalid unavailable marker")
