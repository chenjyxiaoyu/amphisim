"""Field schema for the recorded dry-air fixed-duty sample stream."""

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Field:
    unit: str
    source: str
    shape: tuple[int | str, ...] = ()
    dtype: str = "float64"
    axis: str = "sample"

    def sample_shape(self, term_count: int, section_count: int = 0) -> tuple[int, ...]:
        return tuple(term_count if size == "term" else section_count if size == "section" else size for size in self.shape)


FIELDS = MappingProxyType({
    "t": Field("s", "integer simulation clock"),
    "position_world_m": Field("m", "committed body position in W", (3,)),
    "velocity_world_mps": Field("m/s", "committed body velocity in W", (3,)),
    "quaternion_wxyz": Field("1", "committed body-to-world attitude", (4,)),
    "omega_body_radps": Field("rad/s", "committed angular velocity in B", (3,)),
    "height": Field("m", "diagnostic hub clearance above the still-water datum", (4,)),
    "rpm": Field("rpm", "committed shaft speed before table clipping", (4,)),
    "rpm_clipped": Field("1", "static map lookup", (4,), "bool"),
    "T": Field("N", "static map thrust at committed shaft speed", (4,)),
    "Q": Field("N·m", "static map torque at committed shaft speed", (4,)),
    "duty": Field("1", "applied command at the current sample", (4,)),
    "control_updated": Field("1", "control tick evaluated at this sample", dtype="bool"),
    "height_integral_m_s": Field("m·s", "committed height integral at sample start"),
    "I": Field("A", "shared bus winding currents", (4,)),
    "Ibat": Field("A", "shared bus pack current"),
    "bus": Field("V", "shared bus voltage"),
    "bus_residual_V": Field("V", "shared bus equation residual"),
    "bus_converged": Field("1", "shared bus solve", dtype="bool"),
    "step_load_torque_Nm": Field("N·m", "discrete shaft load including final-sample evaluation", (4,)),
    "force_world_N": Field("N", "load assembly before dry gravity in W", (3,)),
    "torque_body_Nm": Field("N·m", "load assembly before dry gyroscopic term in B", (3,)),
    "force_terms_world_N": Field("N", "assembly term rows in W", ("term", 3)),
    "moment_terms_body_Nm": Field("N·m", "assembly term rows in B", ("term", 3)),
    "active_terms": Field("1", "assembly adoption mask", ("term",), "bool"),
    "effective_inertia": Field("kg, kg·m, kg·m² by block", "body solve mass matrix", (6, 6)),
    "acceleration_world_mps2": Field("m/s²", "body equation solution in W", (3,)),
    "solve_residual": Field("1", "normalized active body equation residual"),
})


REGIME_CODE = MappingProxyType({"dry": 0, "entering": 1, "submerged": 2, "exiting": 3, "undecided": 4})


WET_FIELDS = MappingProxyType({
    **FIELDS,
    "T": Field("N", "adopted rotor thrust at committed shaft speed", (4,)),
    "Q": Field("N·m", "adopted rotor resistance at committed shaft speed", (4,)),
    "height_background_m": Field("m", "hub clearance to background surface", (4,)),
    "height_local_m": Field("m", "hub clearance to local surface", (4,)),
    "disk_wet_fraction": Field("1", "sampled disk wetting", (4,)),
    "disk_min_clearance_m": Field("m", "geometric disk minimum clearance", (4,)),
    "disk_max_clearance_m": Field("m", "geometric disk maximum clearance", (4,)),
    "wet_detection": Field("1", "filtered hub wet detection", (4,)),
    "ref_valid": Field("1", "deep-water window confirmed", (4,), "bool"),
    "wet_reference_rpm": Field("rpm", "available deep-water reference", (4,)),
    "command_limited": Field("1", "allocation restricted thrust at the current control tick", (4,), "bool"),
    "limit_reason": Field("1", "0 unrestricted, 1 bounded allocation, 2 held command", (4,)),
    "regime": Field("1", "0 dry, 1 entering, 2 submerged, 3 exiting, 4 undecided", (4,)),
    "weight_target": Field("1", "target water weights for thrust and torque", (4, 2)),
    "weight_used": Field("1", "adopted water weights for thrust and torque", (4, 2)),
    "exit_fr_outside": Field("1", "exit calibration outside Froude range", (4,), "bool"),
    "added_mass_kg": Field("kg", "scalar centered added mass in body solve"),
    "hull_displaced_fraction": Field("1", "centered hull displaced fraction for growth"),
    "reference_position_world_m": Field("m", "current reference position in W", (3,)),
})


WAVE_FIELDS = MappingProxyType({
    **WET_FIELDS,
    "height_detection_m": Field("m", "hub clearance to detection surface", (4,)),
    "clearance_rate_mps": Field("m/s", "hub clearance rate along current path", (4,)),
    "wake_frame_step": Field("1", "latest committed dynamic frame, -1 when inactive", dtype="int64"),
    "wake_frame_center_m": Field("m", "latest committed dynamic frame center in W", (2,)),
    "wake_head_m": Field("m", "four source pressure heads for the next state", (4,)),
    "wake_frame_correction_m": Field("m", "new frame minus extrapolated previous frame at current hubs", (4,)),
    "vortex_depth_m": Field("m", "committed local vortex depth", (4,)),
    "next_vortex_depth_m": Field("m", "next committed local vortex depth, current on final sample", (4,)),
    "weight_next": Field("1", "candidate water weights for thrust and torque", (4, 2)),
    "carried_water_kg": Field("kg", "adopted retained-water mass"),
    "hull_pickup_kg": Field("kg", "retained mass picked up in each section", ("section",)),
    "blade_film_mass_kg": Field("kg", "committed blade film mass", (4,)),
    "blade_film_inertia_kg_m2": Field("kg·m²", "adopted blade film shaft inertia", (4,)),
    "blade_film_torque_Nm": Field("N·m", "adopted blade film torque increment", (4,)),
    "near_thrust_N": Field("N", "near-water thrust increment", (4,)),
    "near_torque_Nm": Field("N·m", "near-water torque increment", (4,)),
    "near_outside": Field("1", "active near-water correction clipped to calibration", (4,), "bool"),
})


CONTROL_FIELDS = MappingProxyType({
    "reference_position_world_m": WET_FIELDS["reference_position_world_m"],
    "reference_velocity_world_mps": Field("m/s", "current reference velocity in W", (3,)),
    "observation_time_s": Field("s", "measurement timestamp, -1 while awaiting first measurement"),
    "command_curve_weights": Field("1", "adopted T and Q water weights, -1 between updates", (4, 2)),
    "command_target_rpm": Field("rpm", "nominal command rpm on update", (4,)),
    "command_target_thrust_N": Field("N", "allocated command thrust on update", (4,)),
    "command_thrust_limit_N": Field("N", "per-rotor equal-load preliminary bound", (4,)),
    "requested_wrench": Field("N, N·m", "requested thrust and body moments on update", (4,)),
    "allocated_wrench": Field("N, N·m", "steady attainable thrust and body moments on update", (4,)),
    "allocation_stage": Field("1", "0 direct, 1 yaw, 2 thrust, 3 roll/pitch, 4 infeasible, -1 held", dtype="int64"),
    "allocation_yaw_degenerate": Field("1", "yaw slope is degenerate", dtype="bool"),
    "allocation_candidate_bus_V": Field("V", "steady feasibility bus estimate on update"),
    "allocation_candidate_current_A": Field("A", "steady feasibility currents on update", (4,)),
    "horizontal_force_demand_world_N": Field("N", "bounded priority force demand on control update", (2,)),
    "xy_engagement": Field("1", "committed horizontal recovery engagement"),
    "recovering": Field("1", "current recovery decision", dtype="bool"),
    "desired_thrust_axis_world": Field("1", "requested thrust axis on update", (3,)),
    "priority_integrals_m_s": Field("m·s", "committed x, y, z priority integrals", (3,)),
})


SCHEDULE_FIELDS = MappingProxyType({
    "measurement_sampled_s": Field("s", "body, shaft and switch acquisition times; -1 if missing", (3,)),
    "measurement_arrived_s": Field("s", "body, shaft and switch arrival times; -1 if missing", (3,)),
    "control_source": Field("1", "0 fixed, 1 waiting, 2 hold, 3 controller", dtype="int64"),
    "control_held_since_s": Field("s", "start time of the selected held duty value"),
    "control_has_interval": Field("1", "sample has a following physical interval", dtype="bool"),
})


def fields_for(row, *, archive_kind=None):
    if archive_kind is None:
        archive_kind = ("wave_crossing_v1" if "wake_frame_step" in row else
                        "still_water_v1" if "regime" in row else "dry_hover_core_v1")
    fields = {"wave_crossing_v1": WAVE_FIELDS, "still_water_v1": WET_FIELDS,
              "dry_hover_core_v1": FIELDS}[archive_kind]
    if "effective_duty" in row:
        fields = {**fields, **{key: value for key, value in AUXILIARY_FIELDS.items() if key in row}}
    if "cavitation_sigma_valid" in row:
        fields = {**fields, **{key: value for key, value in WET_AUXILIARY_FIELDS.items() if key in row}}
    if "wake_nd_height_m" in row:
        fields = {**fields, **{key: value for key, value in WAVE_AUXILIARY_FIELDS.items() if key in row}}
    if "measurement_sampled_s" in row:
        fields = {**fields, **SCHEDULE_FIELDS}
    return {**fields, **{key: value for key, value in CONTROL_FIELDS.items()
                         if key in row or key not in {"horizontal_force_demand_world_N", "xy_engagement"}}} if "observation_time_s" in row else fields


AUXILIARY_FIELDS = MappingProxyType({
    "rotor_position_world_m": Field("m", "current hub positions in W", (4, 3)),
    "effective_shaft_inertia_kg_m2": Field("kg·m²", "dry shaft plus adopted film inertia", (4,)),
    "reference_valid": Field("1", "controller or prescribed reference available", dtype="bool"),
    "reference_position_world_m": WET_FIELDS["reference_position_world_m"],
    "reference_velocity_world_mps": CONTROL_FIELDS["reference_velocity_world_mps"],
    "command_rpm": Field("rpm", "nominal controller shaft speed on update", (4,)),
    "target_thrust_N": Field("N", "adopted controller target thrust on update", (4,)),
    "inverse_requested_thrust_N": Field("N", "requested per-rotor thrust before inverse-domain clipping", (4,)),
    "target_thrust_clipped": Field("1", "target constrained to inverse curve domain on update", (4,), "bool"),
    "esc_loss_W": Field("W", "effective ESC power loss", (4,)),
    "shaft_stop_Nm": Field("N·m", "unilateral zero-speed reaction", (4,)),
    "shaft_drive_Nm": Field("N·m", "applied motor torque", (4,)),
    "effective_duty": Field("1", "shared bus effective ESC duty", (4,)),
    "current_limited": Field("1", "shared bus winding current clamp", (4,), "bool"),
})
WET_AUXILIARY_FIELDS = MappingProxyType({
    "ventilation_factor": Field("1", "adopted entry ventilation multiplier", (4,)),
    "cavitation_sigma": Field("1", "rotor cavitation diagnostic", (4,)),
    "cavitation_sigma_valid": Field("1", "cavitation diagnostic validity", (4,), "bool"),
    "cavitation_factor": Field("1", "rotor cavitation diagnostic multiplier", (4,)),
    "entry_depth_outside_history": Field("1", "entry calibration outside depth range", (4,), "bool"),
})
WAVE_AUXILIARY_FIELDS = MappingProxyType({
    "near_water_applicable": Field("1", "near-water correction applicability gate", (4,), "bool"),
    "wake_pit_depth_m": Field("m", "nonnegative adopted downwash depth at hubs", (4,)),
    "vortex_width_m": Field("m", "active vortex source width", (4,)),
    "air_wake_force_N": Field("N", "source force equivalent of next-state pressure head", (4,)),
    "near_water_thrust_gain": Field("1", "effective near-water thrust multiplier", (4,)),
    "near_water_torque_gain": Field("1", "effective near-water torque multiplier", (4,)),
    "wake_width_m": Field("m", "current downwash source width", (4,)),
    "analytic_wake_depth_m": Field("m", "committed analytic downwash depth", (4,)),
    "wake_nd_height_m": Field("m", "detection minus ambient elevation at the hubs", (4,)),
    "vortex_target_depth_m": Field("m", "vortex equilibrium depth candidate", (4,)),
    "vortex_reference_depth_m": Field("m", "vortex reference depth used by exit correlation", (4,)),
    "local_water_elevation_center_m": Field("m", "local free surface at body center"),
    "water_elevation_center_m": Field("m", "background free surface at body center"),
    "water_elevation_rate_along_path_mps": Field("m/s", "background elevation derivative along body path"),
    "water_surface_slope_center_xy": Field("1", "background surface slope at body center", (2,)),
    "water_relative_velocity_center_xy_mps": Field("m/s", "body velocity relative to local background particles", (2,)),
    "water_velocity_center_world_mps": Field("m/s", "background particle velocity at body center", (3,)),
    "water_acceleration_center_world_mps2": Field("m/s²", "background particle acceleration at body center", (3,)),
    "water_surface_slope_rotor_xy": Field("1", "background slope at rotor hubs", (4, 2)),
    "water_surface_slope_float_xy": Field("1", "background slope at hull section centers", ("section", 2)),
    "water_elevation_float_m": Field("m", "background free surface at hull section centers", ("section",)),
    "wet_fraction_sections": Field("1", "ellipsoid immersed volume fraction", ("section",)),
    "wet_volume_sections_m3": Field("m³", "ellipsoid immersed volume", ("section",)),
    "wet_centroid_sections_body_m": Field("m", "ellipsoid immersed centroid in B", ("section", 3)),
    "clearance_sections_m": Field("m", "hull section center clearance to local free surface", ("section",)),
    "hydro_added_inertia_6x6": Field("mixed SI", "sectional added inertia, zero when inactive", (6, 6)),
    "blade_film_wetness": Field("1", "current blade film wetness", (4,)),
    "hull_film_mass_sections_kg": Field("kg", "adopted retained water by section", ("section",)),
    "hull_film_weight_sections_N": Field("N", "adopted retained water weight, world Z", ("section",)),
    "hull_film_pickup_sections_N": Field("N", "adopted retained water pickup force, world Z", ("section",)),
})


WAKE_FIELDS = {
    "height_m": ("float64", "m", "committed downwash height"),
    "lower_xy_m": ("float64", "m", "world coordinates of the frame's lower-left cell"),
    "time_s": ("float64", "s", "first physical time of adoption"),
    "dx_m": ("float64", "m", "uniform grid spacing"),
    "sample_frame": ("int64", "1", "sample-to-committed-frame mapping"),
    "rate_mps": ("float64", "m/s", "committed Eulerian downwash derivative"),
}
