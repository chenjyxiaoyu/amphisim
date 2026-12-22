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
    "recovering": Field("1", "current recovery decision", dtype="bool"),
    "desired_thrust_axis_world": Field("1", "requested thrust axis on update", (3,)),
    "priority_integrals_m_s": Field("m·s", "committed x, y, z priority integrals", (3,)),
})


def fields_for(row, *, archive_kind=None):
    if archive_kind is None:
        archive_kind = ("wave_crossing_v1" if "wake_frame_step" in row else
                        "still_water_v1" if "regime" in row else "dry_hover_core_v1")
    fields = {"wave_crossing_v1": WAVE_FIELDS, "still_water_v1": WET_FIELDS,
              "dry_hover_core_v1": FIELDS}[archive_kind]
    return {**fields, **CONTROL_FIELDS} if "observation_time_s" in row else fields
