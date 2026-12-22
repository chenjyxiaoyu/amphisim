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

    def sample_shape(self, term_count: int) -> tuple[int, ...]:
        return tuple(term_count if size == "term" else size for size in self.shape)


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
