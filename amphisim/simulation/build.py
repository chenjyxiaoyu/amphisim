"""Bind scenario capabilities and prepare immutable inputs before running."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

from amphisim.backends.numpy_backend import solve
from amphisim.calibration.build_tables import REFERENCE_TABLE_ID, load_reference_map
from amphisim.configuration import ResolvedConfig
from amphisim.control.allocation import x_pid_mixer
from amphisim.control.command import AirCommand, AirCommandMap, hold_duty
from amphisim.control.controller import AirPID
from amphisim.control.observations import Observation, sample_ideal
from amphisim.core.clock import FixedClock
from amphisim.core.types import BodyState, LoadTerms, Reference, constant_array
from amphisim.motor import BatteryParams, BusSolution, MotorParams, SharedBus, solve_shared_bus
from amphisim.propeller import PropellerLoad, PropellerMap
from amphisim.simulation.initialize import trim_air
from amphisim.simulation.reference import HoverReference
from amphisim.vehicle.assembly import angular_damping_term, pulse_term
from amphisim.vehicle.definition import DryBody, Geometry, ShaftLayout
from amphisim.vehicle.geometry import DisplacementGeometry

type Capability = tuple[str, str | bool]
type Implementation = Callable[..., object]

# Register concrete implementations here as their numerical modules land.
_IMPLEMENTATIONS: Mapping[Capability, Implementation] = MappingProxyType({
    ("rigid_body", "numpy"): solve,
    ("powertrain", "shared_bus"): solve_shared_bus,
    ("static_map", "tabulated"): PropellerMap.lookup,
    ("trim", "air_symmetric"): trim_air,
    ("control_mode", "fixed_duty"): hold_duty,
    ("control_mode", "air_pid"): AirPID.compute,
    ("allocation", "air_pid_bounded"): x_pid_mixer,
    ("reference_mode", "hover_constant"): HoverReference,
    ("observation_mode", "ideal"): sample_ideal,
    ("motion_mode", "free"): partial(solve, mode="free"),
    ("motion_mode", "locked"): partial(solve, mode="locked"),
})


class MissingCapabilities(ValueError):
    def __init__(self, scenario_id: str, missing: tuple[Capability, ...]):
        self.scenario_id = scenario_id
        self.missing = missing
        details = ", ".join(f"{key}={value}" for key, value in missing)
        super().__init__(f"scenario {scenario_id!r} has unimplemented capabilities: {details}")


def _requested(snapshot: dict, *, fixed_duty: bool = False) -> tuple[Capability, ...]:
    scenario = snapshot["scenario"]
    models = snapshot["effective_models"]
    trim = models["trim"]
    if trim == "symmetric" and scenario["crossing"] == "hover" and scenario["near_water_model"] == "off":
        trim = "air_symmetric"
    result = [
        ("rigid_body", "numpy"), ("motion_mode", scenario["motion_mode"]),
        ("powertrain", "shared_bus"), ("static_map", models["static_map"]),
        ("trim", trim), ("reference_mode", scenario["reference"]["reference_mode"]),
        ("control_mode", scenario["control_mode"]), ("observation_mode", scenario["observation_mode"]),
        ("allocation", models["allocation"]), ("recording.level", scenario["recording"]["level"]),
    ]
    if scenario["recording"]["plots"]:
        result.append(("recording.plots", True))
    if scenario["horizontal_position_hold"]:
        result.append(("horizontal_position_hold", True))
    if scenario["near_water_model"] != "off":
        result.append(("near_water_model", scenario["near_water_model"]))
    # Hover uses the air-only propulsion path. A near-water hover still
    # needs surface sampling to compute clearance.
    if scenario["crossing"] != "hover" or scenario["near_water_model"] != "off" or scenario["wake_model"] != "off":
        result.append(("water_surface.mode", snapshot["environment"]["water_surface"]["mode"]))
    if scenario["wake_model"] != "off":
        result.append(("wake_model", scenario["wake_model"]))
    for key in ("blade_film_inertia", "blade_film_torque"):
        if scenario[key]:
            result.append((key, True))
    if scenario["crossing"] != "hover":
        for key in ("buoyancy_model", "wave_load_model", "hull_hydro_model", "rotor_transition_model"):
            result.append((key, scenario[key]))
        if scenario["hull_film_model"] != "off":
            result.append(("hull_film_model", scenario["hull_film_model"]))
        for key in ("direction", "disk", "water_rate"):
            result.append((key, models[key]))
        if scenario["hull_hydro_model"] == "sectional":
            result.append(("rotational_inertia", models["rotational_inertia"]))
        transition = scenario["transition"]
        if scenario["crossing"] == "exit" or models["direction"] == "local":
            result.append(("transition.depth_law", transition["depth_law"]))
        if scenario["crossing"] == "entry" or models["direction"] == "local":
            result.append(("transition.entry_model", transition["entry_model"]))
        if transition["entry_model"] == "ventilation":
            for key in ("ventilation", "cavitation"):
                if transition[key] != "off":
                    result.append((f"transition.{key}", transition[key]))
    dry = trim == "air_symmetric" and models["static_map"] == "tabulated" and not any(
        key in {"water_surface.mode", "blade_film_inertia", "blade_film_torque"} for key, _ in result
    )
    if (not fixed_duty and dry and scenario["control_mode"] == "pid"
        and scenario["observation_mode"] == "ideal" and models["allocation"] == "bus_checked"):
        overridden = {"reference_mode", "control_mode", "allocation", "recording.level",
                      "recording.plots", "horizontal_position_hold"}
        result = [(key, value) for key, value in result if key not in overridden]
        result.extend((("reference_mode", "hover_constant"), ("control_mode", "air_pid"),
                       ("allocation", "air_pid_bounded")))
    if fixed_duty:
        if not dry:
            raise ValueError("fixed-duty stepping requires the dry-air symmetric trim and tabulated map")
        skipped = {"reference_mode", "control_mode", "observation_mode", "allocation",
                   "recording.level", "recording.plots", "horizontal_position_hold"}
        result = [(key, value) for key, value in result if key not in skipped]
        result.extend((("control_mode", "fixed_duty"), ("observation_mode", "ideal")))
    return tuple(result)


def required_capabilities(config: ResolvedConfig, *, fixed_duty: bool = False) -> tuple[Capability, ...]:
    """List the branches that must have concrete implementations."""
    return _requested(config.snapshot(), fixed_duty=fixed_duty)


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value



@dataclass(frozen=True, slots=True)
class AirStepBindings:
    lookup_air: Callable[[np.ndarray], PropellerLoad]
    observe: Callable[[BodyState, np.ndarray], Observation]
    command: Callable[[np.ndarray], np.ndarray]
    solve_bus: Callable[..., BusSolution]
    damping_load: Callable[[np.ndarray], LoadTerms]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedModel:
    _config: ResolvedConfig
    experiment_name: str | None
    configuration: Mapping
    implementations: Mapping[Capability, Implementation]
    clock: FixedClock
    rotor_positions_m: np.ndarray
    inertia_com_kg_m2: np.ndarray
    geometry: Geometry
    displacement: DisplacementGeometry
    dry_body: DryBody
    propeller_map: PropellerMap | None
    powertrain: SharedBus
    shaft_layout: ShaftLayout
    air_step: AirStepBindings | None
    pid: Callable[[Observation, Reference, float, float], tuple[AirCommand, float]] | None
    reference: HoverReference | None
    body_solver: Implementation
    pulse_load: Callable[[float], LoadTerms]

    def manifest(self) -> dict:
        result = self._config.snapshot()
        result["experiment_name"] = self.experiment_name
        if self.pid is not None:
            result["control_clock"] = {"period_s": self.clock.control_period_s,
                                       "stride": self.clock.control_stride}
        result["active_capabilities"] = dict(self.implementations.keys())
        if self.propeller_map is not None:
            result["static_table"] = {
                "id": REFERENCE_TABLE_ID, "sha256": self.propeller_map.source_sha256,
            }
        return result


def prepare(
    config: ResolvedConfig, resources: str | Path, *,
    implementations: Mapping[Capability, Implementation] | None = None,
    experiment_name: str | None = None,
    fixed_duty: bool = False,
) -> PreparedModel:
    """Bind stateless implementations to constants. Each run owns its mutable state."""
    if resources == "" or Path(resources).resolve() != config.resource_root:
        raise ValueError("resource root must match the root used to resolve the scenario")
    snapshot = config.snapshot()
    scenario_id = snapshot["scenario_id"]
    if experiment_name is not None and (
        not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_name) or experiment_name == scenario_id
    ):
        raise ValueError("experiment_name must be a safe ID distinct from scenario_id")
    registry = dict(_IMPLEMENTATIONS)
    if implementations is not None:
        registry.update(implementations)
    required = _requested(snapshot, fixed_duty=fixed_duty)
    missing = tuple(key for key in required if not callable(registry.get(key)))
    if missing:
        raise MissingCapabilities(scenario_id, missing)
    scenario = snapshot["scenario"]
    timing = scenario["timing"]
    clock = FixedClock.from_periods(
        timing["dt_s"], timing["duration_s"], snapshot["effective_models"]["wake_period_s"],
        timing.get("control_period_s"),
    )
    vehicle = snapshot["vehicle"]
    rotor_positions = constant_array([rotor["position_mount_m"] for rotor in vehicle["rotors"]])
    segments = vehicle["hull"].get("segments")
    geometry = Geometry.from_mounts(
        tuple(rotor["id"] for rotor in vehicle["rotors"]), rotor_positions,
        vehicle["mass_properties"]["center_of_mass_mount_m"],
        sections=None if segments is None else tuple(
            (segment["id"], segment["center_mount_m"]) for segment in segments
        ),
    )
    if segments is None:
        hull = vehicle["hull"]
        displacement = DisplacementGeometry.reference(geometry, hull["displacement_m3"], hull["arm_volume_fraction"])
    else:
        displacement = DisplacementGeometry.explicit(geometry,
            [item["semi_axes_m"] for item in segments], [item["orientation_wxyz"] for item in segments])
        declared = vehicle["hull"]["displacement_m3"]
        if declared <= 0 or not np.isclose(displacement.volume_m3.sum(), declared, rtol=1e-8, atol=0):
            raise ValueError(f"scenario {scenario_id!r}: declared displacement does not match sealed sections")
    dry_body = DryBody(
        vehicle["mass_properties"]["dry_mass_kg"],
        vehicle["mass_properties"]["inertia_com_kg_m2"],
        snapshot["environment"]["gravity_mps2"],
        float(np.max(np.linalg.norm(geometry.hub_arm_B, axis=1))),
    )
    propeller_map = None
    static_capability = ("static_map", snapshot["effective_models"]["static_map"])
    if registry[static_capability] is PropellerMap.lookup:
        try:
            propeller_map = load_reference_map(
                config.resource_root, snapshot["propulsion"]["propeller"], snapshot["environment"],
            )
        except ValueError as error:
            raise ValueError(f"scenario {scenario_id!r}: {error}") from error
    air_trim = ("trim", "air_symmetric")
    if air_trim in required and registry[air_trim] is trim_air and propeller_map is None:
        raise ValueError(f"scenario {scenario_id!r}: air trim requires a prepared reversible static propeller map")
    propulsion = snapshot["propulsion"]
    try:
        motor = MotorParams(**propulsion["motor"]["params"])
        battery = BatteryParams(**propulsion["battery"]["params"])
        powertrain = SharedBus(geometry.rotor_ids, (motor,) * len(geometry.rotor_ids), battery)
    except ValueError as error:
        raise ValueError(f"scenario {scenario_id!r}: invalid propulsion parameters: {error}") from error
    try:
        shaft_layout = ShaftLayout(
            geometry.rotor_ids, [rotor["thrust_axis_body"] for rotor in vehicle["rotors"]],
            [rotor["spin"] for rotor in vehicle["rotors"]],
        )
    except ValueError as error:
        raise ValueError(f"scenario {scenario_id!r}: invalid rotor axes or spins: {error}") from error
    motion = ("motion_mode", scenario["motion_mode"])
    body_solver = registry[motion]
    if body_solver is _IMPLEMENTATIONS[motion]:
        body_solver = partial(registry[("rigid_body", "numpy")], mode=scenario["motion_mode"])
    air_step = None
    pid = None
    reference = None
    pid_key = ("control_mode", "air_pid")
    if pid_key in required and (propeller_map is not None or registry[pid_key] is AirPID.compute):
        if propeller_map is None:
            raise ValueError(f"scenario {scenario_id!r}: air PID requires a reversible static map")
        def inverse(thrust):
            result = propeller_map.rpm_for_thrust(thrust, "air", strict=True)
            return result.rpm, result.Q_Nm
        command_map = AirCommandMap(
            inverse, float(propeller_map.table.thrust_N[0, -1]), powertrain.ke_kt,
            powertrain.winding_resistance_ohm, powertrain.no_load_current_A,
            powertrain.current_limit_A, powertrain.esc_gain, battery.open_circuit_voltage_V,
            battery.battery_resistance_ohm,
        )
        gains = scenario["control"]
        attitude = snapshot["controller"]
        position = scenario["position_control"]
        controller = AirPID(
            dry_body.mass_kg, dry_body.gravity_mps2, dry_body.inertia_B,
            (gains["kp_per_s2"], gains["kd_per_s"], gains["ki_per_s3"]), gains["integral_limit_m_s"],
            constant_array(attitude["attitude_kp"]), constant_array(attitude["attitude_kd"]),
            (position["kp_per_s2"], position["kd_per_s"]) if scenario["horizontal_position_hold"] else None,
            position["tilt_limit_rad"], registry[("allocation", "air_pid_bounded")](geometry, shaft_layout),
            command_map,
        )
        pid = partial(registry[pid_key], controller)
        reference = registry[("reference_mode", "hover_constant")](
            scenario["reference"]["target_z_m"], scenario["yaw_reference_rad"],
        )
    if fixed_duty or pid is not None:
        lookup = registry[static_capability]
        if lookup is PropellerMap.lookup:
            lookup_air = partial(lookup, propeller_map, mode="air")
        else:
            def lookup_air(rpm):
                # An injected lookup may retain its query. Transfer independent storage.
                return lookup(propeller_map, rpm.copy(), "air")
        air_step = AirStepBindings(
            lookup_air,
            registry[("observation_mode", "ideal")],
            registry[("control_mode", "fixed_duty")],
            registry[("powertrain", "shared_bus")],
            partial(angular_damping_term, dry_body.inertia_B, wet_fraction=0.0, sectional=False),
        )
    return PreparedModel(
        config, experiment_name, _freeze(snapshot),
        MappingProxyType({key: registry[key] for key in required}), clock,
        rotor_positions,
        dry_body.inertia_B,
        geometry,
        displacement,
        dry_body,
        propeller_map,
        powertrain,
        shaft_layout,
        air_step,
        pid,
        reference,
        body_solver,
        partial(pulse_term, start_s=scenario["pulse_start_s"], duration_s=scenario["pulse_duration_s"],
                moment_xy_B=(scenario["pulse_roll_Nm"], scenario["pulse_pitch_Nm"])),
    )
