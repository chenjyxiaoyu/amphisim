"""Bind scenario capabilities and prepare immutable inputs before running."""

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace

from amphisim.propeller.transition import DirectionalMemory
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from math import ceil, cos, expm1, sin, tan
import re
from types import MappingProxyType

import numpy as np

from amphisim.backends.numpy_backend import solve
from amphisim.calibration.build_tables import (
    load_exit_calibration, load_near_water_calibration, load_reference_calibration, load_rebuilt,
)
from amphisim.configuration import ResolvedConfig, ScenarioResolver
from amphisim.control.allocation import PriorityAllocation, x_pid_mixer
from amphisim.control.command import AirCommand, AirCommandMap, PriorityCommandMap, hold_duty
from amphisim.control.attitude_priority import AttitudePriority
from amphisim.control.controller import AirPID
from amphisim.control.registry import BoundController, RESEARCH_CONTROLLERS, research_registration
from amphisim.nominal import bind_control_snapshot, bind_load_estimator, freeze_nominal, policy_tuning
from amphisim.control.load_aware import RotorLoadEstimator
from amphisim.simulation.clocks import ClockSensor
from amphisim.control.observations import Observation, sample_ideal
from amphisim.simulation.sensors import LimitedSensor
from amphisim.core.clock import FixedClock
from amphisim.core.types import BodyState, LoadTerms, Reference, constant_array
from amphisim.motor import BatteryParams, BusSolution, MotorParams, SharedBus, solve_shared_bus
from amphisim.propeller import PropellerLoad, PropellerMap
from amphisim.configuration.plant_trial import apply_trial, parameters
from amphisim.simulation.dispatch import COMMAND_SOURCE
from amphisim.simulation.initialize import trim_air
from amphisim.simulation.legacy_control import legacy_pid, legacy_priority
from amphisim.simulation.reference import HoverReference, LinearReference, SmoothReference
from amphisim.simulation.static_heave import trim_still
from amphisim.simulation.still_water import StillWaterBindings, buoyancy, sample, wave_evaluation
from amphisim.environment.water_surface import LinearWaves, StillWater
from amphisim.environment.spectrum import Components, generate
from amphisim.environment.wake_grid import WakeGrid, depression
from amphisim.hydrodynamics.added_inertia import Sectional
from amphisim.hydrodynamics.hull_film import RetainedWater
from amphisim.propeller.blade_film import BladeFilm
from amphisim.propeller.near_water import NearWaterTable
from amphisim.simulation.water import WaterModels
from amphisim.hydrodynamics.hull_loads import CentralHull, evaluate_central
from amphisim.propeller.disk import DiskGrid, still_water_wetting
from amphisim.propeller.entry import VentilationParams
from amphisim.propeller.transition import classify, evaluate

from amphisim.vehicle.assembly import angular_damping_term, pulse_term
from amphisim.vehicle.definition import DryBody, Geometry, ShaftLayout
from amphisim.vehicle.geometry import DisplacementGeometry

type Capability = tuple[str, str | bool]
type Implementation = Callable[..., object]

DEFAULT_DISK_RESOLUTION = (4, 12)

# Register concrete implementations here as their numerical modules land.
_IMPLEMENTATIONS: Mapping[Capability, Implementation] = MappingProxyType({
    ("rigid_body", "numpy"): solve,
    ("powertrain", "shared_bus"): solve_shared_bus,
    ("static_map", "tabulated"): PropellerMap.lookup,
    ("static_map", "bemt_residual_v1"): PropellerMap.lookup,
    ("trim", "air_symmetric"): trim_air,
    ("control_mode", "fixed_duty"): hold_duty,
    ("control_mode", "air_pid"): AirPID.compute,
    ("control_mode", "pid"): AirPID.compute,
    ("control_mode", "load_aware"): AttitudePriority.request,
    ("allocation", "bus_checked"): PriorityAllocation.from_geometry,
    ("horizontal_position_hold", True): AttitudePriority.request,
    ("observation_mode", "limited"): LimitedSensor.sample,
    ("reference_mode", "smooth"): SmoothReference,
    **{("reference_mode", mode): LinearReference for mode in ("ramp", "inclined", "step")},
    ("allocation", "air_pid_bounded"): x_pid_mixer,
    ("reference_mode", "hover_constant"): HoverReference,
    ("observation_mode", "ideal"): sample_ideal,
    ("motion_mode", "free"): partial(solve, mode="free"),
    ("motion_mode", "locked"): partial(solve, mode="locked"),
})


_STILL_IMPLEMENTATIONS = {
    ("motion_mode", "heave"): partial(solve, mode="heave"),
    ("trim", "symmetric"): trim_still,
    ("water_surface.mode", "still"): StillWater,
    ("buoyancy_model", "distributed"): buoyancy,
    ("wave_load_model", "central"): evaluate_central,
    ("hull_hydro_model", "central"): evaluate_central,
    ("hull_film_model", "empirical"): evaluate_central,
    ("rotor_transition_model", "quasisteady"): evaluate,
    ("direction", "local"): classify,
    ("disk", "hub"): still_water_wetting,
    ("water_rate", "continuous"): sample,
    ("transition.depth_law", "edge"): evaluate,
    ("transition.depth_law", "linear"): evaluate,
    ("transition.entry_model", "ventilation"): VentilationParams,
    ("transition.ventilation", "typical"): VentilationParams,
    ("transition.ventilation", "full"): VentilationParams,
    ("transition.cavitation", "on"): VentilationParams,

    **{("water_surface.mode", mode): LinearWaves for mode in ("travel", "finite", "uniform", "random", "spectrum")},
    ("wake_model", "analytic"): depression,
    ("wake_model", "dynamic"): WakeGrid,
    ("wave_load_model", "distributed"): WaterModels,
    ("hull_hydro_model", "sectional"): Sectional,
    ("rotational_inertia", "ellipsoid"): Sectional,
    ("rotational_inertia", "bounded"): Sectional,
    ("hull_film_model", "retained"): RetainedWater,
    ("rotor_transition_model", "coupled"): evaluate,
    ("blade_film_inertia", True): BladeFilm,
    ("blade_film_torque", True): BladeFilm,
    ("near_water_model", "bai025"): NearWaterTable,
    ("near_water_model", "bai056"): NearWaterTable,
    ("water_rate", "background"): sample,
}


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
        ("allocation", models["allocation"]),
    ]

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
        if scenario["contact_model"] == "hub_curve":
            transition = scenario["transition"]
            if scenario["crossing"] == "exit" or models["direction"] == "local":
                result.append(("transition.depth_law", transition["depth_law"]))
            if scenario["crossing"] == "entry" or models["direction"] == "local":
                result.append(("transition.entry_model", transition["entry_model"]))
            if transition["entry_model"] == "ventilation":
                for key in ("ventilation", "cavitation"):
                    if transition[key] != "off":
                        result.append((f"transition.{key}", transition[key]))
    dry = trim == "air_symmetric" and models["static_map"] in ("tabulated","bemt_residual_v1") and not any(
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
        if not dry and scenario["crossing"] == "hover":
            raise ValueError("fixed-duty stepping requires a dry-air or crossing model")
        skipped = {"reference_mode", "control_mode", "observation_mode", "allocation",
                   "recording.level", "recording.plots", "horizontal_position_hold"}
        if not dry:
            skipped.remove("reference_mode")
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
    reference: HoverReference | SmoothReference | None
    body_solver: Implementation
    pulse_load: Callable[[float], LoadTerms]
    wet_step: StillWaterBindings | None = None
    heave: bool = False
    wet_detection_alpha: float = 0.0
    model_digest: str | None = None
    priority: Callable | None = None
    priority_command: PriorityCommandMap | None = None
    sensor: LimitedSensor | ClockSensor | None = None
    source_snapshot_json: str = "{}"
    controller_map: PropellerMap | None = None
    load_estimator: RotorLoadEstimator | None = None
    controller_powertrain: SharedBus | None = None
    control: BoundController | None = None
    legacy_policy: Implementation | None = None
    physical_digest: str | None = None
    physical_options_json: str = "{}"
    legacy_variant: str | None = None

    def manifest(self) -> dict:
        result = self._config.snapshot()
        result["experiment_name"] = self.experiment_name
        if self.legacy_variant is not None:
            result["historical_control_variant"] = self.legacy_variant
        if self.control is not None or self.pid is not None or self.priority is not None:
            result["control_clock"] = {"period_s": self.clock.control_period_s,
                                       "stride": self.clock.control_stride}
        result["active_capabilities"] = dict(self.implementations.keys())
        result.update(json.loads(self.source_snapshot_json))
        if self.wet_step is not None:
            water = self.wet_step.water
            result["model_version"] = "still_water_v1" if water is None else "wave_crossing_v1"
            if water is not None:
                result["background_wave"] = water.spectrum_snapshot()
                result["wake_clock"] = {"stride": self.clock.wake_stride, "period_s": self.clock.wake_stride * self.clock.dt_s,
                                        "selection": ("inactive" if water.grid is None else
                                                      "explicit_period" if "wake_period_s" in result["scenario"]["model_versions"]
                                                      else "per_step_pickup_convergence_reference"),
                                        "active": water.grid is not None,
                                        "sampling": "causal_world_linear_extrapolation_v1",
                                        "rate": "bilinear_committed_rate_plus_path_slope", "particle_flow": "background"}
                result["clearance_rate"] = {
                    "rotors": "background_analytic" if water.background_rate else "local_continuous",
                    "retained_water": "local_sample_difference" if water.background_rate else "local_continuous",
                }
            result["model_digest"] = self.model_digest
        result["controller_id"] = ("load_aware" if self.priority is not None else
                                   "pid" if self.pid is not None else "fixed_duty")
        if self.wet_step is not None:
            result["contact_model"] = self.configuration["scenario"]["contact_model"]
        result["observations"] = {
            "body_and_shaft": "ideal_committed_state" if self.sensor is None else "simulated_timestamped_sensor",
            "medium": "filtered_detection_surface_hub_clearance" if self.sensor is None else "filtered_simulated_wet_switch",
            "command_weights": ("not_applicable" if self.priority is None and self.pid is None
                                else "air" if self.wet_step is None else "pure_medium_by_detection"),
            "control_hydrostatics": "calm_estimate" if self.priority is not None or self.sensor is not None
                else "current_distributed_buoyancy",
        }
        if self.sensor is not None:
            result["observations"]["sensor_timing"] = self.sensor.settings(self.clock.dt_s)
        if self.load_estimator is not None:
            result["observations"]["command_weights"] = {
                "policy": "load_aware",
                "nominal_prior": "disk", "nominal_grid": list(DEFAULT_DISK_RESOLUTION),
                "weight_filter_s": self.load_estimator.tau_s,
                "inputs": "observed_pose_and_shaft_speed_past_duty",
            }
        if self.control is not None:
            result["controller_id"] = self.control.mode
            result["control_protocol"] = "research_v1"
            result["control_identity"] = {
                "physical_and_control_sha256": self.model_digest,
                "command_sources": {str(code): name for name, code in COMMAND_SOURCE.items()},
                "controller_version": self.control.registration.version,
                "state_version": self.control.registration.state_version,
                "nominal_sha256": self.control.nominal.sha256,
                "tuning": self.control.tuning_snapshot(),
                "parameters": self.control.parameters_snapshot(),
                "rotor_ids": list(self.control.nominal.rotor_ids),
                "observation_channels": ["body", "shaft", "switch"],
                "initial_command": "plant_trim",
            }
            result["observations"]["command_weights"] = "controller_policy"
        if self.control is not None:
            result["execution_controller"] = {
                **result["control_identity"], "mode": self.control.mode, "protocol": "research_v1",
            }
        else:
            nominal_payload = {
                "propulsion": result["propulsion_sides"]["controller"],
                "controller": result["controller"], "vehicle": result["vehicle"],
                "control": result["scenario"]["control"],
            }
            result["execution_controller"] = {
                "mode": result["controller_id"], "protocol": "historical",
                "controller_version": 1, "state_version": 1 if self.legacy_policy is not None else None,
                "nominal_sha256": sha256(json.dumps(nominal_payload, sort_keys=True).encode()).hexdigest(),
                "variant": self.legacy_variant, "rotor_ids": list(self.geometry.rotor_ids),
            }
        return result


def prepare_scenario(resources, scenario_id, cli_options, overrides, *, plant_trial=None, **options) -> PreparedModel:
    """Resolve and bind a named scenario against the same resource snapshot."""
    config = ScenarioResolver(resources).resolve(scenario_id, cli_options, overrides)
    return prepare(config, resources, plant_trial=plant_trial, **options)


def _validate_resource_root(config, resources):
    if resources == "" or Path(resources).resolve() != config.resource_root:
        raise ValueError("resource root must match the root used to resolve the scenario")


def _load_nominal_map(config, snapshot):
    kind = snapshot["effective_models"]["static_map"]
    loader = load_rebuilt if kind == "bemt_residual_v1" else load_reference_calibration
    try:
        return loader(config.resource_root, snapshot["propulsion"]["propeller"], snapshot["environment"])
    except ValueError as error:
        raise ValueError(f"scenario {snapshot['scenario_id']!r}: {error}") from error


def prepare_control(config: ResolvedConfig, resources: str | Path) -> BoundController:
    """Assemble the C02 research controller without constructing a physical object."""
    _validate_resource_root(config, resources)
    snapshot = config.snapshot()
    if snapshot["effective_models"]["static_map"] not in {"tabulated", "bemt_residual_v1"}:
        raise ValueError("research controller requires a reversible static table")
    propeller_map, _ = _load_nominal_map(config, snapshot)
    control, _ = _bind_research(snapshot, propeller_map)
    return control


def _bind_research(snapshot, propeller_map):
    scenario = snapshot["scenario"]
    if scenario.get("control_protocol") != "research_v1":
        raise ValueError("independent controller assembly requires research_v1")
    if scenario["observation_mode"] != "limited":
        raise ValueError("research_v1 requires limited observations")
    params = scenario.get("controller_params", {})
    mode = scenario["control_mode"]
    version = scenario.get("controller_version")
    registration = research_registration(mode, version, params)
    if snapshot["effective_models"]["static_map"] not in {"tabulated", "bemt_residual_v1"}:
        raise ValueError("research controller requires a reversible static table")
    timing = scenario["timing"]
    dt = timing["dt_s"]
    FixedClock.from_periods(dt, timing["duration_s"], dt, timing.get("control_period_s"))
    tuning = policy_tuning(snapshot)
    sensor_options = dict(scenario.get("limited_sensor", {}))
    deadline = registration.shaft_deadline_s if tuning["wet_policy"] else None
    if deadline is not None:
        sensor_options.setdefault("max_age_s", deadline)
    limited = LimitedSensor(**sensor_options)
    sensor = limited.settings(dt)
    if deadline is not None:
        age_bound = dt * (ceil(sensor["delay_s"] / dt - 1e-12)
                          + ceil(sensor["period_s"] / dt - 1e-12) - 1)
        if max(sensor["max_age_s"], age_bound) > deadline + 1e-12:
            raise ValueError(f"limited_sensor timing exceeds {mode} shaft validity deadline {deadline:g} s")
    nominal = freeze_nominal(snapshot, propeller_map)
    return bind_control_snapshot(mode, nominal, tuning, parameters=params, version=version), limited


def prepare(
    config: ResolvedConfig, resources: str | Path, *,
    implementations: Mapping[Capability, Implementation] | None = None,
    experiment_name: str | None = None,
    fixed_duty: bool = False,
    plant_trial: dict | None = None,
    plant_interpolation: str | None = None,
    controller_interpolation: str | None = None,
    disk_weighting: str = "model",
    disk_resolution: tuple[int, int] = DEFAULT_DISK_RESOLUTION,
    directional_memory: DirectionalMemory | None = None,
    shallow_channels: tuple[dict, dict] | None = None,
) -> PreparedModel:
    """Bind stateless implementations to constants. Each run owns its mutable state."""
    _validate_resource_root(config, resources)
    snapshot = config.snapshot()
    scenario_id = snapshot["scenario_id"]
    if experiment_name is not None and (
        not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_name) or experiment_name == scenario_id
    ):
        raise ValueError("experiment_name must be a safe ID distinct from scenario_id")
    scenario = snapshot["scenario"]
    research = not fixed_duty and scenario.get("control_protocol") == "research_v1"
    if research and scenario["motion_mode"] != "free":
        raise ValueError("research_v1 requires free motion; use the prescribed or fixed-duty entry point")
    wet = scenario["crossing"] != "hover" or scenario["near_water_model"] != "off"
    if shallow_channels is not None and (not wet or scenario["contact_model"] != "disk_shallow"):
        raise ValueError("shallow channel overrides require a wet disk_shallow model")
    registry = dict(_IMPLEMENTATIONS)
    if wet:
        registry.update(_STILL_IMPLEMENTATIONS)
        contact = _contact_model(scenario["contact_model"])
        if scenario["contact_model"] == "hub_curve":
            registry[("transition.entry_model", "density_curve")] = contact.density_target
    if implementations is not None:
        bound_wet = _STILL_IMPLEMENTATIONS.keys() - {
            ("motion_mode", "heave"), ("trim", "symmetric"), ("control_mode", "pid"),
            ("reference_mode", "smooth"), ("allocation", "bus_checked"),
        }
        if wet and bound_wet.intersection(implementations):
            raise ValueError("the still-water physical capabilities use the built-in bindings")
        registry.update(implementations)
    required = _requested(snapshot, fixed_duty=fixed_duty)
    if research:
        mode = scenario["control_mode"]
        registry[("control_mode", mode)] = RESEARCH_CONTROLLERS[mode].factory
    missing = tuple(key for key in required if not callable(registry.get(key)))
    if missing:
        raise MissingCapabilities(scenario_id, missing)
    timing = scenario["timing"]
    wake_period = snapshot["effective_models"]["wake_period_s"]
    if scenario["wake_model"] == "dynamic" and "wake_period_s" not in scenario["model_versions"]:
        # The prescribed pickup fixture exceeds the peak tolerance at coarser periods.
        wake_period = timing["dt_s"]
    clock = FixedClock.from_periods(timing["dt_s"], timing["duration_s"], wake_period,
                                    timing.get("control_period_s"))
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
    propeller_map = table_source = None
    static_capability = ("static_map", snapshot["effective_models"]["static_map"])
    if registry[static_capability] is PropellerMap.lookup:
        propeller_map, table_source = _load_nominal_map(config, snapshot)
    loaded_plant_map = propeller_map
    if controller_interpolation is not None:
        if propeller_map is None:
            raise ValueError("controller interpolation requires a static table")
        propeller_map = replace(propeller_map, table=replace(propeller_map.table, interpolation=controller_interpolation))
    air_trim = ("trim", "air_symmetric")
    if air_trim in required and registry[air_trim] is trim_air and propeller_map is None:
        raise ValueError(f"scenario {scenario_id!r}: air trim requires a prepared reversible static propeller map")
    propulsion = snapshot["propulsion"]
    try:
        motor = MotorParams(**propulsion["motor"]["params"])
        battery = BatteryParams(**propulsion["battery"]["params"])
        powertrain = SharedBus(geometry.rotor_ids, (motor,) * len(geometry.rotor_ids), battery)
        controller_powertrain = powertrain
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
    if body_solver is _IMPLEMENTATIONS.get(motion, _STILL_IMPLEMENTATIONS.get(motion)):
        body_solver = partial(registry[("rigid_body", "numpy")], mode=scenario["motion_mode"])
    air_step = None
    pid = None
    reference = None
    mode = dict(required)["control_mode"]
    priority = priority_command = None
    sensor = None
    control = None
    if research:
        if propeller_map is None:
            raise ValueError("research controller requires a reversible static map")
        control, sensor = _bind_research(snapshot, propeller_map)
    elif not fixed_duty and scenario["observation_mode"] == "limited":
        settings = dict(scenario.get("limited_sensor", {}))
        if mode == "load_aware":
            settings.setdefault("max_age_s", .008)
        sensor = LimitedSensor(**settings)
    if not research and mode in ("pid", "air_pid", "load_aware") and (
        propeller_map is not None or registry[("control_mode", mode)] is _IMPLEMENTATIONS[("control_mode", mode)]
    ):
        if propeller_map is None:
            raise ValueError(f"scenario {scenario_id!r}: control requires a reversible static map")
        table = propeller_map.table
        def inverse(thrust):
            result = controller_map.rpm_for_thrust(thrust, "air", strict=True)
            return result.rpm, result.Q_Nm
        electrical = AirCommandMap(
            inverse, float(table.thrust_N[0, -1]), powertrain.ke_kt,
            powertrain.winding_resistance_ohm, powertrain.no_load_current_A,
            powertrain.current_limit_A, powertrain.esc_gain, battery.open_circuit_voltage_V,
            battery.battery_resistance_ohm, loaded_feedforward=scenario["crossing"] == "hover",
        )
        gains, attitude = scenario["control"], snapshot["controller"]
        vertical = (gains["kp_per_s2"], gains["kd_per_s"], gains["ki_per_s3"])
        hold = scenario["horizontal_position_hold"]
        if mode in ("pid", "air_pid"):
            position = scenario["position_control"]
            mixer = registry[("allocation", "air_pid_bounded")] if mode == "air_pid" else x_pid_mixer
            controller = AirPID(
                dry_body.mass_kg, dry_body.gravity_mps2, dry_body.inertia_B, vertical, gains["integral_limit_m_s"],
                constant_array(attitude["attitude_kp"]), constant_array(attitude["attitude_kd"]),
                (position["kp_per_s2"], position["kd_per_s"]) if hold else None,
                position["tilt_limit_rad"], mixer(geometry, shaft_layout), electrical,
            )
            pid = partial(registry[("control_mode", mode)], controller)
        else:
            law = AttitudePriority(
                dry_body.mass_kg, dry_body.gravity_mps2, dry_body.inertia_B, vertical, gains["integral_limit_m_s"],
                tuple(attitude["priority_xy_pid"]), attitude["priority_xy_integral_limit_m_s"],
                attitude["priority_tilt_rad"], tuple(attitude["priority_attitude_kp"]),
                tuple(attitude["priority_attitude_kd"]), attitude["recovery_enter_rad"],
                attitude["recovery_exit_rad"], attitude["recovery_exit_rate_radps"],
                attitude["engage_s"], hold,
            )
            priority = partial(registry[("control_mode", mode)], law)
            allocator = registry[("allocation", "bus_checked")](geometry, shaft_layout)
            priority_command = PriorityCommandMap(table.rpm_grid, table.thrust_N, table.torque_Nm,
                                                 electrical, allocator, attitude["speed_feedback"], scenario["crossing"] == "hover",
                                                 table.coordinate, table.speed)
    if wet or control is not None or pid is not None or priority is not None:
        trajectory = scenario["reference"]
        ref_kind = dict(required)["reference_mode"]
        yaw = scenario["yaw_reference_rad"]
        factory = registry[("reference_mode", ref_kind)]
        endpoints = (trajectory["initial_z_m"], trajectory["target_z_m"], trajectory["reference_start_s"],
                     trajectory["reference_duration_s"], yaw)
        if ref_kind == "hover_constant":
            reference = factory(trajectory["target_z_m"], yaw)
        elif ref_kind == "smooth":
            reference = factory(*endpoints)
        else:
            xy, delta = (0., 0.), (0., 0.)
            if ref_kind == "inclined":
                xy = tuple(scenario["initial_position_xy_m"])
                distance = abs(endpoints[1] - endpoints[0]) * tan(trajectory["inclination_rad"])
                angle = trajectory["trajectory_heading_rad"]
                delta = (distance * cos(angle), distance * sin(angle))
            reference = factory(*endpoints, xy, delta, ref_kind == "step")
    controller_map = propeller_map
    propeller_map = loaded_plant_map
    nominal = parameters(controller_map, powertrain)
    trial_record = None
    if plant_trial is not None:
        propeller_map, powertrain, table_source, trial_record = apply_trial(
            plant_trial, propeller_map, powertrain, table_source)
        trial_record["id"] = f"{scenario_id}.{trial_record['factor']}.{float(trial_record['multiplier']).hex()}"
    if plant_interpolation is not None:
        if propeller_map is None:
            raise ValueError("plant interpolation requires a static table")
        propeller_map = replace(propeller_map, table=replace(propeller_map.table, interpolation=plant_interpolation))
    if fixed_duty or control is not None or pid is not None or priority is not None:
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
    prop_geometry = propulsion["propeller"]
    radius = prop_geometry["params"]["D"] / 2
    plant = parameters(propeller_map, powertrain)
    side_hashes = {name: sha256(json.dumps(params, sort_keys=True, allow_nan=False).encode()).hexdigest()
                   for name, params in (("controller", nominal), ("plant", plant))}
    sources = {
        "propulsion_sides": {"version": 1, "controller": nominal, "plant": plant, "sha256": side_hashes,
                             "trial": trial_record},
        "propeller_geometry": {"source_kind": "model_geometry", **prop_geometry,
                               "units": {"D": "m", "P": "m", "band_m": "m"}},
        "drive_source": {"source_kind": "nominal_assumption", "motor": propulsion["motor"],
                         "battery": propulsion["battery"], "esc_model": "duty_gain_and_current_clamp",
                         "object_current_limit_A": powertrain.current_limit_A.tolist(),
                         "units": {"kv_rpm_per_V": "rpm/V", "winding_resistance_ohm": "ohm",
                                   "no_load_current_A": "A", "shaft_inertia_kg_m2": "kg·m²",
                                   "esc_gain": "1", "current_limit_A": "A",
                                   "open_circuit_voltage_V": "V", "battery_resistance_ohm": "ohm"}},
        "exit_curve_source": {"source_kind": "external_curve", "active": False, "running_radius_m": radius},
        "near_water_source": {"source_kind": "external_curve", "active": False, "running_radius_m": radius},
    }
    if table_source is not None:
        sources["static_table"] = table_source
    if disk_weighting not in ("model", "area", "radial"):
        raise ValueError("unknown disk load weighting")
    if disk_weighting != "model" or disk_resolution != DEFAULT_DISK_RESOLUTION or directional_memory is not None:
        if not wet:
            raise ValueError("disk load options require a wet runtime")
        sources["disk_loads"] = {"weighting": disk_weighting, "resolution": disk_resolution,
                                 "memory": None if directional_memory is None else asdict(directional_memory)}
    still = None
    digest = None
    heave = scenario["motion_mode"] == "heave"
    if wet:
        if propeller_map is None:
            raise ValueError("still-water runtime requires a reversible static map")
        if heave and (
            not np.allclose(geometry.hub_arm_B[:, 2], geometry.hub_arm_B[0, 2])
            or not np.allclose(shaft_layout.axis_B, [0, 0, 1])
            or any(scenario[key] != 0 for key in ("initial_roll_rad", "initial_pitch_rad",
                                                   "pulse_roll_Nm", "pulse_pitch_Nm"))
            or (not fixed_duty and scenario["initial_yaw_rad"] != scenario["yaw_reference_rad"])
        ):
            raise ValueError("heave requires symmetric commands and level, equal-height vertical thrust axes")
        env = snapshot["environment"]
        hull = vehicle["hull"]
        transition = scenario["transition"]
        ventilation = None if transition["entry_model"] == "density_curve" else VentilationParams(
            env["atmospheric_pressure_Pa"], env["vapor_pressure_Pa"], transition["critical_cavitation"],
            transition["ventilation"], transition["cavitation"] != "off",
        )
        if scenario["contact_model"] == "hub_curve":
            curve, exit_source = load_exit_calibration(config.resource_root)
        else:
            if disk_weighting != "model" or directional_memory is not None:
                raise ValueError("disk_shallow owns its disk integration and memory")
            curve, exit_source = None, {"active": False}
        near, near_source = load_near_water_calibration(
            config.resource_root, scenario["near_water_model"], env["air_density_kg_m3"],
            calibration_id=scenario["near_water_calibration"],
        )
        sources["exit_curve_source"].update(exit_source)
        sources["near_water_source"].update(near_source)
        disk_grid = DiskGrid.build(shaft_layout.axis_B, propeller_map.params.D / 2, propeller_map.params.hubR,
                                   rings=disk_resolution[0], sectors=disk_resolution[1])
        if scenario["contact_model"] == "disk_shallow":
            user = scenario.get("shallow_recovery")
            configs = (user, user) if shallow_channels is None else shallow_channels
            if len(configs) != 2:
                raise ValueError("two shallow recovery channels are required")
            channels = tuple(contact.Recovery.from_config(item) for item in configs)
            contact = contact.DiskShallow.bind(channels, disk_grid.radius_m, propeller_map.params.band_m)
            sources["shallow_recovery"] = dict(
                version="disk_recovery_v1", channels=[asdict(channel) for channel in channels],
                grid=list(disk_resolution), memory_scale=0.)
        water = _water_models(snapshot, config.resource_root, displacement, geometry, propeller_map, near, disk_grid)
        if scenario["contact_model"] == "disk_shallow" and water is not None:
            sources["shallow_recovery"]["memory_scale"] = water.memory_scale
        still = StillWaterBindings(
            CentralHull(hull["displacement_m3"], hull["central_height_m"] / 2,
                        hull["water_drag_area_m2"] * scenario["hydro_drag_scale"],
                        hull["air_drag_area_m2"],
                        hull["added_mass_coefficient"] * scenario["added_mass_scale"],
                        hull["film_coefficient"], env["water_density_kg_m3"], env["air_density_kg_m3"]),
            contact, curve, disk_grid,
            transition["depth_law"], ventilation, scenario["hull_film_model"] == "empirical",
            water, sample if water is None else wave_evaluation, disk_weighting, directional_memory,
        )
        if still.water is not None and heave:
            raise ValueError("representative heave requires the symmetric static-water model")
        if implementations is None:
            curve = still.curve
            inputs = {"config": snapshot, "runtime": "still_water_v1", "fixed_duty": fixed_duty,
                      "static_map_sha256": propeller_map.source_sha256,
                      "exit_curve": None if curve is None else [curve.fr_train, curve.x.tolist(), curve.thrust_weight.tolist(),
                                     curve.torque_weight.tolist()]}
            if still.water is not None:
                inputs.update(runtime="wave_crossing_v1", background=still.water.spectrum_snapshot(), wake_stride=clock.wake_stride)
                if still.water.near is not None:
                    near = still.water.near
                    inputs["near_water"] = [near.height_ratio.tolist(), near.disk_loading.tolist(), near.gains.tolist()]
            if priority is not None or sensor is not None:
                inputs["control_runtime"] = "load_aware_disk_v1" if priority is not None else "pid_limited_v1"
            if "disk_loads" in sources:
                inputs["disk_loads"] = sources["disk_loads"]
            if plant != nominal or controller_interpolation is not None or plant_interpolation is not None:
                inputs.update(controller=nominal, plant=sources["propulsion_sides"]["plant"])
            if "shallow_recovery" in sources:
                inputs["shallow_recovery"] = sources["shallow_recovery"]
            digest = sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    physical_digest = None
    if implementations is None:
        physical_scenario = {key: value for key, value in scenario.items() if key not in {
            "control_mode", "control_protocol", "control", "controller_params", "controller_version",
            "limited_sensor", "observation_mode", "recording", "nominal_water_uncertainty_m",
        }}
        physical_scenario["timing"] = {key: value for key, value in scenario["timing"].items()
                                       if key != "control_period_s"}
        physical_inputs = {
            "version": 1, "scenario": physical_scenario, "vehicle": snapshot["vehicle"],
            "propulsion": snapshot["propulsion"], "environment": snapshot["environment"],
            "plant": plant, "static_map": None if propeller_map is None else propeller_map.source_sha256,
            "options": {key: sources[key] for key in ("disk_loads", "shallow_recovery") if key in sources},
            "curve": None if not wet or still.curve is None else [
                still.curve.fr_train, still.curve.x.tolist(),
                still.curve.thrust_weight.tolist(), still.curve.torque_weight.tolist(),
            ],
        }
        if wet and still.water is not None:
            water = still.water
            physical_inputs["waves"] = water.spectrum_snapshot()
            physical_inputs["wake_stride"] = clock.wake_stride
            if water.near is not None:
                near = water.near
                physical_inputs["near"] = [near.height_ratio.tolist(), near.disk_loading.tolist(), near.gains.tolist()]
        physical_digest = sha256(json.dumps(physical_inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if control is not None:
        identity = (digest or json.dumps(snapshot, sort_keys=True)) + control.nominal.sha256 + (physical_digest or "")
        identity += json.dumps({
            "sensor": sensor.settings(clock.dt_s), "controller_version": control.registration.version,
            "state_version": control.registration.state_version,
        }, sort_keys=True)
        digest = sha256(identity.encode()).hexdigest()
    estimator = None
    if priority is not None and wet:
        if sensor is None:
            raise ValueError("load_aware requires limited observations")
        estimator = _prepare_load_aware(controller_map, controller_powertrain, geometry, shaft_layout,
                                env["water_surface"]["mode"] != "still")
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
        still, heave, -expm1(-clock.dt_s / scenario["control"]["wet_detection_tau_s"]) if wet or sensor is not None else 0.0, digest, priority, priority_command, sensor,
        json.dumps(sources, allow_nan=False), controller_map, estimator, controller_powertrain, control,
        legacy_priority if priority is not None else legacy_pid if pid is not None else None, physical_digest,
        json.dumps({"plant_trial": plant_trial, "plant_interpolation": plant_interpolation,
                    "disk_weighting": disk_weighting, "disk_resolution": disk_resolution,
                    "directional_memory": None if directional_memory is None else asdict(directional_memory),
                    "shallow_channels": shallow_channels}, allow_nan=False),
    )


def _contact_model(name):
    """Resolve only the chosen implementation, once per preparation."""
    try:
        if name == "hub_curve":
            from amphisim.propeller import hub_curve
            return hub_curve
        if name == "disk_shallow":
            from amphisim.propeller import disk_shallow
            return disk_shallow
    except ImportError as exc:
        raise ValueError(f"contact_model {name!r} unavailable: {exc}") from exc
    raise ValueError(f"unknown contact_model {name!r}")


def _prepare_load_aware(prop, nominal, geometry, layout, waves):
    """Bind only nominal data. The physical disk and plant trial are deliberately absent."""
    radius = prop.params.D / 2
    grid = DiskGrid.build(layout.axis_B, radius, prop.params.hubR,
                          rings=DEFAULT_DISK_RESOLUTION[0], sectors=DEFAULT_DISK_RESOLUTION[1])

    return bind_load_estimator(prop, nominal, geometry, grid, radius if waves else 0.)


def _water_models(snapshot, root, displacement, geometry, prop, near, disk_grid):
    scenario, env, models = (snapshot[key] for key in ("scenario", "environment", "effective_models"))
    settings = env["water_surface"]
    mode, wake = settings["mode"], scenario["wake_model"]
    coupled = scenario["rotor_transition_model"] == "coupled"
    distributed = scenario["wave_load_model"] == "distributed"
    use_sectional = scenario["hull_hydro_model"] == "sectional"
    use_retained = scenario["hull_film_model"] == "retained"
    film = BladeFilm(scenario["blade_film_inertia"], scenario["blade_film_torque"],
                     scenario["blade_film_thickness_m"], scenario["blade_film_drain_time_s"],
                     scenario["blade_film_torque_gain"], prop.params.BAR)
    if (mode == "still" and not settings.get("height_m", 0.) and wake == "off" and not (coupled or distributed or use_sectional or use_retained
         or film.inertia or film.torque) and near is None and models["water_rate"] == "continuous"):
        return None
    gravity, density = env["gravity_mps2"], env["water_density_kg_m3"]
    provenance = {"mode": mode}
    if mode == "still":
        surface = StillWater(settings.get("height_m", 0))
    else:
        fixed = settings.get("components")
        if fixed is not None:
            components = Components.from_fixed({"depth_m": settings.get("depth_m"), **fixed})
            provenance.update(source="explicit", algorithm=fixed.get("algorithm"), seed=fixed.get("seed"),
                              input_layout=fixed.get("wavevector_layout", "nx2"))
        elif mode == "spectrum" and all(settings.get(key) == value for key, value in {
            "period_s": .8, "significant_height_m": .1, "depth_m": 1., "seed": 15,
            "direction_rad": np.deg2rad(35),
        }.items()):
            fixture = json.loads((root / "data/spectrum_48_seed15.json").read_text())
            components = Components.from_fixed(fixture)
            provenance.update(source="data/spectrum_48_seed15.json", algorithm=fixture["algorithm"], seed=fixture["seed"])
        else:
            args = {key: settings[key] for key in ("period_s", "amplitude_m", "phase_rad", "direction_rad",
                                                   "depth_m", "significant_height_m", "seed") if key in settings}
            components = generate(mode, gravity=gravity, wave_height_m=settings.get("height_m"), **args)
            provenance.update(source="generated", algorithm=f"{mode}_v1", seed=settings.get("seed"))
        provenance.update(depth_m=components.depth_m, **{key: getattr(components, key).tolist() for key in (
            "omega_radps", "amplitude_m", "phase_rad", "wavevector_radpm")})
        surface = LinearWaves(components, gravity)
    radius = prop.params.D / 2
    grid = (WakeGrid.build(radius, np.linalg.norm(geometry.hub_arm_B[:, :2], axis=1).max(), gravity)
            if wake == "dynamic" else None)
    hull = snapshot["vehicle"]["hull"]
    sectional = (Sectional.build(displacement, density, hull["water_drag_area_m2"], scenario["added_mass_scale"],
                                 scenario["hydro_drag_scale"], models["rotational_inertia"]) if use_sectional else None)
    retained = (RetainedWater.build(displacement.shape_B_m2, scenario["hull_film_thickness_m"],
                                    scenario["hull_film_drain_time_s"], density, gravity) if use_retained else None)
    blades = {2: .60, 3: .74, 4: .83}
    if coupled and wake != "off" and prop.params.B not in blades:
        raise ValueError("vortex coupling requires a calibration for the configured blade count")
    hub_count, disk_count = disk_grid.offset_B.shape[:2]
    disk_stop = hub_count * (1 + disk_count)
    batch_size = disk_stop + 1 + len(geometry.section_ids)
    indices = np.r_[0:hub_count, disk_stop:batch_size]
    indices.setflags(write=False)
    background_sample = (surface.sample if mode == "still" else
                         partial(surface.sample, geometry_only=slice(hub_count, disk_stop)))
    return WaterModels(surface, background_sample, disk_stop, indices, wake, grid, coupled, scenario["rotor_memory_scale"], blades.get(prop.params.B, 0.),
                       distributed, sectional, retained, film, near, json.dumps(provenance, allow_nan=False), models["water_rate"] == "background",
                       scenario.get("rotor_vortex", True))


def bind_clocks(model: PreparedModel, sensor: ClockSensor) -> PreparedModel:
    """Bind an experimental observation protocol without changing the plant."""
    if max(sensor.imu, sensor.rpm, sensor.switch) * model.clock.dt_s > 1:
        raise ValueError("unresolved sensor rate")
    if model.control is not None:
        dt = model.clock.dt_s
        deadline = model.control.registration.shaft_deadline_s
        shaft_age_bound = dt * (ceil(sensor.delay_s / dt - 1e-12)
                                + ceil(1 / (sensor.rpm * dt) - 1e-12) - 1)
        if (deadline is not None and model.wet_step is not None
                and shaft_age_bound > deadline + 1e-12):
            raise ValueError("asynchronous shaft timing exceeds controller validity deadline")
        binding_digest = sha256((model.model_digest + json.dumps(asdict(sensor), sort_keys=True)).encode()).hexdigest()
        return replace(model, sensor=sensor, model_digest=binding_digest)
    if model.load_estimator is None or model.wet_step is None or not model.model_digest:
        raise ValueError("requires a checkpointable limited crossing model")
    key = model.model_digest + json.dumps(asdict(sensor), sort_keys=True)
    return replace(model, sensor=sensor, model_digest=sha256(key.encode()).hexdigest(),
                   load_estimator=replace(model.load_estimator, max_age_s=sensor.max_age_s))



def prepare_replay_plant(model: PreparedModel) -> PreparedModel:
    """Reassemble the physical bindings for a historical held-command diagnostic."""
    options = json.loads(model.physical_options_json)
    options["disk_resolution"] = tuple(options["disk_resolution"])
    memory = options["directional_memory"]
    if memory is not None:
        options["directional_memory"] = DirectionalMemory(**memory)
    plant = prepare(model._config, model._config.resource_root, fixed_duty=True, **options)
    if model.physical_digest is None or plant.physical_digest != model.physical_digest:
        raise ValueError("held-command replay physical identity mismatch")
    return plant



def controller_signature(identity):
    """Compare controller resources and settings separately from the seed-specific object."""
    return {key: value for key, value in identity.items() if key != "physical_and_control_sha256"}


def runtime_source_digest():
    """Fingerprint the implementation independently of the current Git checkout."""
    package = Path(__file__).resolve().parents[1]
    digest = sha256()
    for source in sorted(package.rglob("*.py")):
        relative = source.relative_to(package)
        if relative.parts[0] != "validation":
            digest.update(relative.as_posix().encode() + b"\0")
            digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()
