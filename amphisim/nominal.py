"""Freeze the controller's nominal resources at assembly time."""

from dataclasses import dataclass, replace
from hashlib import sha256
from math import expm1
import json
from types import MappingProxyType

import numpy as np

from amphisim.control.allocation import PriorityAllocation, x_pid_mixer
from amphisim.control.attitude_priority import AttitudePriority
from amphisim.control.command import AirCommandMap, PriorityCommandMap
from amphisim.control.controller import AirPID
from amphisim.control.load_aware import RotorLoadEstimator
from amphisim.control.registry import BoundController, research_registration
from amphisim.core.types import constant_array
from amphisim.hydrodynamics.buoyancy import immerse
from amphisim.motor import BatteryParams, MotorParams, SharedBus, solve_shared_bus
from amphisim.propeller.disk import DiskGrid
from amphisim.propeller.model import PropellerMap, PropellerParams
from amphisim.propeller.static_map import StaticTable
from amphisim.vehicle.definition import DryBody, Geometry, ShaftLayout
from amphisim.vehicle.geometry import DisplacementGeometry, kinematics


@dataclass(frozen=True, slots=True)
class NominalSnapshot:
    rotor_ids: tuple[str, ...]
    _payload_json: str

    @property
    def sha256(self) -> str:
        return sha256(self._payload_json.encode("utf-8")).hexdigest()

    def export(self) -> dict:
        return json.loads(self._payload_json)


def freeze_nominal(resolved, propeller_map):
    vehicle = resolved["vehicle"]
    rotors = vehicle["rotors"]
    order = tuple(rotor["id"] for rotor in rotors)
    if len(order) != 4 or len(set(order)) != 4 or any(not rotor for rotor in order):
        raise ValueError("nominal rotor order requires four distinct IDs")
    environment = resolved["environment"]
    propulsion = resolved["propulsion"]
    timing = resolved["scenario"]["timing"]
    table = propeller_map.table
    payload = {
        "version": 1,
        "rotors": [{key: rotor[key] for key in ("id", "position_mount_m", "thrust_axis_body", "spin")}
                   for rotor in rotors],
        "mass_properties": vehicle["mass_properties"],
        "hull": {key: vehicle["hull"][key] for key in
                 ("displacement_m3", "arm_volume_fraction", "added_mass_coefficient",
                  "central_height_m", "segments")
                 if key in vehicle["hull"]},
        "gravity_mps2": environment["gravity_mps2"],
        "air_density_kg_m3": environment["air_density_kg_m3"],
        "water_density_kg_m3": environment["water_density_kg_m3"],
        "still_water_level_m": 0.,
        "water_uncertainty_m": resolved["scenario"].get(
            "nominal_water_uncertainty_m", propeller_map.params.D / 2),
        "estimator_disk": [4, 12],
        "motor": propulsion["motor"]["params"],
        "battery": propulsion["battery"]["params"],
        "propeller": propulsion["propeller"]["params"],
        "table": dict(source_sha256=propeller_map.source_sha256,
                      interpolation=table.interpolation, rpm=table.rpm_grid.tolist(),
                      thrust_N=table.thrust_N.tolist(), torque_Nm=table.torque_Nm.tolist()),
        "dt_s": timing["dt_s"],
        "control_period_s": timing.get("control_period_s", timing["dt_s"]),
        "wet_detection_tau_s": resolved["scenario"]["control"]["wet_detection_tau_s"],
    }
    return NominalSnapshot(order, json.dumps(payload, sort_keys=True, allow_nan=False,
                                             separators=(",", ":")))


@dataclass(frozen=True, slots=True)
class NominalServices:
    propeller: PropellerMap
    powertrain: SharedBus
    geometry: Geometry
    shafts: ShaftLayout
    disk: DiskGrid
    displacement: DisplacementGeometry
    gravity_mps2: float
    water_density_kg_m3: float
    datum_m: float
    central_height_m: float
    added_mass_coefficient: float
    water_uncertainty_m: float

    def hydrostatics(self, body):
        points = kinematics(self.geometry, body)
        count = len(self.displacement.section_ids)
        wet = immerse(self.displacement, points.R_WB, points.centers_W,
                      np.full(count, self.datum_m), np.zeros((count, 2)))
        u = np.clip(-2 * (body.position_W[2] - self.datum_m) / self.central_height_m, -1., 1.)
        central_fraction = (1 + u)**2 * (2 - u) / 4
        added = (self.added_mass_coefficient * self.water_density_kg_m3
                 * self.displacement.volume_m3.sum() * central_fraction)
        return float(wet.volume_m3.sum() * self.water_density_kg_m3 * self.gravity_mps2), float(added)


def build_nominal(data: dict) -> NominalServices:
    """Recreate nominal calculations from exported values, without scenario resources."""
    if data["version"] != 1:
        raise ValueError("unsupported nominal snapshot version")
    rotors = data["rotors"]
    ids = tuple(rotor["id"] for rotor in rotors)
    hull = data["hull"]
    sections = hull.get("segments")
    geometry = Geometry.from_mounts(
        ids, [rotor["position_mount_m"] for rotor in rotors],
        data["mass_properties"]["center_of_mass_mount_m"],
        sections=None if sections is None else tuple(
            (segment["id"], segment["center_mount_m"]) for segment in sections
        ),
    )
    if sections is None:
        displacement = DisplacementGeometry.reference(
            geometry, hull["displacement_m3"], hull["arm_volume_fraction"])
    else:
        displacement = DisplacementGeometry.explicit(
            geometry, [section["semi_axes_m"] for section in sections],
            [section["orientation_wxyz"] for section in sections])
    shafts = ShaftLayout(ids, [rotor["thrust_axis_body"] for rotor in rotors],
                         [rotor["spin"] for rotor in rotors])
    grid = data["table"]
    params = PropellerParams(**data["propeller"])
    propeller = PropellerMap(
        params, StaticTable(grid["rpm"], grid["thrust_N"], grid["torque_Nm"], grid["interpolation"]),
        data["air_density_kg_m3"], data["water_density_kg_m3"], grid["source_sha256"],
    )
    powertrain = SharedBus(ids, (MotorParams(**data["motor"]),) * 4, BatteryParams(**data["battery"]))
    rings, sectors = data["estimator_disk"]
    disk = DiskGrid.build(shafts.axis_B, params.D / 2, params.hubR, rings=rings, sectors=sectors)
    return NominalServices(
        propeller, powertrain, geometry, shafts, disk, displacement, data["gravity_mps2"],
        data["water_density_kg_m3"], data["still_water_level_m"], hull["central_height_m"],
        hull["added_mass_coefficient"], data["water_uncertainty_m"],
    )


def bind_load_estimator(propeller, bus, geometry, disk, uncertainty):
    """Bind the same numerical estimator using nominal-only values."""
    def drive_solver(supply):
        def solve_drive(duty, speed):
            solved = solve_shared_bus(duty, speed, supply)
            return solved.drive_Nm, solved.current_limited
        return solve_drive

    buses = [bus]
    for scale in (.9, 1.1):
        motors = tuple(replace(motor, esc_gain=min(1., motor.esc_gain * scale))
                       for motor in bus.motor_params)
        battery = replace(bus.battery, open_circuit_voltage_V=bus.battery.open_circuit_voltage_V * scale)
        buses.append(SharedBus(bus.rotor_ids, motors, battery))

    def torque(speed):
        rpm = speed * 30 / np.pi
        return propeller.lookup(rpm, "air").Q_Nm, propeller.lookup(rpm, "water").Q_Nm

    return RotorLoadEstimator(geometry.hub_arm_B, disk.offset_B, propeller.params.D / 2,
                              propeller.params.band_m, bus.shaft_inertia_kg_m2,
                              torque, tuple(map(drive_solver, buses)),
                              water_uncertainty_m=uncertainty)


def policy_tuning(resolved):
    """Export only algorithm tuning and control-side operating assumptions."""
    scenario = resolved["scenario"]
    return {
        "version": 1,
        "hover": scenario["crossing"] == "hover",
        "wet_policy": scenario["crossing"] != "hover" or scenario["near_water_model"] != "off",
        "horizontal_position_hold": scenario["horizontal_position_hold"],
        "height": {name: scenario["control"][name] for name in
                   ("kp_per_s2", "kd_per_s", "ki_per_s3", "integral_limit_m_s")},
        "position": scenario["position_control"],
        "attitude": resolved["controller"],
    }


@dataclass(frozen=True, slots=True)
class PolicySetup:
    nominal: NominalServices
    dry: DryBody
    hover: bool
    wet_policy: bool
    hold: bool
    vertical: tuple
    integral_limit: float
    wet_alpha: float
    xy: MappingProxyType
    attitude: MappingProxyType

    def _electrical(self):
        prop = self.nominal.propeller
        bus = self.nominal.powertrain

        def inverse(thrust):
            result = prop.rpm_for_thrust(thrust, "air", strict=True)
            return result.rpm, result.Q_Nm

        return AirCommandMap(
            inverse, float(prop.table.thrust_N[0, -1]), bus.ke_kt, bus.winding_resistance_ohm,
            bus.no_load_current_A, bus.current_limit_A, bus.esc_gain,
            bus.battery.open_circuit_voltage_V, bus.battery.battery_resistance_ohm,
            loaded_feedforward=self.hover,
        )

    def pid_arguments(self):
        nominal, dry, attitude, xy = self.nominal, self.dry, self.attitude, self.xy
        law = AirPID(
            dry.mass_kg, dry.gravity_mps2, dry.inertia_B, self.vertical, self.integral_limit,
            constant_array(attitude["attitude_kp"]), constant_array(attitude["attitude_kd"]),
            (xy["kp_per_s2"], xy["kd_per_s"]) if self.hold else None,
            xy["tilt_limit_rad"], x_pid_mixer(nominal.geometry, nominal.shafts), self._electrical(),
        )
        table = nominal.propeller.table
        return dict(law=law, wet_alpha=self.wet_alpha,
                    hydrostatics=nominal.hydrostatics if self.wet_policy else None,
                    inverse=table.inverse if self.wet_policy else None,
                    maximum=table.thrust_limit if self.wet_policy else None)

    def load_aware_arguments(self):
        nominal, dry, attitude = self.nominal, self.dry, self.attitude
        law = AttitudePriority(
            dry.mass_kg, dry.gravity_mps2, dry.inertia_B, self.vertical, self.integral_limit,
            tuple(attitude["priority_xy_pid"]), attitude["priority_xy_integral_limit_m_s"],
            attitude["priority_tilt_rad"], tuple(attitude["priority_attitude_kp"]),
            tuple(attitude["priority_attitude_kd"]), attitude["recovery_enter_rad"],
            attitude["recovery_exit_rad"], attitude["recovery_exit_rate_radps"],
            attitude["engage_s"], self.hold,
        )
        table = nominal.propeller.table
        command_map = PriorityCommandMap(
            table.rpm_grid, table.thrust_N, table.torque_Nm, self._electrical(),
            PriorityAllocation.from_geometry(nominal.geometry, nominal.shafts),
            attitude["speed_feedback"], self.hover, table.coordinate, table.speed,
        )
        estimator = None if not self.wet_policy else bind_load_estimator(
            nominal.propeller, nominal.powertrain, nominal.geometry, nominal.disk, nominal.water_uncertainty_m,
        )
        return dict(law=law, command_map=command_map, estimator=estimator,
                    hydrostatics=nominal.hydrostatics if self.wet_policy else None)


def bind_control_snapshot(mode, snapshot, tuning, *, parameters=None, version=None):
    """Construct a controller from its nominal resources and explicit tuning only."""
    params = {} if parameters is None else parameters
    registration = research_registration(mode, version, params)
    if tuning["version"] != 1:
        raise ValueError("unsupported controller tuning version")
    settings_json = json.dumps(tuning, sort_keys=True, allow_nan=False, separators=(",", ":"))
    parameters_json = json.dumps(params, sort_keys=True, allow_nan=False, separators=(",", ":"))
    data = snapshot.export()
    nominal = build_nominal(data)
    mass = data["mass_properties"]
    dry = DryBody(mass["dry_mass_kg"], mass["inertia_com_kg_m2"], nominal.gravity_mps2,
                  float(np.max(np.linalg.norm(nominal.geometry.hub_arm_B, axis=1))))
    gains = tuning["height"]
    setup = PolicySetup(
        nominal, dry, tuning["hover"], tuning["wet_policy"], tuning["horizontal_position_hold"],
        (gains["kp_per_s2"], gains["kd_per_s"], gains["ki_per_s3"]), gains["integral_limit_m_s"],
        -expm1(-data["dt_s"] / data["wet_detection_tau_s"]), MappingProxyType(dict(tuning["position"])),
        MappingProxyType({key: tuple(value) if isinstance(value, (tuple, list)) else value
                          for key, value in tuning["attitude"].items()}),
    )
    algorithm = registration.factory(setup, json.loads(parameters_json))
    return BoundController(mode, snapshot, registration, algorithm, settings_json, parameters_json)
