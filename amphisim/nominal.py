"""Freeze the controller's nominal resources at assembly time."""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from amphisim.hydrodynamics.buoyancy import immerse
from amphisim.motor import BatteryParams, MotorParams, SharedBus
from amphisim.propeller.disk import DiskGrid
from amphisim.propeller.model import PropellerMap, PropellerParams
from amphisim.propeller.static_map import StaticTable
from amphisim.vehicle.definition import Geometry, ShaftLayout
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
