"""Freeze the controller's nominal resources at assembly time."""

from dataclasses import dataclass
from hashlib import sha256
import json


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
                 ("displacement_m3", "arm_volume_fraction", "added_mass_coefficient", "segments")
                 if key in vehicle["hull"]},
        "gravity_mps2": environment["gravity_mps2"],
        "water_density_kg_m3": environment["water_density_kg_m3"],
        "still_water_level_m": 0.,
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
