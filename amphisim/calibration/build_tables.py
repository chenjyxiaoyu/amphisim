"""Load supplied fixed reference tables during model preparation."""

from hashlib import sha256
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from amphisim.propeller import PropellerMap, PropellerParams
from amphisim.propeller.static_map import StaticTable

REFERENCE_TABLE_ID = "static_reference_v1"
_REFERENCE_PARAMS = PropellerParams(0.1778, 0.1143, 2, 0.107, 0.15, 0.76, 0.005)
_REFERENCE_FLUIDS = {
    "air_density_kg_m3": 1.225,
    "water_density_kg_m3": 998.0,
    "air_viscosity_Pas": 1.81e-5,
    "water_viscosity_Pas": 1.002e-3,
}


def load_reference_map(project_root: Path, propeller: dict, environment: dict) -> PropellerMap:
    """Check the fixed table against the resolved propeller and fluid inputs."""
    params = PropellerParams(**propeller["params"])
    if propeller["id"] != "prop_7x45" or replace(params, band_m=_REFERENCE_PARAMS.band_m) != _REFERENCE_PARAMS:
        raise ValueError(f"{REFERENCE_TABLE_ID} requires the reference prop_7x45 parameters")
    for field, expected in _REFERENCE_FLUIDS.items():
        if environment[field] != expected:
            raise ValueError(f"{REFERENCE_TABLE_ID} requires {field}={expected}")

    root = project_root.resolve()
    relative = f"configs/calibrations/{REFERENCE_TABLE_ID}.json"
    path = (root / relative).resolve()
    if not path.is_relative_to(root / "configs"):
        raise ValueError(f"table resource escapes configs: {relative}")
    try:
        content = path.read_bytes()
        data = json.loads(content)
        table = StaticTable(
            np.asarray(data["rpm_grid"], dtype=np.float64),
            np.asarray([data["thrust_air_N"], data["thrust_water_N"]], dtype=np.float64),
            np.asarray([data["torque_air_Nm"], data["torque_water_Nm"]], dtype=np.float64),
        )
        if not np.array_equal(table.rpm_grid, np.arange(0.0, 40001.0, 100.0)):
            raise ValueError("expected reference grid 0–40000 rpm in increments of 100 rpm")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"invalid static map {relative}: {error}") from error
    return PropellerMap(params, table, environment["air_density_kg_m3"],
                        environment["water_density_kg_m3"], sha256(content).hexdigest())


def load_exit_curve(project_root: Path):
    """Read the fixed unloading calibration outside the numerical loop."""
    from amphisim.propeller.exit import ExitCurve

    root = project_root.resolve()
    name = "configs/calibrations/exit_reference_v1.json"
    path = (root / name).resolve()
    if not path.is_relative_to(root / "configs"):
        raise ValueError(f"table resource escapes configs: {name}")
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
        return ExitCurve(values["fr"], values["x"], values["wT"], values["wQ"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid exit curve {name}: {error}") from error


def load_near_water(project_root: Path, mode: str, air_density: float = 1.225, *,
                    calibration_id: str = "near_water_bai_v1"):
    """Read Bai coefficients only for an enabled, supported profile."""
    from amphisim.propeller.near_water import NearWaterTable

    if mode == "off":
        return None
    if mode not in {"bai025", "bai056"}:
        raise ValueError("unknown near-water profile")
    root = project_root.resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", calibration_id):
        raise ValueError("expected a safe near-water calibration ID")
    name = f"configs/calibrations/{calibration_id}.json"
    path = (root / name).resolve()
    if not path.is_relative_to(root / "configs"):
        raise ValueError(f"table resource escapes configs: {name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        row = data["profiles"][mode]
        return NearWaterTable.from_coefficients(data["height_over_radius"], row["rpm"], row["radius_m"],
                                               row["thrust_coefficient"], row["torque_coefficient"], air_density)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid near-water table {name}: {error}") from error
