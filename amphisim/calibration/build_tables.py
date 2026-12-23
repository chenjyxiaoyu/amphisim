"""Load supplied fixed reference tables during model preparation."""

from hashlib import sha256
import json
import re
from zipfile import BadZipFile
from dataclasses import replace
from pathlib import Path

import numpy as np

from amphisim.propeller import PropellerMap, PropellerParams
from amphisim.propeller.exit import ExitCurve, FR_STRATEGY_RANGE
from amphisim.propeller.near_water import NearWaterTable
from amphisim.propeller.static_map import StaticTable

REFERENCE_TABLE_ID = "static_reference_v1"
# Hash the five columns in alphabetical name order as little-endian float64.
_REFERENCE_COLUMNS = ("rpm_grid", "thrust_air_N", "thrust_water_N", "torque_air_Nm", "torque_water_Nm")
_REFERENCE_DATA_SHA256 = "cdce2c744a127d9a7cc31203b04dc0df90c2cc40f73945543a02631e595ffad2"
_REFERENCE_PARAMS = PropellerParams(0.1778, 0.1143, 2, 0.107, 0.15, 0.76, 0.005)
_REFERENCE_FLUIDS = {
    "air_density_kg_m3": 1.225,
    "water_density_kg_m3": 998.0,
    "air_viscosity_Pas": 1.81e-5,
    "water_viscosity_Pas": 1.002e-3,
}


def load_reference_map(project_root: Path, propeller: dict, environment: dict) -> PropellerMap:
    """Load the fixed map for callers that only need the numerical model."""
    return load_reference_calibration(project_root, propeller, environment)[0]


def load_reference_calibration(project_root: Path, propeller: dict, environment: dict) -> tuple[PropellerMap, dict]:
    """Check the fixed five-column table and return its source snapshot."""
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
        if not isinstance(data, dict) or data.keys() != set(_REFERENCE_COLUMNS):
            raise ValueError("expected the five reference columns")
        columns = np.asarray([data[name] for name in _REFERENCE_COLUMNS], dtype="<f8")
        table = StaticTable(
            columns[0], columns[1:3], columns[3:5],
        )
        if not np.array_equal(table.rpm_grid, np.arange(0.0, 40001.0, 100.0)):
            raise ValueError("expected reference grid 0–40000 rpm in increments of 100 rpm")
        if sha256(columns.tobytes()).hexdigest() != _REFERENCE_DATA_SHA256:
            raise ValueError("numerical digest does not match the fixed BEMT reference")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"invalid static map {relative}: {error}") from error
    digest = sha256(content).hexdigest()
    model = PropellerMap(params, table, environment["air_density_kg_m3"],
                         environment["water_density_kg_m3"], digest)
    grid = table.rpm_grid
    source = {
        "id": REFERENCE_TABLE_ID, "sha256": digest, "source_kind": "bemt_theory",
        "grid_rpm": grid[[0, -1]].tolist(), "count": len(grid), "step_rpm": float(grid[1] - grid[0]),
        "propeller_id": propeller["id"], "residual_report": None,
        "measured_rpm": {"air": None, "water": None},
        "fluids": {medium: {key: environment[f"{medium}_{key}"]
                            for key in ("density_kg_m3", "viscosity_Pas")} for medium in ("air", "water")},
    }
    return model, source


def load_exit_curve(project_root: Path) -> ExitCurve:
    return load_exit_calibration(project_root)[0]


def load_exit_calibration(project_root: Path) -> tuple[ExitCurve, dict]:
    """Read the fixed unloading calibration and describe its external curve."""
    root = project_root.resolve()
    name = "configs/calibrations/exit_reference_v1.json"
    path = (root / name).resolve()
    if not path.is_relative_to(root / "configs"):
        raise ValueError(f"table resource escapes configs: {name}")
    try:
        content = path.read_bytes()
        values = json.loads(content)
        curve = ExitCurve(values["fr"], values["x"], values["wT"], values["wQ"])
        return curve, {
            "id": "exit_reference_v1", "sha256": sha256(content).hexdigest(), "active": True,
            "reference_radius_m": 0.064, "coordinates": ["scaled_clearance_over_radius", "Fr"],
            "fr_reference": curve.fr_train, "fr_strategy_range": list(FR_STRATEGY_RANGE),
            "coordinate_range": curve.x[[0, -1]].tolist(),
        }
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid exit curve {name}: {error}") from error


def load_near_water(project_root: Path, mode: str, air_density: float = 1.225, *,
                    calibration_id: str = "near_water_bai_v1") -> NearWaterTable | None:
    return load_near_water_calibration(project_root, mode, air_density, calibration_id=calibration_id)[0]


def load_near_water_calibration(project_root: Path, mode: str, air_density: float, *,
                                calibration_id: str) -> tuple[NearWaterTable | None, dict]:
    """Read Bai coefficients only for an enabled, supported profile."""
    if mode == "off":
        return None, {"active": False}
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
        content = path.read_bytes()
        data = json.loads(content)
        row = data["profiles"][mode]
        table = NearWaterTable.from_coefficients(data["height_over_radius"], row["rpm"], row["radius_m"],
                                                row["thrust_coefficient"], row["torque_coefficient"], air_density)
        return table, {
            "id": calibration_id, "profile": mode, "sha256": sha256(content).hexdigest(),
            "active": True, "reference_radius_m": row["radius_m"],
            "coordinates": ["background_clearance_over_radius", "disk_loading_N_m2"],
            "height_range": table.height_ratio[[0, -1]].tolist(),
            "disk_loading_range_N_m2": table.disk_loading[[0, -1]].tolist(),
        }
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid near-water table {name}: {error}") from error


TABLE_ID = "bemt_residual_v1"
VERSION = "bounded_newton_station_v1"
MEDIA = ("air","water")


def fingerprint(payload):
    return sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


def specification_from_root(root):
    prop = json.loads((root/"configs/propulsion/drive_7in.json").read_text())["propeller"]
    env = json.loads((root/"configs/environments/still_water.json").read_text())
    return prop, env, specification(prop, env)


def specification(prop, env):
    return {"algorithm":VERSION,"polar":"static_low_order_v1","precision":"float64","geometry":prop["params"],
            "iterations":prop["bemt"]["iterations"],"tolerance":prop["bemt"]["tolerance"],
            "stations":prop["bemt"]["stations"],"grid_strategy":"401_independent_low_adaptive_holdout_v2",
            "fluids":{m:[env[m+"_density_kg_m3"],env[m+"_viscosity_Pas"]] for m in MEDIA}}


def verify_cache(directory,spec):
    report = json.loads((directory/"publication.json").read_text())
    path = directory/"table.npz"
    evidence = directory/"station_residuals.npz"
    if (not isinstance(report, dict) or report.get("id") != TABLE_ID or report.get("status") != "published" or report.get("spec") != spec
        or report["spec_sha256"] != fingerprint(spec)
        or sha256(path.read_bytes()).hexdigest()!=report["table_sha256"]
        or sha256(evidence.read_bytes()).hexdigest()!=report["residual_sha256"]):
        raise ValueError("rebuilt table provenance mismatch")
    holdout = report.get("holdout")
    if (not isinstance(holdout, dict) or holdout.get("tolerance_exceeded_rpm") != []
            or not holdout.get("rpm") or not isinstance(holdout.get("inverse"), list)
            or [row.get("medium") for row in holdout["inverse"] if isinstance(row, dict)] != list(MEDIA)
            or report.get("holdout_sha256") != fingerprint(holdout)):
        raise ValueError("invalid qualification holdout")
    if (report.get("eligible_for_11") is not True or report.get("failed_gate") is not None
            or report.get("last_passed") != "inverse" or report.get("same_grid_failures") != []):
        raise ValueError("missing qualification evidence")
    with np.load(path) as data, np.load(evidence) as validation:
        table = StaticTable(data["rpm"],data["thrust"],data["torque"])
        residuals = validation["residuals"]
        required = np.r_[np.arange(401)*100, np.arange(0,501,10)]
        if (report.get("locked_grid_sha256") != fingerprint(table.rpm_grid.tolist())
            or not np.isin(required, table.rpm_grid).all() or table.rpm_grid[-1] != 40000 or not np.array_equal(validation["rpm"],table.rpm_grid) or
            residuals.shape!=(2,len(table.rpm_grid),spec["stations"],2) or not np.isfinite(residuals).all()
            or abs(residuals).sum(axis=-1).max()>=min(1e-5,spec["tolerance"])):
            raise ValueError("invalid station residual evidence")
    return table,report


def load_rebuilt(root, prop, env):
    spec = specification(prop,env)
    try:
        table, report = verify_cache(root/"configs/calibrations"/TABLE_ID,spec)
    except (OSError, KeyError, EOFError, BadZipFile) as error:
        raise ValueError(f"cannot load verified {TABLE_ID} table: {error}") from error
    source = {"id":TABLE_ID,"sha256":report["table_sha256"],"source_kind":"bemt_theory",
              "residual_report":report["residual_sha256"],"grid_rpm":table.rpm_grid[[0,-1]].tolist(),
              "count":len(table.rpm_grid),"step_rpm":None,"measured_rpm":{"air":None,"water":None},
              "propeller_id":prop["id"],"fluids":spec["fluids"]}
    return PropellerMap(PropellerParams(**prop["params"]),table,*[spec["fluids"][m][0] for m in MEDIA],
                        source["sha256"]),source
