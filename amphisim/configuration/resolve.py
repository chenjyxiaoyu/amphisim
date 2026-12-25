"""Load scenario resources and resolve overrides for any application entry point."""

from copy import deepcopy
from dataclasses import dataclass
import json
from math import radians
from pathlib import Path
import re

from amphisim.control.registry import LEGACY_MODES, research_registration

from .schema import (
    CONTROLLER, ENVIRONMENT, MODELS, NUMBER, PROPULSION, SCENARIO, VEHICLE, validate_shape,
)
from .validate import validate_environment, validate_references, validate_scenario

CLI_FIELDS = {
    "dt": ("timing", "dt_s"),
    "duration": ("timing", "duration_s"),
    "initial-yaw-deg": ("initial_yaw_deg",),
}


@dataclass(frozen=True)
class ResolvedConfig:
    """Immutable resolved configuration with independent JSON-ready snapshots."""

    resource_root: Path
    _snapshot_json: str

    def snapshot(self) -> dict:
        return json.loads(self._snapshot_json)


def merge(target, patch, sources, source, prefix):
    for key, value in patch.items():
        path = f"{prefix}.{key}"
        if isinstance(value, dict):
            merge(target.setdefault(key, {}), value, sources, source, path)
        else:
            target[key] = deepcopy(value)
            sources[path] = source


def normalize_angles(value, path, sources):
    if isinstance(value, list):
        return [normalize_angles(item, f"{path}[{i}]", sources) for i, item in enumerate(value)]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        field = f"{path}.{key}"
        if key.endswith("_deg"):
            converted = key.removesuffix("_deg") + "_rad"
            sources[f"{path}.{converted}"] = sources.pop(field)
            result[converted] = radians(item)
        else:
            result[key] = normalize_angles(item, field, sources)
    return result


class ScenarioResolver:
    def __init__(self, resource_root: str | Path):
        if resource_root == "":
            raise ValueError("resource_root: expected a nonempty project path")
        self.resource_root = Path(resource_root).resolve()

    def resolve(
        self, scenario_id: str = "hover", cli_options: dict | None = None,
        overrides: dict | None = None, *, water_surface=None,
    ) -> ResolvedConfig:
        sources = {}
        origins = {}
        configs = self.resource_root / "configs"

        def fail(field, message):
            source = sources.get(field)
            parent = field
            while source is None and "." in parent:
                parent = parent.rsplit(".", 1)[0]
                source = sources.get(parent)
            origin = origins.get(field.split(".", 1)[0], f"configs/scenarios/{scenario_id}.json")
            suffix = f" [{source}]" if source and source != origin else ""
            raise ValueError(f"scenario {scenario_id!r} ({origin}) {field}{suffix}: {message}")

        def load(relative, field):
            path = (configs / relative).resolve()
            if not path.is_relative_to(configs):
                fail(field, f"resource escapes configs: {relative}")
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                fail(field, f"cannot read configs/{relative}: {error}")
            return value

        def load_named(folder, name, field, section, schema):
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                fail(field, "expected a safe resource ID")
            relative = f"{folder}/{name}.json"
            obj = load(relative, field)
            origins[section] = f"configs/{relative}"
            if schema:
                validate_shape(obj, schema, section, fail)
                if obj["id"] != name:
                    fail(f"{section}.id", f"expected file ID {name!r}")
                if obj["schema_version"] != 1:
                    fail(f"{section}.schema_version", "expected schema version 1")
            return obj

        base = load_named("scenarios", scenario_id, "scenario.id", "scenario", SCENARIO)
        scenario = {}
        merge(scenario, base, sources, origins["scenario"], "scenario")
        patch = {} if overrides is None else overrides
        validate_shape(patch, SCENARIO, "scenario", fail, partial=True)
        selected = patch.get("shallow_recovery", {})
        original = scenario.get("shallow_recovery", {})
        if "law" in selected and selected["law"] != original.get("law"):
            scenario.pop("shallow_recovery", None)
            for field in original:
                sources.pop(f"scenario.shallow_recovery.{field}", None)
        merge(scenario, patch, sources, "overrides", "scenario")
        if scenario["id"] != scenario_id or scenario["schema_version"] != 1:
            field = "id" if scenario["id"] != scenario_id else "schema_version"
            fail(f"scenario.{field}", "override must preserve the selected ID and schema version")
        if "contact_model" not in scenario:
            merge(scenario, {"contact_model": "hub_curve"}, sources, "default", "scenario")
        if "shallow_recovery" in scenario:
            path = "scenario.shallow_recovery"
            recovery = scenario["shallow_recovery"]
            if scenario["contact_model"] != "disk_shallow":
                fail(path, "requires disk_shallow")
            validate_shape(recovery, SCENARIO["shallow_recovery?"], path, fail)
            if (recovery["law"] == "power") != ("exponent" in recovery):
                fail(path, "only power requires exponent")
            if (recovery["depth_ratio"] <= 0 or not 0 <= recovery["shallow_factor"] <= 1
                    or recovery.get("exponent", 1) <= 0):
                fail(path, "invalid recovery parameter")
        if scenario.get("control_protocol") == "research_v1":
            if "observation_mode" not in patch and "control_protocol" not in base:
                merge(scenario, {"observation_mode": "limited"}, sources, "research_v1", "scenario")
            try:
                if scenario["observation_mode"] != "limited":
                    raise ValueError("research_v1 requires limited observations")
                research_registration(scenario["control_mode"], scenario.get("controller_version"),
                                      scenario.get("controller_params", {}))
                if scenario.get("nominal_water_uncertainty_m", 0) < 0:
                    raise ValueError("nominal_water_uncertainty_m must be nonnegative")
            except ValueError as error:
                fail("scenario.control_mode", str(error))
        elif scenario["control_mode"] not in LEGACY_MODES:
            fail("scenario.control_mode", "expected a legacy control ID or explicit research_v1")
        elif {"controller_params", "controller_version", "nominal_water_uncertainty_m"} & scenario.keys():
            fail("scenario.control_mode", "controller settings require research_v1")
        if scenario["control_mode"] == "load_aware":
            if patch.get("observation_mode", "limited") != "limited":
                fail("scenario.observation_mode", "load_aware requires limited observations")
            if scenario["observation_mode"] != "limited":
                merge(scenario, {"observation_mode": "limited"}, sources, "load_aware", "scenario")
        cli = {} if cli_options is None else cli_options
        validate_shape(cli, {key + "?": NUMBER for key in CLI_FIELDS}, "cli", fail)
        for key, value in cli.items():
            path = CLI_FIELDS[key]
            if len(path) == 2:
                merge(scenario[path[0]], {path[1]: value}, sources, "cli", f"scenario.{path[0]}")
            else:
                merge(scenario, {path[0]: value}, sources, "cli", "scenario")
        if "yaw_reference_deg" not in scenario:
            merge(scenario, {"yaw_reference_deg": scenario["initial_yaw_deg"]},
                  sources, "default from initial_yaw_deg", "scenario")

        resources = {}
        for section, folder, schema in (
            ("vehicle", "vehicles", VEHICLE), ("propulsion", "propulsion", PROPULSION),
            ("environment", "environments", ENVIRONMENT),
        ):
            obj = load_named(folder, scenario[section], f"scenario.{section}", section, schema)
            merge(resources.setdefault(section, {}), obj, sources, origins[section], section)
        controller = load("controller.json", "controller")
        origins["controller"] = "configs/controller.json"
        validate_shape(controller, CONTROLLER, "controller", fail)
        merge(resources.setdefault("controller", {}), controller, sources, origins["controller"], "controller")

        environment = resources["environment"]
        if water_surface is not None:
            validate_shape(water_surface, ENVIRONMENT["water_surface"], "environment.water_surface", fail, partial=True)
            if "seed" in water_surface and "wave_seed" in scenario:
                if "wave_seed" in patch:
                    fail("scenario.wave_seed", "conflicts with water_surface.seed")
                merge(scenario, {"wave_seed": water_surface["seed"]}, sources, "overrides", "scenario")
            merge(environment["water_surface"], water_surface, sources, "overrides", "environment.water_surface")
            validate_shape(environment, ENVIRONMENT, "environment", fail)
        validate_environment(environment, fail)
        validate_scenario(scenario, environment, fail)
        validate_references(resources["vehicle"], resources["propulsion"], fail)
        surface = environment["water_surface"]
        if "wave_seed" in scenario:
            seed = scenario["wave_seed"]
            if not 0 <= seed <= 2**32 - 1 or surface["mode"] not in {"random", "spectrum"} or "components" in surface:
                fail("scenario.wave_seed", "requires a uint32 seed and generated random or spectrum waves")
            merge(surface, {"seed": seed}, sources, sources["scenario.wave_seed"], "environment.water_surface")
        if surface["mode"] in {"finite", "travel", "uniform"} and "phase_rad" not in surface:
            merge(surface, {"phase_rad": 0.0}, sources, "default", "environment.water_surface")

        profiles = load("profiles.json", "scenario.model_profile")
        profile = scenario["model_profile"]
        if not isinstance(profiles, dict) or profile not in profiles:
            fail("scenario.model_profile", f"unknown profile {profile!r}")
        origins["effective_models"] = f"configs/profiles.json ({profile})"
        validate_shape(profiles[profile], MODELS, "effective_models", fail)
        effective = {}
        merge(effective, profiles[profile], sources, origins["effective_models"], "effective_models")
        for key, value in scenario["model_versions"].items():
            merge(effective, {key: value}, sources, sources[f"scenario.model_versions.{key}"], "effective_models")
        if effective["wake_period_s"] <= 0:
            fail("effective_models.wake_period_s", "must be positive")

        if scenario["near_water_model"] != "off":
            calibration = load_named("calibrations", scenario["near_water_calibration"],
                                     "scenario.near_water_calibration", "calibration", None)
            if not isinstance(calibration, dict):
                fail("scenario.near_water_calibration", "expected a calibration object")
        case = self._case(scenario, surface["mode"])
        inactive = self._inactive(scenario)
        data = {
            section: normalize_angles(obj, section, sources)
            for section, obj in {"scenario": scenario, **resources}.items()
        }
        snapshot = {
            **data, "scenario_id": scenario_id, "case": case, "effective_models": effective,
            "sources": sources, "inactive": inactive,
            "requested": {"scenario_id": scenario_id, "overrides": patch, "cli_options": cli},
        }
        if water_surface:
            snapshot["requested"]["water_surface"] = water_surface
        return ResolvedConfig(self.resource_root, json.dumps(snapshot, allow_nan=False, sort_keys=True))

    @staticmethod
    def _case(scenario, surface_mode):
        if scenario["crossing"] == "hover":
            return "dry_hold" if scenario["horizontal_position_hold"] else "dry_hover"
        if surface_mode != "still":
            return "wave_hold" if scenario["horizontal_position_hold"] else "wave_drift"
        return "flat_exit" if scenario["crossing"] == "exit" else "still_entry"

    @staticmethod
    def _inactive(scenario):
        inactive = {}
        if scenario["crossing"] == "hover" and scenario["near_water_model"] == "off":
            inactive["scenario.contact_model"] = "air-only hover"
        if scenario["contact_model"] == "disk_shallow":
            inactive["scenario.transition.depth_law"] = "disk_shallow uses local immersion"
            inactive["scenario.transition.ventilation"] = "unloading is included in disk_shallow"
        if scenario["near_water_model"] == "off":
            inactive["scenario.near_water_calibration"] = "near_water_model is off"
        if not scenario["horizontal_position_hold"]:
            inactive["scenario.position_control"] = "horizontal position hold is disabled"
        if scenario["hull_hydro_model"] != "sectional":
            inactive["effective_models.rotational_inertia"] = "requires sectional hydrodynamics"
        return inactive
