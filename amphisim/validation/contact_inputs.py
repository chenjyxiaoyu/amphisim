"""Prepare the nominal plant for offline, fixed-input load studies."""

import json

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare


def nominal_plant(root):
    entry = json.loads((root / "simulation.json").read_text())
    scenario, surface = entry.pop("scenario"), entry.pop("water_surface")
    del entry["_说明"], entry["output_root"]
    entry["contact_model"] = "hub_curve"
    config = ScenarioResolver(root).resolve(scenario, overrides=entry, water_surface=surface)
    return prepare(config, root)


def verify_plant(model, archived):
    """Match the physical inputs of a fixed-history study without re-running its controller."""
    actual = model.manifest()
    for key in ("vehicle", "environment", "effective_models", "propulsion_sides", "propeller_geometry",
                "static_table", "exit_curve_source", "near_water_source", "background_wave",
                "wake_clock", "clearance_rate", "disk_loads"):
        if actual.get(key) != archived.get(key):
            raise ValueError(f"frozen plant differs: {key}")

    def physical(config):
        scenario = dict(config["scenario"])
        scenario.setdefault("contact_model", "hub_curve")
        for setting in ("control_mode", "observation_mode"):
            scenario.pop(setting, None)
        return scenario

    if physical(actual) != physical(archived):
        raise ValueError("frozen plant scenario differs")
