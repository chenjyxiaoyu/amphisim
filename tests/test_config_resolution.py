import json
import math
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from amphisim.configuration import ScenarioResolver

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_all_scenarios_from_other_working_directory(self):
        resolver = ScenarioResolver(ROOT)
        ids = sorted(path.stem for path in (ROOT / "configs/scenarios").glob("*.json"))
        self.assertEqual(len(ids), 16)
        expected = [resolver.resolve(name).snapshot() for name in ids]
        current = Path.cwd()
        with TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                self.assertEqual(expected, [resolver.resolve(name).snapshot() for name in ids])
            finally:
                os.chdir(current)

    def test_precedence_sources_and_snapshot_isolation(self):
        resolver = ScenarioResolver(ROOT)
        config = resolver.resolve(
            "hover", {"dt": 0.005, "initial-yaw-deg": 90},
            {"timing": {"dt_s": 0.002}, "model_versions": {"static_map": "bemt"},
             "initial_position_xy_m": [1, 2]},
        )
        result = config.snapshot()
        self.assertEqual(result["scenario"]["timing"], {"dt_s": 0.005, "duration_s": 5})
        self.assertEqual(result["scenario"]["initial_position_xy_m"], [1, 2])
        self.assertAlmostEqual(result["scenario"]["initial_yaw_rad"], math.pi / 2)
        self.assertEqual(result["effective_models"]["static_map"], "bemt")
        self.assertEqual(result["sources"]["scenario.timing.dt_s"], "cli")
        result["scenario"]["timing"]["dt_s"] = 99
        self.assertEqual(config.snapshot()["scenario"]["timing"]["dt_s"], 0.005)

    def test_diagnostics(self):
        resolver = ScenarioResolver(ROOT)
        cases = [
            ({"timing": {"dt_ms": 1}}, "timing.dt_ms"),
            ({"timing": {"dt_s": True}}, "timing.dt_s"),
            ({"timing": {"dt_s": float("nan")}}, "timing.dt_s"),
            ({"motion_mode": "locked", "horizontal_position_hold": True}, "horizontal_position_hold"),
            ({"vehicle": "../other"}, "vehicle"),
            ({"environment": "missing"}, "environment"),
        ]
        for overrides, field in cases:
            with self.subTest(field=field, overrides=overrides):
                with self.assertRaisesRegex(ValueError, rf"hover.*{field}"):
                    resolver.resolve("hover", overrides=overrides)

    def test_reloads_changed_references(self):
        config = ScenarioResolver(ROOT).resolve(
            "still_exit", overrides={"environment": "traveling_wave"},
        ).snapshot()
        self.assertEqual(config["environment"]["id"], "traveling_wave")
        self.assertEqual(config["case"], "wave_drift")
        self.assertAlmostEqual(config["environment"]["water_surface"]["direction_rad"], math.pi / 2)
        self.assertEqual(config["sources"]["scenario.environment"], "overrides")

    def test_missing_field_in_source_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            copytree(ROOT / "configs", root / "configs")
            path = root / "configs/scenarios/hover.json"
            scenario = json.loads(path.read_text())
            del scenario["timing"]["dt_s"]
            path.write_text(json.dumps(scenario))
            with self.assertRaisesRegex(ValueError, r"hover.*configs/scenarios/hover.json.*timing.dt_s"):
                ScenarioResolver(root).resolve()

    def test_rejects_symlink_to_other_project(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").symlink_to(ROOT / "configs", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, r"hover.*scenario.id.*escapes configs"):
                ScenarioResolver(root).resolve()

    def test_rejects_reordered_reference_rotors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            copytree(ROOT / "configs", root / "configs")
            path = root / "configs/vehicles/quad_x_1400.json"
            vehicle = json.loads(path.read_text())
            vehicle["rotors"].reverse()
            path.write_text(json.dumps(vehicle))
            with self.assertRaisesRegex(ValueError, "requires rotor order M1, M2, M3, M4"):
                ScenarioResolver(root).resolve()
