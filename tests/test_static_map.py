import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.calibration.build_tables import load_reference_map
from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare, required_capabilities

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "configs/calibrations/static_reference_v1.json"


class StaticMapTests(unittest.TestCase):
    def test_reference_points_and_hand_interpolation(self):
        snapshot = ScenarioResolver(ROOT).resolve("hover").snapshot()
        propeller = load_reference_map(ROOT, snapshot["propulsion"]["propeller"], snapshot["environment"])
        rows = json.loads(TABLE.read_text(encoding="utf-8"))
        for medium in ("air", "water"):
            with self.subTest(medium=medium):
                result = propeller.lookup([0, 100, 120, 500, 9000, 40000], medium)
                for actual, column in ((result.T_N, f"thrust_{medium}_N"),
                                       (result.Q_Nm, f"torque_{medium}_Nm")):
                    values = rows[column]
                    expected_nodes = [values[k] for k in (0, 1, 5, 90, 400)]
                    np.testing.assert_array_equal(actual[[0, 1, 3, 4, 5]], expected_nodes)
                    self.assertAlmostEqual(actual[2], values[1] + (values[2] - values[1]) / 5, places=14)
                self.assertFalse(result.rpm_clipped.any())

    def test_mixed_four_rotors_and_inverse_closure(self):
        snapshot = ScenarioResolver(ROOT).resolve("hover").snapshot()
        propeller = load_reference_map(ROOT, snapshot["propulsion"]["propeller"], snapshot["environment"])
        speeds = [-100, 120, 593.5, 12456.75]
        media = ["air", "water", "water", "air"]
        batch = propeller.lookup(speeds, np.array(media, dtype=object))
        singles = [propeller.lookup(speed, medium) for speed, medium in zip(speeds, media, strict=True)]
        np.testing.assert_array_equal(batch.T_N, [item.T_N for item in singles])
        np.testing.assert_array_equal(batch.Q_Nm, [item.Q_Nm for item in singles])
        np.testing.assert_array_equal(batch.water_weight, [0, 1, 1, 0])
        np.testing.assert_array_equal(batch.effective_density_kg_m3, [1.225, 998, 998, 1.225])
        inverse = propeller.rpm_for_thrust(batch.T_N, media, strict=True)
        np.testing.assert_allclose(inverse.rpm, np.abs(speeds), rtol=0, atol=2e-12)
        np.testing.assert_allclose(inverse.Q_Nm, batch.Q_Nm, rtol=0, atol=2e-14)
        np.testing.assert_array_equal(propeller.lookup([[100], [9000]], ["air", "water"]).T_N.shape, (2, 2))

    def test_domain_flags_and_strict_inverse(self):
        snapshot = ScenarioResolver(ROOT).resolve("hover").snapshot()
        propeller = load_reference_map(ROOT, snapshot["propulsion"]["propeller"], snapshot["environment"])
        for medium in ("air", "water"):
            limit = propeller.lookup(40000, medium)
            result = propeller.lookup([-45000, 40000, 45000], medium)
            np.testing.assert_array_equal(result.rpm_used, [40000] * 3)
            np.testing.assert_array_equal(result.T_N, [limit.T_N] * 3)
            np.testing.assert_array_equal(result.Q_Nm, [limit.Q_Nm] * 3)
            np.testing.assert_array_equal(result.rpm_clipped, [True, False, True])
            np.testing.assert_array_equal(result.rpm_clip_reason, ["above_max_rpm", "", "above_max_rpm"])
            targets = [-1, float(limit.T_N), float(limit.T_N) + 1]
            reverse = propeller.rpm_for_thrust(targets, medium)
            np.testing.assert_array_equal(reverse.rpm, [0, 40000, 40000])
            np.testing.assert_array_equal(reverse.Q_Nm, [0, limit.Q_Nm, limit.Q_Nm])
            np.testing.assert_array_equal(reverse.thrust_clipped, [True, False, True])
            np.testing.assert_array_equal(reverse.thrust_clip_reason, ["negative_thrust", "", "above_max_thrust"])
            with self.assertRaisesRegex(ValueError, "above_max_thrust"):
                propeller.rpm_for_thrust(targets[-1], medium, strict=True)
        for malformed in (np.array([100 + 2j]), 10**400, {"rpm": 100}):
            with self.assertRaisesRegex(ValueError, "real numeric"):
                propeller.lookup(malformed, "air")
        with self.assertRaisesRegex(ValueError, "finite"):
            propeller.lookup(float("nan"), "air")
        with self.assertRaisesRegex(ValueError, "medium"):
            propeller.lookup(100, "exit")

    def test_prepared_map_is_immutable_and_cites_its_input(self):
        config = ScenarioResolver(ROOT).resolve("hover")
        other = {key: lambda: None for key in required_capabilities(config) if key[0] != "static_map"}
        model = prepare(config, ROOT, implementations=other)
        propeller = model.propeller_map
        self.assertIsNotNone(propeller)
        for values in (propeller.table.rpm_grid, propeller.table.thrust_N, propeller.table.torque_Nm):
            with self.assertRaises(ValueError):
                values.setflags(write=True)
        self.assertEqual(model.manifest()["static_table"]["id"], "static_reference_v1")
        self.assertEqual(len(model.manifest()["static_table"]["sha256"]), 64)
        lookup = model.implementations[("static_map", "tabulated")]
        self.assertEqual(lookup(propeller, 100, "air").T_N, propeller.lookup(100, "air").T_N)

    def test_rejects_invalid_table_and_incompatible_fluid(self):
        snapshot = ScenarioResolver(ROOT).resolve("hover").snapshot()
        config, environment = snapshot["propulsion"]["propeller"], snapshot["environment"]
        with self.assertRaisesRegex(ValueError, "water_density_kg_m3"):
            load_reference_map(ROOT, config, dict(environment, water_density_kg_m3=1000))
        data = json.loads(TABLE.read_text(encoding="utf-8"))
        data["thrust_water_N"][2] = data["thrust_water_N"][1]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            table = root / TABLE.relative_to(ROOT)
            table.parent.mkdir(parents=True)
            table.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_reference_map(root, config, environment)

    def test_explicit_implementation_owns_its_resources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            copytree(ROOT / "configs", root / "configs")
            (root / TABLE.relative_to(ROOT)).unlink()
            config = ScenarioResolver(root).resolve("hover")
            registry = dict.fromkeys(required_capabilities(config), lambda: None)
            model = prepare(config, root, implementations=registry)
            self.assertIsNone(model.propeller_map)
            self.assertNotIn("static_table", model.manifest())
            del registry[("static_map", "tabulated")]
            with self.assertRaisesRegex(ValueError, "static_reference_v1.json"):
                prepare(config, root, implementations=registry)
