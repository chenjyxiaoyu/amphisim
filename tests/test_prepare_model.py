from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import MissingCapabilities, prepare, required_capabilities

ROOT = Path(__file__).resolve().parents[1]


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.resolver = ScenarioResolver(ROOT)

    def test_read_only_model_and_reuse(self):
        cfg = self.resolver.resolve("hover", overrides={"recording": {"plots": False}})
        required = required_capabilities(cfg)
        self.assertTrue(required)

        def sample(model, workspace):
            workspace.append(float(model.rotor_positions_m[0, 0]))
            return len(workspace)

        model = prepare(cfg, ROOT, implementations=dict.fromkeys(required, sample),
                        experiment_name="dry_assembly_check")
        self.assertEqual(model.clock.intervals, 5000)
        self.assertEqual(model.rotor_positions_m.shape, (4, 3))
        with self.assertRaises(ValueError):
            model.rotor_positions_m[0, 0] = 0
        with self.assertRaises(ValueError):
            model.rotor_positions_m.setflags(write=True)
        with self.assertRaises(TypeError):
            model.configuration["scenario"]["timing"]["dt_s"] = 2
        implementation = model.implementations[required[0]]
        self.assertEqual(implementation(model, []), 1)
        self.assertEqual(implementation(model, []), 1)
        manifest = model.manifest()
        self.assertEqual(manifest["experiment_name"], "dry_assembly_check")
        self.assertEqual(manifest["scenario_id"], "hover")
        self.assertEqual(manifest["requested"]["overrides"], {"recording": {"plots": False}})
        manifest["requested"]["overrides"].clear()
        self.assertTrue(model.manifest()["requested"]["overrides"])

    def test_collects_missing_capabilities_after_resolution(self):
        cfg = self.resolver.resolve("spectrum_coupled_exit", overrides={"model_versions": {"disk": "sectors", "static_map": "bemt"}})
        required = required_capabilities(cfg)
        self.assertIn(("wake_model", "dynamic"), required)
        self.assertIn(("blade_film_inertia", True), required)
        with self.assertRaises(MissingCapabilities) as failure:
            prepare(cfg, ROOT, implementations={required[0]: lambda: None})
        self.assertEqual(failure.exception.missing,
                         (("static_map", "bemt"), ("disk", "sectors")))
        self.assertNotIn(("wake_model", "dynamic"), failure.exception.missing)
        self.assertIn("spectrum_coupled_exit", str(failure.exception))

    def test_rejects_resource_root_mismatch(self):
        cfg = self.resolver.resolve()
        with TemporaryDirectory() as other:
            with self.assertRaisesRegex(ValueError, "resource root"):
                prepare(cfg, other)

    def test_named_override_keeps_original_scenario(self):
        cfg = self.resolver.resolve("hover", overrides={"recording": {"plots": False}})
        with self.assertRaisesRegex(ValueError, "experiment_name"):
            prepare(cfg, ROOT, experiment_name="hover")
