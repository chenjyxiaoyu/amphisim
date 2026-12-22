from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration.resolve import ScenarioResolver
from amphisim.simulation.build import prepare


class PlantControllerTest(unittest.TestCase):
    def test_object_torque_changes_at_fixed_rpm(self):
        root = Path(__file__).resolve().parents[1]
        config = ScenarioResolver(root).resolve("still_exit")
        nominal = prepare(config, root)
        variant = prepare(config, root, plant_trial={"factor": "torque_water_Nm", "multiplier": 1.2})
        q = nominal.propeller_map.lookup(500, "water").Q_Nm
        self.assertEqual(variant.propeller_map.lookup(500, "water").Q_Nm, 1.2 * q)
        np.testing.assert_array_equal(variant.controller_map.table.torque_Nm,
                                      nominal.propeller_map.table.torque_Nm)
        self.assertNotEqual(variant.model_digest, nominal.model_digest)

    def test_fixed_observation_and_object_response(self):
        from amphisim.core.types import Reference
        from amphisim.simulation.initialize import initialize, TrimError
        from amphisim.simulation.step import step, Workspace
        from amphisim.simulation.checkpoint import Checkpoint, restore

        root = Path(__file__).resolve().parents[1]
        for name in ("hover", "still_exit", "attitude_priority_hover"):
            config = ScenarioResolver(root).resolve(name)
            nominal = prepare(config, root)
            state, _ = initialize(nominal)
            reference = Reference(0, state.body.position_W + [.01, -.02, .05], [0, 0, 0], .02)
            expected, _ = step(nominal, state, reference, Workspace(), advance=True)
            for factor, multiplier in (("torque_air_Nm", 1.2), ("winding_resistance_ohm", 1.2),
                                       ("current_limit_A", .1)):
                with self.subTest(scenario=name, factor=factor):
                    variant = prepare(config, root, plant_trial=dict(factor=factor, multiplier=multiplier))
                    actual, _ = step(variant, state, reference, Workspace(), advance=True)
                    np.testing.assert_array_equal(actual.duty, expected.duty)
                    if name == "hover" and factor == "current_limit_A":
                        self.assertFalse(np.array_equal(actual.electrical.bus.I_A, expected.electrical.bus.I_A))
                        with self.assertRaises(TrimError):
                            initialize(variant)
                    if name == "still_exit":
                        with self.assertRaisesRegex(ValueError, "digest"):
                            restore(variant, Checkpoint(nominal.model_digest, state))

    def test_identity_and_invalid_trials(self):
        root = Path(__file__).resolve().parents[1]
        cfg = ScenarioResolver(root).resolve("still_exit")
        nominal = prepare(cfg, root)
        unit = prepare(cfg, root, plant_trial=dict(factor="torque_water_Nm", multiplier=1))
        self.assertEqual(nominal.model_digest, unit.model_digest)
        for field, scale in (("unknown", 1), ("esc_gain", 2), ("current_limit_A", 0),
                             ("thrust_air_N", float("nan"))):
            with self.assertRaises(ValueError):
                prepare(cfg, root, plant_trial=dict(factor=field, multiplier=scale))

    def test_limited_observations_unit_scale_and_variant_restart(self):
        from amphisim.simulation.initialize import initialize
        from amphisim.simulation.run import simulate
        from amphisim.simulation.step import step, Workspace

        root = Path(__file__).resolve().parents[1]
        cfg = ScenarioResolver(root).resolve("still_exit", overrides={
            "control_mode": "wet_switch", "observation_mode": "limited",
            "timing": {"duration_s": .02},
            "reference": {"reference_start_s": 0., "reference_duration_s": .01}})
        nominal = prepare(cfg, root)
        state, _ = initialize(nominal)
        expected, _ = step(nominal, state, None, Workspace(), advance=True)
        for factor in ("torque_water_Nm", "current_limit_A", "winding_resistance_ohm"):
            model = prepare(cfg, root, plant_trial=dict(factor=factor, multiplier=1.2))
            observed, _ = step(model, state, None, Workspace(), advance=True)
            self.assertTrue(observed.control_updated)
            np.testing.assert_array_equal(expected.duty, observed.duty)
        saved = []
        result = simulate(model, on_checkpoint=saved.append)
        restart = simulate(model, resume=saved[6])
        self.assertEqual(restart.status, "complete")
        for key, array in result.history.arrays.items():
            np.testing.assert_array_equal(array[7:], restart.history[key])
        unit = prepare(cfg, root, plant_trial=dict(factor="kv_rpm_per_V", multiplier=1))
        a, b = simulate(nominal), simulate(unit)
        self.assertEqual(a.status, b.status)
        self.assertEqual(a.report.acceptance, b.report.acceptance)
        for key, array in a.history.arrays.items():
            np.testing.assert_array_equal(array, b.history[key])
