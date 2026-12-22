import unittest
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.motor import ShaftSolveError, advance, advance_shaft, solve_shared_bus
from amphisim.simulation.build import prepare, required_capabilities
from amphisim.vehicle.assembly import assemble, rotor_terms
from amphisim.vehicle.definition import ShaftLayout


class ShaftTests(unittest.TestCase):
    def test_balance_unload_and_load(self):
        axes = np.tile([0, 0, 1], (4, 1))
        layout = ShaftLayout(("M1", "M2", "M3", "M4"), axes, [1, -1, 1, -1])
        speed = np.full(4, 10.0)
        result = advance_shaft(speed, [1] * 4, [1, 0, 24, 0], [0.1] * 4, 0.1, layout)
        # In the loaded lane, 5 + (24/100)*5² = 11 rad/s.
        np.testing.assert_allclose(result.omega_next_radps, [10, 11, 5, 11], atol=1e-13, rtol=0)
        np.testing.assert_array_equal(speed, [10] * 4)

    def test_momentum_reaction_rotation_and_discrete_work(self):
        axes = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        layout = ShaftLayout(("M1", "M2", "M3", "M4"), axes, [1, -1, 1, -1])
        initial = np.full(4, 10.0)
        result = advance_shaft(initial, [1] * 4, [1, 0, 24, 0], [0.1] * 4, 0.1, layout)
        np.testing.assert_allclose(result.Qstep_Nm, [1, 0, 6, 0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(result.momentum_rate_Nm, [0, 1, -5, 1], atol=1e-13, rtol=0)
        expected_reaction = [[0, 0, -1], [1, 0, 0], [0, -1, 0], [0, 0, 1]]
        np.testing.assert_allclose(result.reaction_torque_B_Nm, expected_reaction, atol=1e-13, rtol=0)
        np.testing.assert_allclose(result.residual_Nm, 0, atol=1e-13, rtol=0)
        energy_change = 0.5 * 0.1 * (result.omega_next_radps**2 - initial**2)
        np.testing.assert_allclose(energy_change, [0, 1.05, -3.75, 1.05], atol=1e-13, rtol=0)
        midpoint_angle = 0.5 * (result.omega_next_radps + initial) * 0.1
        np.testing.assert_allclose(energy_change, (1 - result.Qstep_Nm) * midpoint_angle,
                                   atol=1e-13, rtol=0)
        terms = rotor_terms(layout.rotor_ids, np.eye(3), np.zeros((4, 3)),
                            layout.axis_B, np.zeros(4), result.reaction_torque_B_Nm, version="fixture")
        np.testing.assert_allclose(assemble(terms).moment_B, [1, -1, 0], atol=1e-13, rtol=0)

    def test_stop_reaction_and_stationary_constraint(self):
        layout = ShaftLayout(("M1", "M2", "M3", "M4"), np.tile([0, 0, 1], (4, 1)), [1, -1, 1, -1])
        initial = np.array([0.5, 0, 0, 0])
        result = advance_shaft(initial, [-2, -3, 1, 0], [0] * 4, [0.1] * 4, 0.1, layout)
        np.testing.assert_array_equal(result.omega_next_radps, [0, 0, 1, 0])
        np.testing.assert_array_equal(result.stop_reaction_Nm, [1.5, 3, 0, 0])
        np.testing.assert_array_equal(result.reaction_torque_B_Nm[:, 2], [0.5, 0, -1, 0])
        np.testing.assert_array_equal(result.residual_Nm, [0] * 4)
        np.testing.assert_array_equal(initial, [0.5, 0, 0, 0])
        self.assertFalse(np.shares_memory(result.omega_next_radps, initial))

    def test_supplied_film_inertia_slows_acceleration_without_accumulation(self):
        layout = ShaftLayout(("M1", "M2", "M3", "M4"), np.tile([0, 0, 1], (4, 1)), [1, -1, 1, -1])
        args = ([10] * 4, [1] * 4, [0] * 4, [0.1] * 4, 0.1, layout)
        dry = advance_shaft(*args)
        film = np.array([0, 0.1, 0.3, 0])
        wet = advance_shaft(*args, film_inertia_kg_m2=film)
        np.testing.assert_allclose(wet.effective_inertia_kg_m2, [0.1, 0.2, 0.4, 0.1])
        np.testing.assert_array_equal(wet.omega_next_radps, [11, 10.5, 10.25, 11])
        np.testing.assert_array_equal(advance_shaft(*args).omega_next_radps, dry.omega_next_radps)
        np.testing.assert_array_equal(advance_shaft(*args, film_inertia_kg_m2=film).omega_next_radps,
                                      wet.omega_next_radps)
        np.testing.assert_array_equal(film, [0, 0.1, 0.3, 0])

    def test_prepared_bus_and_shaft_step_use_same_rotor_order(self):
        root = Path(__file__).resolve().parents[1]
        config = ScenarioResolver(root).resolve("hover")
        stubs = {key: lambda: None for key in required_capabilities(config) if key[0] != "powertrain"}
        model = prepare(config, root, implementations=stubs)
        self.assertEqual(model.shaft_layout.rotor_ids, model.geometry.rotor_ids)
        np.testing.assert_array_equal(model.shaft_layout.spin, [1, -1, 1, -1])
        with self.assertRaises(ValueError):
            model.shaft_layout.axis_B.setflags(write=True)
        initial = np.zeros(4)
        duty = [1, 0, 0, 0]
        expected = solve_shared_bus(duty, initial, model.powertrain)
        result = advance(duty, initial, [0] * 4, model.clock.dt_s, model.powertrain, model.shaft_layout)
        np.testing.assert_array_equal(result.bus.I_A, [30, 0, 0, 0])
        np.testing.assert_array_equal(result.bus.drive_Nm, expected.drive_Nm)
        expected_speed = model.clock.dt_s / 2e-5 * expected.drive_Nm[0]
        np.testing.assert_allclose(result.shaft.omega_next_radps, [expected_speed, 0, 0, 0])
        np.testing.assert_array_equal(initial, [0] * 4)

    def test_invalid_inputs_and_diagnostics(self):
        ids = ("M1", "M2", "M3", "M4")
        with self.assertRaisesRegex(ValueError, "unit vectors"):
            ShaftLayout(ids, np.zeros((4, 3)), [1, -1, 1, -1])
        layout = ShaftLayout(ids, np.tile([0, 0, 1], (4, 1)), [1, -1, 1, -1])
        with self.assertRaisesRegex(ValueError, "dry inertia positive"):
            advance_shaft([10] * 4, [1] * 4, [1] * 4, [0.1, 0, 0.1, 0.1], 0.1, layout)
        with self.assertRaises(ShaftSolveError) as failed:
            advance_shaft([10] * 4, [1] * 4, [1, 1, np.nan, 1], [0.1] * 4, 0.1,
                          layout, step=7, time_s=0.7)
        self.assertEqual((failed.exception.channel, failed.exception.step, failed.exception.time_s), ("M3", 7, 0.7))
        self.assertTrue(np.isinf(failed.exception.residual_Nm))

    def test_near_zero_drag_and_unresolvable_momentum_change(self):
        layout = ShaftLayout(("M1", "M2", "M3", "M4"), np.tile([0, 0, 1], (4, 1)), [1, -1, 1, -1])
        result = advance_shaft([0] * 4, [1] * 4, [1e-12] * 4, [0.1] * 4, 0.1, layout)
        np.testing.assert_allclose(result.omega_next_radps, (np.sqrt(5) - 1) / 2, atol=1e-14, rtol=0)
        with self.assertRaises(ShaftSolveError) as failed:
            advance_shaft([1000] * 4, [1] * 4, [0] * 4, [0.1] * 4, 1e-20, layout,
                          step=8, time_s=8e-20)
        self.assertEqual(failed.exception.channel, "M1")
        self.assertEqual(failed.exception.residual_Nm, -1)
