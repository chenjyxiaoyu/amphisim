import math
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.motor import BatteryParams, BusSolveError, MotorParams, SharedBus, solve_shared_bus
from amphisim.simulation.build import prepare, required_capabilities


REFERENCE = MotorParams(1100, 0.11, 1.0, 2e-5, 1.0, 30.0)
ROTOR_IDS = ("M1", "M2", "M3", "M4")


class SharedBusTests(unittest.TestCase):
    def test_hover_agrees_with_independent_loaded_bus_root(self):
        bus = SharedBus(ROTOR_IDS, (REFERENCE,) * 4, BatteryParams(16.8, 0.015))
        omega = 9281.645905199755 * math.tau / 60
        torque = 0.05132196620158926
        ke = 60 / (math.tau * 1100)
        current = torque / ke + 1
        terminal_V = ke * omega + 0.11 * current
        expected_V = (16.8 + math.sqrt(16.8**2 - 4 * 0.015 * 4 * terminal_V * current)) / 2
        duty = terminal_V / expected_V
        result = solve_shared_bus([duty] * 4, [omega] * 4, bus)
        self.assertAlmostEqual(result.bus_V, expected_V, delta=1e-8)
        np.testing.assert_allclose(result.I_A, current, rtol=0, atol=1e-7)
        self.assertAlmostEqual(result.pack_A, 4 * duty * current, delta=1e-7)
        self.assertAlmostEqual(16.8 * result.pack_A,
                               0.015 * result.pack_A**2 + result.bus_V * result.pack_A, delta=2e-8)
        np.testing.assert_allclose(result.drive_Nm, torque, rtol=0, atol=1e-9)
        self.assertLess(abs(result.residual_V), 1e-8)

    def test_one_shaft_slows_and_lowers_other_channel_currents(self):
        bus = SharedBus(ROTOR_IDS, (REFERENCE,) * 4, BatteryParams(16.8, 0.015))
        duty = 0.55
        factor = 60 / (math.tau * 1100)
        before = solve_shared_bus([duty] * 4, [870] * 4, bus)
        speeds = np.array([710, 870, 870, 870])
        after = solve_shared_bus([duty] * 4, speeds, bus)
        # I=(dV-E)/R and deff=d for all four unconstrained channels.
        expected = (16.8 + 0.015 * duty * factor * speeds.sum() / 0.11) / (1 + 0.015 * 4 * duty**2 / 0.11)
        self.assertAlmostEqual(after.bus_V, expected, delta=1e-8)
        self.assertLess(after.bus_V, before.bus_V)
        self.assertGreater(after.I_A[0], before.I_A[0])
        self.assertTrue(np.all(after.I_A[1:] < before.I_A[1:]))
        self.assertFalse(after.current_limited.any())
        np.testing.assert_allclose(after.I_A, (duty * after.bus_V - factor * speeds) / 0.11,
                                   atol=1e-12, rtol=0)

    def test_stall_limit_with_other_channels_cutoff(self):
        bus = SharedBus(ROTOR_IDS, (REFERENCE,) * 4, BatteryParams(16.8, 0.015))
        solution = solve_shared_bus([1, 0.1, 0, 0.9], [0, 0, 0, 2000], bus)
        np.testing.assert_allclose(solution.I_A, [30, 0.1 * solution.bus_V / 0.11, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(solution.current_limited, [True, False, False, False])
        self.assertGreater(solution.I_raw_A[0], solution.I_raw_A[1])
        self.assertLess(solution.I_raw_A[1], 30)
        self.assertEqual(solution.I_raw_A[2], 0)
        self.assertLess(solution.I_raw_A[3], 0)
        self.assertEqual(solution.drive_Nm[2], 0)
        self.assertLess(solution.drive_Nm[3], 0)
        self.assertAlmostEqual(solution.pack_A, (0.11 * 30 / solution.bus_V) * 30 + 0.1 * solution.I_A[1], delta=1e-10)
        self.assertLess(abs(solution.residual_V), 1e-8)

    def test_zero_internal_resistance_esc_power_and_no_voltage(self):
        motor = replace(REFERENCE, esc_gain=0.8)
        bus = SharedBus(ROTOR_IDS, (motor,) * 4, BatteryParams(12.0, 0.0))
        result = solve_shared_bus([1, 0, 0, 0], [0, 0, 700, 0], bus)
        self.assertEqual(result.bus_V, 12)
        self.assertEqual(result.I_A[0], 30)
        self.assertAlmostEqual(result.esc_loss_W[0], 24.75)
        self.assertAlmostEqual(12 * result.pack_A, 0.11 * 30**2 + result.esc_loss_W[0])
        off = replace(bus, battery=BatteryParams(0, 0.02))
        result = solve_shared_bus([1] * 4, [0, 1, 0, 0], off)
        np.testing.assert_array_equal(result.I_A, [0] * 4)
        np.testing.assert_array_equal(result.effective_duty, [0] * 4)
        self.assertEqual(result.bus_V, 0)
        self.assertEqual(result.pack_A, 0)

    def test_reports_multiple_roots_and_preserves_previous_stable_branch(self):
        motor = MotorParams(1100, 1, 0, 2e-5, 1, 1)
        bus = SharedBus(ROTOR_IDS, (motor,) * 4, BatteryParams(4.5, 4))
        expected = [0.9, (4.5 - math.sqrt(4.5**2 - 16)) / 2, (4.5 + math.sqrt(4.5**2 - 16)) / 2]
        for previous, branch in ((None, 2), (0.8, 0), (3.5, 2)):
            result = solve_shared_bus([1, 0, 0, 0], [0] * 4, bus, previous_bus_V=previous)
            np.testing.assert_allclose(result.roots_V, expected, atol=1e-8, rtol=0)
            self.assertAlmostEqual(result.bus_V, expected[branch], delta=1e-8)
            self.assertLess(abs(result.residual_V), 1e-8)

    def test_nearly_tangent_roots_do_not_hide_high_branch(self):
        motor = MotorParams(1100, 1, 0, 2e-5, 1, 1)
        voc = 4 + 1e-10
        bus = SharedBus(ROTOR_IDS, (motor,) * 4, BatteryParams(voc, 4))
        delta = math.sqrt(voc**2 - 16)
        expected = [voc / 5, (voc - delta) / 2, (voc + delta) / 2]
        result = solve_shared_bus([1, 0, 0, 0], [0] * 4, bus)
        np.testing.assert_allclose(result.roots_V, expected, atol=1e-8, rtol=0)
        self.assertAlmostEqual(result.bus_V, expected[-1], delta=1e-8)

    def test_numerical_failure_has_channel_and_residual(self):
        bus = SharedBus(ROTOR_IDS, (REFERENCE,) * 4, BatteryParams(16.8, 0.015))
        with self.assertRaises(BusSolveError) as failed:
            solve_shared_bus([1] * 4, [0, 0, np.nan, 0], bus, step=17, time_s=0.017)
        self.assertEqual(failed.exception.channel, "M3")
        self.assertEqual(failed.exception.step, 17)
        self.assertEqual(failed.exception.time_s, 0.017)
        self.assertTrue(math.isinf(failed.exception.residual_V))
        unresolvable = replace(bus, battery=BatteryParams(16.8, 1e40))
        with self.assertRaises(BusSolveError) as failure:
            solve_shared_bus([1, 0, 0, 0], [0] * 4, unresolvable, step=18, time_s=0.018)
        self.assertEqual(failure.exception.channel, "shared_bus")
        self.assertEqual(failure.exception.step, 18)
        self.assertGreater(abs(failure.exception.residual_V), 1e-8)
        with self.assertRaisesRegex(ValueError, r"shape \(4,\)"):
            solve_shared_bus([1], [0] * 4, bus)

    def test_prepare_wires_reference_in_fixed_rotor_order(self):
        root = Path(__file__).resolve().parents[1]
        config = ScenarioResolver(root).resolve("hover")
        key = ("powertrain", "shared_bus")
        stubs = {item: lambda: None for item in required_capabilities(config) if item != key}
        prepared = prepare(config, root, implementations=stubs)
        self.assertIsNotNone(prepared.powertrain)
        self.assertEqual(prepared.powertrain.rotor_ids, ROTOR_IDS)
        self.assertIs(prepared.implementations[key], solve_shared_bus)
        with self.assertRaises(ValueError):
            prepared.powertrain.ke_kt.setflags(write=True)
        result = solve_shared_bus([0] * 4, [0] * 4, prepared.powertrain)
        self.assertEqual(result.bus_V, 16.8)
        np.testing.assert_array_equal(result.I_A, [0] * 4)

        def traced(duty, speed, motors):
            return solve_shared_bus(duty, speed, motors)

        wrapped = prepare(config, root, implementations={**stubs, key: traced})
        wrapped_solution = wrapped.implementations[key]([0] * 4, [0] * 4, wrapped.powertrain)
        self.assertEqual(wrapped_solution.bus_V, 16.8)
