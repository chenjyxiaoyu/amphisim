from pathlib import Path
from dataclasses import replace
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.frames import quaternion_from_zyx
from amphisim.core.types import Reference
from amphisim.simulation.run import simulate
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step

ROOT = Path(__file__).resolve().parents[1]


def model_for(dt_s=0.001, period_s=None, duration_s=0.008):
    config = ScenarioResolver(ROOT).resolve("hover", {"dt": dt_s, "duration": duration_s},
        {} if period_s is None else {"timing": {"control_period_s": period_s}})
    return prepare(config, ROOT)


class PIDHoverTests(unittest.TestCase):
    def test_zero_error_reproduces_trim_and_updates_first_step(self):
        model = model_for()
        state, _ = initialize(model)
        view, candidate = step(model, state, None, Workspace(), advance=True)
        self.assertTrue(view.control_updated)
        np.testing.assert_allclose(view.duty, state.duty, atol=1e-8, rtol=0)
        self.assertEqual(candidate.height_integral_m_s, 0)

    def test_reference_step_and_attitude_feedback_direction(self):
        model = model_for()
        state, _ = initialize(model)
        above = Reference(0, [0, 0, 0.5], [0, 0, 0], 0)
        view, _ = step(model, state, above, Workspace(), advance=True)
        np.testing.assert_array_less(state.duty, view.duty)
        np.testing.assert_allclose(view.propeller.T_N, 3.4323275, atol=1e-10, rtol=0)
        tilted = replace(state, body=replace(state.body, quaternion_wxyz=quaternion_from_zyx(0.05, 0, 0)))
        view, _ = step(model, tilted, None, Workspace(), advance=True)
        self.assertLess(view.duty[0], view.duty[2])
        self.assertLess(view.duty[1], view.duty[3])

    def test_integral_clamp_and_command_saturation(self):
        model = model_for()
        state, _ = initialize(model)
        state = replace(state, height_integral_m_s=0.9999)
        above = Reference(0, [0, 0, 100], [0, 0, 0], 0)
        view, candidate = step(model, state, above, Workspace(), advance=True)
        self.assertEqual(candidate.height_integral_m_s, 1)
        self.assertTrue(view.control_command.limited.all())
        self.assertTrue(np.all((view.duty >= 0) & (view.duty <= 1)))
        self.assertTrue(np.all(view.electrical.bus.I_A <= 30))
        below = Reference(0, [0, 0, -100], [0, 0, 0], 0)
        state = replace(state, height_integral_m_s=-0.9999)
        view, candidate = step(model, state, below, Workspace(), advance=True)
        self.assertEqual(candidate.height_integral_m_s, -1)
        np.testing.assert_array_equal(view.duty, [0] * 4)

    def test_control_timestamp_stride_and_held_duty(self):
        for dt, period, stride in ((0.001, None, 1), (0.002, 0.002, 1),
                                   (0.001, 0.002, 2), (0.0005, 0.002, 4)):
            with self.subTest(dt=dt, period=period):
                model = model_for(dt, period)
                state, _ = initialize(model)
                body = state.body
                workspace = Workspace()
                self.assertEqual(model.clock.control_stride, stride)
                actual_period = dt if period is None else period
                for k in range(2 * stride):
                    # Keep the tracking error fixed to verify each individual integral update.
                    state = replace(state, body=body)
                    reference = Reference(k * dt, [0, 0, 0.5], [0, 0, 0], 0)
                    view, candidate = step(model, state, reference, workspace, advance=True)
                    self.assertEqual(view.control_updated, k % stride == 0)
                    increment = (0.1 * actual_period) if view.control_updated else 0
                    self.assertAlmostEqual(candidate.height_integral_m_s - state.height_integral_m_s,
                                           increment, places=15)
                    if not view.control_updated:
                        np.testing.assert_array_equal(view.duty, state.duty)
                    state = candidate
                terminal = replace(state, step=model.clock.intervals)
                ref = Reference(model.clock.time_s(terminal.step), [0, 0, 0.5], [0, 0, 0], 0)
                _, unchanged = step(model, terminal, ref, workspace, advance=False)
                self.assertIs(unchanged, terminal)
        with self.assertRaisesRegex(ValueError, "integer multiple"):
            model_for(0.002, 0.003)

    def test_disturbed_hover_recovers_with_the_normal_run_entry(self):
        config = ScenarioResolver(ROOT).resolve("hover", {"duration": 1.5}, {
            "pulse_start_s": 0.1, "pulse_duration_s": 0.15, "pulse_roll_Nm": 0.025,
        })
        result = simulate(prepare(config, ROOT))
        self.assertEqual(result.status, "complete", result.report.failure)
        roll_sine = np.abs(result.history["quaternion_wxyz"][:, 1])
        self.assertGreater(roll_sine.max(), 0.003)
        self.assertLess(roll_sine[-1], 0.1 * roll_sine.max())
        self.assertLess(np.max(np.abs(result.history["position_world_m"][:, 2] - 0.4)), 0.025)

    def test_registered_pid_is_bound_and_hover_rejects_a_nonconstant_scenario(self):
        from amphisim.control.controller import AirPID

        calls = []

        def traced(controller, observation, reference, integral, dt_s):
            calls.append((reference.t_s, dt_s))
            return AirPID.compute(controller, observation, reference, integral, dt_s)

        resolver = ScenarioResolver(ROOT)
        with self.assertRaisesRegex(ValueError, "displacement sign conflicts"):
            resolver.resolve("hover", overrides={"reference": {"target_z_m": 0.8, "reference_start_s": 1}})
        config = resolver.resolve("hover", {"duration": 0.008})
        model = prepare(config, ROOT, implementations={("control_mode", "air_pid"): traced})
        state, _ = initialize(model)
        step(model, state, None, Workspace(), advance=True)
        self.assertEqual(calls, [(0.0, 0.001)])

    def test_asymmetric_saturated_command_remains_feasible(self):
        model = model_for()
        state, _ = initialize(model)
        tilted = replace(state, body=replace(state.body, quaternion_wxyz=quaternion_from_zyx(0.4, 0, 0)))
        ref = Reference(0, [0, 0, 2], [0, 0, 0], 1)
        view, _ = step(model, tilted, ref, Workspace(), advance=True)
        self.assertTrue(view.control_command.limited.any())
        self.assertGreater(np.ptp(view.duty), 0.01)
        self.assertTrue(np.all((view.duty >= 0) & (view.duty <= 1)))
        self.assertTrue(np.all(view.electrical.bus.I_A <= 30))
        self.assertEqual(model.manifest()["active_capabilities"]["allocation"], "air_pid_bounded")
