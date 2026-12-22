from pathlib import Path
from dataclasses import replace
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.types import Reference
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import StepError, Workspace, step

ROOT = Path(__file__).resolve().parents[1]


def prepare_fixed_hover():
    config = ScenarioResolver(ROOT).resolve("hover", {"duration": 0.003})
    return prepare(config, ROOT, fixed_duty=True)


class StepContractTests(unittest.TestCase):
    def test_three_intervals_and_read_only_final_sample(self):
        model = prepare_fixed_hover()
        state, _ = initialize(model)
        workspace = Workspace()
        samples = []
        for index in range(4):
            view, candidate = step(model, state, None, workspace, advance=index < 3)
            self.assertIs(view.current, state)
            samples.append(view.t_s)
            if index < 3:
                self.assertEqual(candidate.step, state.step + 1)
            else:
                self.assertIs(candidate, state)
                self.assertIsNone(view.body_solution.next_body)
            state = candidate
        np.testing.assert_array_equal(samples, [0, 0.001, 0.002, 0.003])
        np.testing.assert_allclose(state.body.position_W, [0, 0, 0.4], atol=1e-10, rtol=0)

    def test_repeatability_and_sample_lifetime_across_workspaces(self):
        model = prepare_fixed_hover()
        state, _ = initialize(model)
        first_workspace, second_workspace = Workspace(), Workspace()
        first, first_next = step(model, state, None, first_workspace, advance=True)
        repeat, repeat_next = step(model, state, None, first_workspace, advance=True)
        np.testing.assert_array_equal(first.body_solution.equation_rhs, repeat.body_solution.equation_rhs)
        np.testing.assert_array_equal(first.electrical.bus.I_A, repeat.electrical.bus.I_A)
        np.testing.assert_array_equal(first_next.shaft_speed_radps, repeat_next.shaft_speed_radps)
        np.testing.assert_array_equal(first_next.body.position_W, repeat_next.body.position_W)

        other_state = replace(state, shaft_speed_radps=[300, 400, 500, 600])
        other, other_next = step(model, other_state, None, second_workspace, advance=True)
        expected = model.propeller_map.lookup(other_state.shaft_speed_radps * 60 / (2 * np.pi), "air")
        np.testing.assert_allclose(other.propeller.T_N, expected.T_N, atol=1e-12, rtol=0)
        self.assertFalse(np.shares_memory(first.propeller.rpm_used, other.propeller.rpm_used))
        self.assertFalse(np.shares_memory(first_next.shaft_speed_radps, other_next.shaft_speed_radps))
        step(model, other_state, None, first_workspace, advance=True)
        np.testing.assert_array_equal(first.propeller.rpm_used, repeat.propeller.rpm_used)
        np.testing.assert_allclose(first.propeller.T_N, 3.4323275, atol=1e-12, rtol=0)

    def test_current_command_changes_next_speed_and_not_current_propeller_load(self):
        model = prepare_fixed_hover()
        state, _ = initialize(model)
        workspace = Workspace()
        nominal, nominal_next = step(model, state, None, workspace, advance=True)
        cutoff_state = replace(state, duty=[0, *state.duty[1:]])
        cutoff, cutoff_next = step(model, cutoff_state, None, workspace, advance=True)
        np.testing.assert_array_equal(cutoff.propeller.T_N, nominal.propeller.T_N)
        np.testing.assert_array_equal(cutoff.propeller.Q_Nm, nominal.propeller.Q_Nm)
        np.testing.assert_array_equal(cutoff.observation.shaft_speed_radps, state.shaft_speed_radps)
        self.assertLess(cutoff_next.shaft_speed_radps[0], nominal_next.shaft_speed_radps[0])
        self.assertEqual(cutoff.electrical.bus.I_A[0], 0)
        next_view, _ = step(model, cutoff_next, None, workspace, advance=False)
        self.assertLess(next_view.propeller.T_N[0], cutoff.propeller.T_N[0])

    def test_numeric_stages_and_recording_handoff_use_one_time(self):
        model = prepare_fixed_hover()
        state, _ = initialize(model)
        state = replace(state, step=1, duty=[0, *state.duty[1:]])
        reference = Reference(0.001, [0, 0, 0.4], [0, 0, 0], 0.0)
        trace = []

        def traced(name, fn):
            def call(*args, **kwargs):
                trace.append(name)
                if name == "hull":
                    self.assertEqual(args[0], reference.t_s)
                if name in {"bus", "body"}:
                    self.assertEqual(kwargs["step"], state.step)
                if name == "bus":
                    self.assertEqual(kwargs["time_s"], reference.t_s)
                    np.testing.assert_array_equal(args[1], state.shaft_speed_radps)
                if name == "body":
                    np.testing.assert_allclose(args[2].force_W, [0, 0, 13.72931], atol=1e-12)
                return fn(*args, **kwargs)
            return call

        bindings = model.fixed_step
        traced_model = replace(model, fixed_step=replace(
            bindings, lookup_air=traced("propeller", bindings.lookup_air),
            observe=traced("observation", bindings.observe), command=traced("command", bindings.command),
            solve_bus=traced("bus", bindings.solve_bus),
        ), pulse_load=traced("hull", model.pulse_load),
            body_solver=traced("body", model.body_solver))
        view, candidate = step(traced_model, state, reference, Workspace(), advance=True)
        self.assertEqual(trace, ["propeller", "hull", "observation", "command", "bus", "body"])
        self.assertFalse(any(key[0] == "water_surface.mode" for key in model.implementations))
        self.assertIs(view.reference, reference)
        self.assertEqual(view.t_s, 0.001)
        self.assertEqual(view.current.step, 1)
        self.assertEqual(candidate.step, 2)
        np.testing.assert_allclose(view.kinematics.hub_W[:, 2], 0.48, atol=1e-12)
        reconstructed = np.zeros(6)
        for terms in view.loads.terms:
            reconstructed += np.r_[terms.force_W[terms.adopted].sum(axis=0),
                                   terms.moment_B[terms.adopted].sum(axis=0)]
        np.testing.assert_allclose(reconstructed, np.r_[view.loads.force_W, view.loads.moment_B], atol=1e-12)
        np.testing.assert_allclose(view.body_solution.equation_rhs, reconstructed - [0, 0, 13.72931, 0, 0, 0],
                                   atol=1e-12)

    def test_sample_only_and_failed_step_preserve_state_clock_and_rng(self):
        model = prepare_fixed_hover()
        initial, _ = initialize(model)
        terminal = replace(initial, step=3, duty=[0, *initial.duty[1:]])
        before_rng = np.random.get_state()
        view, unchanged = step(model, terminal, None, Workspace(), advance=False)
        after_rng = np.random.get_state()
        self.assertIs(unchanged, terminal)
        self.assertEqual(unchanged.step, 3)
        self.assertEqual(unchanged.previous_bus_V, initial.previous_bus_V)
        self.assertIs(unchanged.wet_reference_valid, terminal.wet_reference_valid)
        self.assertLess(view.electrical.shaft.omega_next_radps[0], terminal.shaft_speed_radps[0])
        self.assertEqual(before_rng[0], after_rng[0])
        np.testing.assert_array_equal(before_rng[1], after_rng[1])
        self.assertEqual(before_rng[2:4], after_rng[2:4])
        with self.assertRaisesRegex(ValueError, "final sample"):
            step(model, terminal, None, Workspace(), advance=True)

        source = model.fixed_step.solve_bus

        def unverified_bus(*args, **kwargs):
            return replace(source(*args, **kwargs), residual_V=0.1)

        broken = replace(model, fixed_step=replace(model.fixed_step, solve_bus=unverified_bus))
        with self.assertRaises(StepError) as failed:
            step(broken, initial, None, Workspace(), advance=True)
        self.assertEqual((failed.exception.step, failed.exception.time_s, failed.exception.channel),
                         (0, 0.0, "shared_bus"))
        self.assertEqual(initial.step, 0)
        np.testing.assert_allclose(initial.shaft_speed_radps, terminal.shaft_speed_radps, atol=0, rtol=0)

    def test_fixed_duty_does_not_select_wet_or_closed_loop_control(self):
        config = ScenarioResolver(ROOT).resolve("near_water_hover")
        with self.assertRaisesRegex(ValueError, "dry-air"):
            prepare(config, ROOT, fixed_duty=True)
        model = prepare_fixed_hover()
        active = model.manifest()["active_capabilities"]
        self.assertEqual(active["control_mode"], "fixed_duty")
        self.assertEqual(model.manifest()["scenario"]["control_mode"], "pid")
        self.assertNotIn("recording.level", active)

    def test_builder_binds_selected_rigid_body_implementation(self):
        from amphisim.backends.numpy_backend import solve

        calls = []

        def instrumented(*args, **kwargs):
            calls.append((kwargs["mode"], kwargs["step"], kwargs["advance"]))
            return solve(*args, **kwargs)

        config = ScenarioResolver(ROOT).resolve("hover", {"duration": 0.003},
                                               {"motion_mode": "locked"})
        model = prepare(config, ROOT, fixed_duty=True,
                        implementations={("rigid_body", "numpy"): instrumented})
        state, _ = initialize(model)
        _, _ = step(model, state, None, Workspace(), advance=True)
        self.assertEqual(calls, [("locked", 0, True)])

    def test_custom_lookup_cannot_publish_reused_workspace(self):
        base = prepare_fixed_hover()
        committed, report = initialize(base)

        def lookup(_table, rpm, medium):
            return replace(base.propeller_map.lookup(rpm, medium), rpm_used=rpm)

        config = ScenarioResolver(ROOT).resolve("hover", {"duration": 0.003})
        model = prepare(config, ROOT, fixed_duty=True, implementations={
            ("static_map", "tabulated"): lookup,
            ("trim", "air_symmetric"): lambda _model: (committed, report),
        })
        workspace = Workspace()
        original, _ = step(model, committed, None, workspace, advance=False)
        saved = original.propeller.rpm_used.copy()
        later, _ = step(model, replace(committed, shaft_speed_radps=[300, 400, 500, 600]),
                        None, workspace, advance=False)
        np.testing.assert_array_equal(original.propeller.rpm_used, saved)
        self.assertFalse(np.shares_memory(original.propeller.rpm_used, later.propeller.rpm_used))

    def test_rejects_invalid_body_candidate_before_returning_it(self):
        from amphisim.backends.numpy_backend import solve

        def invalid_candidate(*args, **kwargs):
            result = solve(*args, **kwargs)
            return replace(result, next_body=replace(result.next_body, position_W=[np.nan, 0, 0]))

        config = ScenarioResolver(ROOT).resolve("hover", {"duration": 0.003})
        model = prepare(config, ROOT, fixed_duty=True,
                        implementations={("rigid_body", "numpy"): invalid_candidate})
        state, _ = initialize(model)
        state = replace(state, step=1)
        with self.assertRaises(StepError) as failed:
            step(model, state, None, Workspace(), advance=True)
        self.assertEqual((failed.exception.step, failed.exception.time_s, failed.exception.channel),
                         (1, 0.001, "body_candidate"))
        np.testing.assert_array_equal(state.body.position_W, [0, 0, 0.4])
        malformed = replace(state, body=replace(state.body, quaternion_wxyz=[0] * 4))
        with self.assertRaises(StepError) as failed:
            step(model, malformed, None, Workspace(), advance=True)
        self.assertEqual(failed.exception.channel, "body_state")
