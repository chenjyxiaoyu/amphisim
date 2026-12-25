"""C04 control timing through normal simulation entry points."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.recording import Recorder
from amphisim.simulation.build import bind_clocks, prepare
from amphisim.simulation.clocks import ClockSensor
from amphisim.simulation.run import simulate
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step

ROOT = Path(__file__).resolve().parents[1]


def research(mode="hold_example", **overrides):
    return prepare(ScenarioResolver(ROOT).resolve("hover", overrides={
        "control_protocol": "research_v1", "control_mode": mode,
        "timing": {"duration_s": .008, "control_period_s": .004},
        "limited_sensor": {"period_s": .002, "delay_s": .001, "max_age_s": .008},
        **overrides,
    }), ROOT)


class DispatchTests(unittest.TestCase):
    def test_delayed_multirate_equal_reissue_and_final_sample(self):
        model = research()
        state, _ = initialize(model)
        workspace = Workspace()
        held = tuple(state.duty)
        observed = []
        for index in range(9):
            view, following = step(model, state, None, workspace, advance=index < 8)
            if view.control_updated:
                observed.append((index, view.control_frame.shaft_time.sampled_s,
                                 view.control_frame.reference.t_s))
            self.assertEqual(tuple(view.duty), held)
            if index == 8:
                self.assertFalse(view.has_interval)
                self.assertIs(following, state)
                self.assertEqual(view.control_decision.next_state, 2)
                self.assertEqual(state.dispatch.controller_state, 1)
            state = following
        self.assertEqual(observed, [(4, .002, .004), (8, .006, .008)])

    def test_async_channel_times_reuse_and_freshness(self):
        model = bind_clocks(research(timing={"duration_s": .012}),
                            ClockSensor(delay_s=.001, max_age_s=.010))
        result = simulate(model)
        self.assertEqual(result.status, "complete")
        history = result.history
        np.testing.assert_array_equal(history["control_updated"], [False] + [True] * 12)
        np.testing.assert_allclose(history["measurement_sampled_s"][7], [0., .006, .006], atol=1e-12)
        np.testing.assert_allclose(history["measurement_arrived_s"][7], [.001, .007, .007], atol=1e-12)
        np.testing.assert_allclose(history["measurement_sampled_s"][10], [0., .006, .009], atol=1e-12)
        np.testing.assert_allclose(history["measurement_sampled_s"][11], [.010, .006, .010], atol=1e-12)
        self.assertFalse(history["control_has_interval"][-1])

        expiring = bind_clocks(research(timing={"duration_s": .012}),
                               ClockSensor(delay_s=.001, max_age_s=.009))
        failed = simulate(expiring)
        self.assertEqual(failed.last_valid_step, 9)
        self.assertEqual(failed.report.failure.step, 10)
        self.assertIn("imu expired", failed.report.failure.message)
        self.assertEqual(failed.history.sample_count, 10)
        with self.assertRaisesRegex(ValueError, "integer multiple"):
            research(timing={"duration_s": .008, "control_period_s": .0015})

    def test_research_pid_and_load_aware_on_dry_and_wet_plant(self):
        for scene in ("hover", "still_exit"):
            for mode in ("pid", "load_aware"):
                for contact in ("hub_curve", "disk_shallow"):
                    with self.subTest(scene=scene, mode=mode, contact=contact):
                        settings = {
                            "control_protocol": "research_v1", "control_mode": mode,
                            "contact_model": contact, "timing": {"duration_s": .008},
                        }
                        if scene == "still_exit":
                            settings["reference"] = {"reference_start_s": .002,
                                                     "reference_duration_s": .006, "target_z_m": -.3999}
                        model = prepare(ScenarioResolver(ROOT).resolve(scene, overrides=settings), ROOT)
                        result = simulate(model)
                        self.assertEqual(result.status, "complete", result.report.failure)
                        np.testing.assert_array_equal(result.history["control_updated"], [True] * 9)
                        self.assertEqual(result.manifest["controller_id"], mode)
                        self.assertEqual(result.manifest["control_identity"]["rotor_ids"], ["M1", "M2", "M3", "M4"])
                        np.testing.assert_array_equal(result.history["duty"].shape, (9, 4))
                        expected = model.propeller_map.lookup(result.history["rpm"][0], "air")
                        if scene == "hover":
                            np.testing.assert_allclose(result.history["T"][0], expected.T_N, rtol=1e-12)
                            np.testing.assert_allclose(result.history["Q"][0], expected.Q_Nm, rtol=1e-12)

    def test_same_interval_uses_new_duty_and_committed_shaft_speed(self):
        from amphisim.core.control_port import Decision
        from amphisim.motor import advance

        class ZeroDuty:
            def initial_state(self, initial_duty, start_s):
                return 0

            def compute(self, frame, state):
                return Decision([0.] * 4, state + 1)

        model = research(timing={"duration_s": .002}, limited_sensor={})
        model = replace(model, control=replace(model.control, algorithm=ZeroDuty()))
        state, _ = initialize(model)
        view, following = step(model, state, None, Workspace(), advance=True)
        self.assertTrue(np.all(state.duty > 0))
        np.testing.assert_array_equal(view.duty, np.zeros(4))
        same_interval = advance(view.duty, state.shaft_speed_radps, view.propeller.Q_Nm,
                                model.clock.dt_s, model.powertrain, model.shaft_layout,
                                previous_bus_V=state.previous_bus_V, step=0, time_s=0.)
        np.testing.assert_array_equal(following.shaft_speed_radps, same_interval.shaft.omega_next_radps)
        np.testing.assert_allclose(view.propeller.T_N, model.propeller_map.lookup(
            state.shaft_speed_radps * (60 / (2 * np.pi)), "air").T_N)

    def test_failures_before_and_after_commit(self):
        from amphisim.core.control_port import Decision

        class FailingPolicy:
            def initial_state(self, initial_duty, start_s):
                return 0

            def compute(self, frame, state):
                if frame.now_s == .002:
                    raise ValueError("injected control failure")
                return Decision(frame.held_duty, state + 1)

        class FailingRecorder(Recorder):
            def write(self, index, row, ids):
                super().write(index, row, ids)
                if index == 2:
                    raise OSError("injected write failure after write")

        model = research(timing={"duration_s": .008}, limited_sensor={})

        def body(*args, **kwargs):
            if kwargs["step"] == 2:
                raise ArithmeticError("injected physics failure")
            return model.body_solver(*args, **kwargs)

        def sample(view):
            if view.current.step == 2:
                raise RuntimeError("injected sample callback failure")

        def progress(done, total):
            if done == 3:
                raise RuntimeError("injected progress callback failure")

        def checkpoint(mark):
            if mark.state.step == 3:
                raise OSError("injected checkpoint callback failure")

        cases = [
            ("step", 1, replace(model, control=replace(model.control, algorithm=FailingPolicy())), {}),
            ("step", 1, replace(model, body_solver=body), {}),
            ("record", 1, model, {"recorder_factory": FailingRecorder}),
            ("record", 1, model, {"on_sample": sample}),
            ("progress", 2, model, {"progress": progress}),
            ("checkpoint", 2, model, {"on_checkpoint": checkpoint}),
        ]
        full = simulate(model)
        for phase, last, bound, kwargs in cases:
            with self.subTest(phase=phase, options=list(kwargs)):
                result = simulate(bound, **kwargs)
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.report.failure.phase, phase)
                self.assertEqual(result.last_valid_step, last)
                self.assertEqual(result.history.sample_count, last + 1)
                self.assertEqual(result.final_state.step, last + 1)
                self.assertEqual(result.final_state.dispatch.controller_state, last + 1)
                continued = simulate(model, resume=result.checkpoint)
                self.assertEqual(continued.status, "complete")
                self.assertEqual(continued.manifest["first_sample_step"], last + 1)
                np.testing.assert_array_equal(continued.history["duty"], full.history["duty"][last + 1:])
                self.assertEqual(continued.final_state.dispatch.controller_state,
                                 full.final_state.dispatch.controller_state)

    def test_legacy_async_channel_columns_and_changed_hold_time(self):
        from amphisim.core.types import Reference

        scenario = ScenarioResolver(ROOT).resolve("still_exit", overrides={
            "control_mode": "load_aware", "timing": {"duration_s": .012},
            "reference": {"reference_start_s": .001, "reference_duration_s": .011, "target_z_m": -.3999},
        })
        model = bind_clocks(prepare(scenario, ROOT), ClockSensor(delay_s=.001))
        result = simulate(model)
        self.assertEqual(result.status, "complete")
        np.testing.assert_allclose(result.history["measurement_sampled_s"][7], [0., .006, .006])

        model = prepare(ScenarioResolver(ROOT).resolve("hover"), ROOT)
        state, _ = initialize(model)
        workspace = Workspace()
        _, state = step(model, state, None, workspace, advance=True)
        ref = Reference(.001, [0., 0., .41], [0., 0., 0.], 0.)
        view, _ = step(model, state, ref, workspace, advance=True)
        self.assertTrue(view.control_updated)
        self.assertNotEqual(tuple(view.duty), tuple(state.duty))
        self.assertEqual(view.held_since_s, .001)
