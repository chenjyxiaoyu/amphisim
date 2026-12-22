from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.recording import Recorder
from amphisim.simulation.build import prepare
from amphisim.simulation.run import simulate


class RunRecorderTests(unittest.TestCase):
    def model(self):
        root = Path(__file__).resolve().parents[1]
        return prepare(ScenarioResolver(root).resolve("hover", {"duration": 0.003}), root, fixed_duty=True)

    def test_records_four_samples_for_three_intervals(self):
        progress = []
        result = simulate(self.model(), progress=lambda done, total: progress.append((done, total)))
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.last_valid_step, 3)
        self.assertEqual(result.final_state.step, 3)
        self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
        np.testing.assert_array_equal(result.history["t"], [0, 0.001, 0.002, 0.003])

    def test_history_rebuilds_loads_and_is_independent(self):
        model = self.model()
        first = simulate(model)
        second = simulate(model)
        history = first.history
        active = history["active_terms"][..., None]
        for terms, total in (("force_terms_world_N", "force_world_N"),
                             ("moment_terms_body_Nm", "torque_body_Nm")):
            np.testing.assert_allclose((history[terms] * active).sum(axis=1), history[total],
                                       atol=1e-12, rtol=0)
        self.assertEqual(history.term_ids, ("rotor.M1", "rotor.M2", "rotor.M3", "rotor.M4", "damping", "pulse"))
        descriptor = first.manifest["history"]["fields"]["force_terms_world_N"]
        self.assertEqual(descriptor["unit"], "N")
        self.assertEqual(descriptor["axis"], "sample")
        self.assertEqual(descriptor["shape"], [4, 6, 3])
        self.assertEqual(history.planned_bytes, sum(array.nbytes for array in history.arrays.values()))
        np.testing.assert_array_equal(history["T"], second.history["T"])
        self.assertFalse(np.shares_memory(history["T"], second.history["T"]))
        with self.assertRaises(ValueError):
            history["T"].setflags(write=True)

    def test_cancellation_stops_at_committed_prefix(self):
        completed = []
        model = self.model()
        result = simulate(model, progress=lambda done, total: completed.append(done),
                          cancelled=lambda: len(completed) == 2)
        self.assertEqual(result.status, "cancelled")
        self.assertIsNone(result.report.failure)
        self.assertEqual(completed, [1, 2])
        self.assertEqual(result.last_valid_step, 1)
        self.assertEqual(result.final_state.step, 2)
        np.testing.assert_array_equal(result.history["t"], [0, 0.001])
        at_start = simulate(model, cancelled=lambda: True)
        self.assertEqual(at_start.status, "cancelled")
        self.assertIsNone(at_start.last_valid_step)
        self.assertEqual(at_start.final_state.step, 0)
        self.assertEqual(at_start.history.sample_count, 0)

    def test_failed_write_cannot_commit_even_if_the_recorder_copied_the_row(self):
        class FailingRecorder(Recorder):
            def write(self, index, row, term_ids):
                super().write(index, row, term_ids)
                if index == 2:
                    raise OSError("injected write failure")

        progress = []
        model = self.model()
        result = simulate(model, recorder_factory=FailingRecorder,
                          progress=lambda done, total: progress.append(done))
        self.assertEqual(result.status, "failed")
        self.assertEqual(progress, [1, 2])
        self.assertEqual(result.last_valid_step, 1)
        self.assertEqual(result.final_state.step, 2)
        np.testing.assert_array_equal(result.history["t"], [0, 0.001])
        failure = result.report.failure
        self.assertEqual((failure.phase, failure.step, failure.time_s), ("record", 2, 0.002))
        self.assertEqual(failure.error_type, "OSError")
        expected = simulate(model, cancelled=iter([False, False, True]).__next__)
        np.testing.assert_array_equal(result.final_state.shaft_speed_radps, expected.final_state.shaft_speed_radps)
        np.testing.assert_array_equal(result.final_state.body.position_W, expected.final_state.body.position_W)

    def test_recording_off_preserves_state_rng_and_reports_performance(self):
        model = self.model()

        def forbidden_recorder(_):
            self.fail("record=False allocated a recorder")

        before = np.random.get_state()
        enabled = simulate(model)
        disabled = simulate(model, record=False, recorder_factory=forbidden_recorder)
        after = np.random.get_state()
        self.assertIsNone(disabled.history)
        self.assertEqual((disabled.status, disabled.last_valid_step), ("complete", 3))
        np.testing.assert_array_equal(enabled.final_state.body.position_W, disabled.final_state.body.position_W)
        np.testing.assert_array_equal(enabled.final_state.body.quaternion_wxyz, disabled.final_state.body.quaternion_wxyz)
        np.testing.assert_array_equal(enabled.final_state.shaft_speed_radps, disabled.final_state.shaft_speed_radps)
        self.assertEqual(enabled.final_state.previous_bus_V, disabled.final_state.previous_bus_V)
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:4], after[2:4])
        for phase in ("initialize", "step", "record", "commit", "history", "total"):
            self.assertGreater(enabled.report.phase_ns[phase], 0)
        self.assertEqual(disabled.report.phase_ns["record"], 0)
        self.assertGreater(enabled.report.peak_rss_bytes, 0)
