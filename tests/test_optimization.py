import unittest

import numpy as np

from amphisim.validation.optimization import differences


class OptimizationTest(unittest.TestCase):
    def test_clock_and_missing_parameters_disqualify_archive(self):
        expected = {"clock": {"control": .001}, "sides": {"plant": 1}}
        actual = {"clock": {"control": .002}}
        self.assertEqual(set(differences(expected, actual)), {"clock.control", "sides"})

    def test_changed_frozen_input_is_rejected(self):
        import tempfile
        from pathlib import Path
        from amphisim.validation.native import verify_inputs
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").write_text("changed")
            with self.assertRaisesRegex(ValueError, "config"):
                verify_inputs(root, {"config": "old"})

    def test_sampling_retains_brackets_and_short_excursion(self):
        from amphisim.validation.resampling import replay
        t = np.arange(7.)
        heights = np.array([[-1, 0, 0, 1, 1, 1, 1], [-1, -1, 0, -1, -1, -1, -1],
                            [-1, -1, -1, 1, -1, -1, -1], [-1, -1, -1, -1, -1, 1, 1]]).T
        rows = replay(t, heights, ("a", "b", "c", "d"), "local")
        self.assertEqual([(r["rotor_id"], r["time_s"]) for r in rows["native"]],
                         [("a", 1.), ("c", 2.5), ("c", 3.5), ("d", 4.5)])
        self.assertEqual(rows["native"][0]["indices"], [0, 3])
        self.assertEqual([r["rotor_id"] for r in rows["even"]], ["a", "d"])
        self.assertEqual([r["direction"] for r in rows["odd"] if r["rotor_id"] == "c"],
                         ["exit", "entry"])

    def test_still_sine(self):
        from amphisim.validation.resampling import replay
        t = np.arange(.125, 2., .25)
        events = replay(t, np.sin(2*np.pi*t[:, None]), ("rotor",), "background")
        np.testing.assert_allclose([r["time_s"] for r in events["native"]], [.5, 1., 1.5])

    def test_impulses_keep_one_sided_and_overlapping_windows(self):
        from amphisim.validation.divergence import event_windows
        t = np.linspace(0, 1, 101)
        h = {"t": t, "T": np.ones((101, 1)), "Q": np.zeros((101, 1))}
        rows = event_windows((h, h), ("a",), ("a", "local"),
                             [{("exit", 1): .35, ("entry", 1): .4}, {("exit", 1): .351}])
        self.assertTrue(rows[0]["coarse"]["overlaps"])
        self.assertAlmostEqual(rows[1]["coarse"]["T"], .2)
        self.assertIsNone(rows[1]["fine"])
        self.assertIsNone(rows[1]["comparison"])
        self.assertTrue(rows[0]["comparison"]["Q"]["stable"])

    def test_historical_mismatch_is_dated_by_first_known_event(self):
        import json
        import tempfile
        from pathlib import Path
        from amphisim.validation.native import historical_check
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            report = {"settings": {}, "checks": {}, "metrics": {
                "crossings": {"background": {"M2": [{"time_s": 4.1}, {"time_s": 4.2}]}}}}
            path.write_text(json.dumps(report))
            report["metrics"]["crossings"]["background"]["M2"].pop()
            change = historical_check(report, path)["first_difference"]
            self.assertEqual(change["earliest_known_input_or_event_s"], 4.2)
