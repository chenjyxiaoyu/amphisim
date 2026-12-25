"""Batch contracts for classifications, independent workers and committed resume."""

import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import numpy as np

from amphisim.results.reader import open_archive
from amphisim.results.trajectory import trajectory_statistics
from amphisim.simulation.batch import classify_trial, run_batch, summarize
from amphisim.visualization.batch import render_statistics


ROOT = Path(__file__).resolve().parents[1]
PATCH = {
    "timing": {"duration_s": .05},
    "reference": {"reference_start_s": 0., "reference_duration_s": .02},
}


class BatchWaveTests(unittest.TestCase):
    def test_serial_parallel_resume_and_seed_validation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)

            def run(name, seeds=(15, 9, 31), **options):
                return run_batch("spectrum_coupled_exit", seeds, root / name, resource_root=ROOT,
                                 overrides=PATCH, **options)

            for seeds in ((), (1, 1), (-1,), (True,), (2**32,)):
                with self.assertRaisesRegex(ValueError, "uint32"):
                    run("bad", seeds)
            serial = run("serial")
            parallel = run("parallel", workers=2)
            self.assertEqual(serial["counts"], parallel["counts"])
            self.assertEqual(serial["counts"]["insufficient_observation"], 3)
            self.assertIsNone(serial["stable_rate"])
            for i, seed in enumerate((15, 9, 31), 1):
                name = f"trial_{i:04d}"
                a, b = (open_archive(root / mode / name) for mode in ("serial", "parallel"))
                self.assertEqual(a.config["wave_components"]["seed"], seed)
                self.assertEqual(a.config["wave_components"], b.config["wave_components"])
                for key in a.history:
                    np.testing.assert_array_equal(a.history[key], b.history[key], err_msg=key)
            stop = Event()
            interrupted = run("resume", workers=2,
                              progress=lambda row: stop.set() if row["outcome"] != "incomplete" else None,
                              cancelled=stop.is_set)
            self.assertGreaterEqual(interrupted["counts"]["incomplete"], 1)
            self.assertEqual(interrupted["counts"]["program_error"], 0)
            self.assertEqual(interrupted["counts"]["io_error"], 0)
            first = interrupted["performance"]["completion_order"][0]
            committed = root / "resume" / f"trial_{first:04d}" / "trial.json"
            before = committed.stat().st_mtime_ns
            with self.assertRaisesRegex(ValueError, "seed mapping"):
                run("resume", (9, 15, 31), resume=True)
            resumed = run("resume", workers=2, resume=True)
            self.assertEqual(resumed["counts"], serial["counts"])
            self.assertEqual(resumed["performance"]["trials_reused"], 3 - interrupted["counts"]["incomplete"], interrupted)
            self.assertEqual(before, committed.stat().st_mtime_ns)
            with np.load(root / "resume/trajectory_statistics.npz", allow_pickle=False) as a, np.load(
                    root / "serial/trajectory_statistics.npz", allow_pickle=False) as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
                np.testing.assert_array_equal(a["trial_numbers"], [1, 2, 3])
            render_statistics(root / "resume", root / "statistics.png")
            self.assertGreater((root / "statistics.png").stat().st_size, 1000)

    def test_reject_zero_and_injected_wave_components_before_reserving_output(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            copytree(ROOT / "configs", root / "configs")
            environment = root / "configs/environments/finite_depth_spectrum.json"
            original = json.loads(environment.read_text())
            fixture = json.loads((ROOT / "data/spectrum_48_seed15.json").read_text())
            fields = ("omega_radps", "amplitude_m", "phase_rad", "wavevector_radpm")
            for water in ({"significant_height_m": 0.}, {"components": {key: fixture[key] for key in fields}}):
                updated = {**original, "water_surface": {**original["water_surface"], **water}}
                environment.write_text(json.dumps(updated))
                with self.assertRaisesRegex(ValueError, "positive|significant_height"):
                    run_batch("spectrum_coupled_exit", (15,), root / "attempt", resource_root=root)
                self.assertFalse((root / "attempt").exists())

    def test_all_trial_classifications_and_denominators(self):
        complete = {"status": "complete"}
        healthy = {"checks": {"numerical_health": True}}
        rows = [
            classify_trial(complete, {**healthy, "stability": "passed", "passed": True}),
            classify_trial(complete, {**healthy, "stability": "failed", "passed": False}),
            classify_trial(complete, {"checks": {"numerical_health": False}}),
            classify_trial(complete, {**healthy, "stability": "insufficient_window"}),
            classify_trial({"status": "cancelled"}, {}),
            classify_trial({"status": "failed", "failure": {"phase": "step", "error_type": "TypeError"}}, {}),
            classify_trial({"status": "failed", "failure": {"phase": "archive", "error_type": "OSError"}}, {}),
        ]
        self.assertEqual(rows, ["success", "unstable", "diverged", "insufficient_observation", "incomplete", "program_error", "io_error"])
        summary = summarize([{"outcome": key} for key in rows])
        self.assertEqual(summary["stable_rate"], .5)
        self.assertEqual(summary["all_trial_success_fraction"], 1/7)
        self.assertAlmostEqual(summary["stable_rate_ci95"][0], .0945312, places=7)

    def test_first_arrival_and_bands_use_raw_samples(self):
        paths = np.array([[[0., 0, 0], [2, 2, 0], [0, 50, 0], [2, 90, 0]],
                          [[0., 4, 0], [2, 6, 0], [0, 60, 0], [2, 99, 0]]])
        t = np.arange(4.)
        result = trajectory_statistics(t, paths, [0, 0, 0], [2, 0, 0])
        np.testing.assert_allclose(result["position_quantiles_m"][:, 1, 1], [2.2, 5.8])
        np.testing.assert_array_equal(result["arrival_count"], 2)
        ring = result["rings_world_m"][50]
        np.testing.assert_allclose(ring[:, 0], 1.)
        np.testing.assert_allclose([ring[:, 1].min(), ring[:, 1].max()], [1., 5.])
        np.testing.assert_allclose(ring[0], ring[-1], atol=1e-14)
        self.assertNotIn("rings_world_m", trajectory_statistics(t, paths[:1], [0,0,0], [2,0,0]))
        self.assertNotIn("rings_world_m", trajectory_statistics(t, paths, [0,0,0], [0,0,0]))
