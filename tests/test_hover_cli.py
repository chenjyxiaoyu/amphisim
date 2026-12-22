import json
import os
from pathlib import Path
from argparse import Namespace
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.results.reader import open_archive
from amphisim.results.assessment import assess
from amphisim.six_dof import execute

ROOT = Path(__file__).resolve().parents[1]


def invoke(cwd, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-B", "-m", "amphisim.six_dof", *args],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=90)


class HoverCLITests(unittest.TestCase):
    def test_default_hover_round_trips_without_project_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            process = invoke(root, "--config-overrides", str(self.no_plots(root)))
            self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
            summary = json.loads(process.stdout)
            self.assertTrue(summary["passed"])
            output = Path(summary["output_dir"])
            self.assertEqual(output, root / "runs/hover/1ms")
            archive = open_archive(output)
            self.assertEqual(len(archive.history["t"]), 5001)
            np.testing.assert_array_equal(archive.history["step_t"], archive.history["t"][:-1])
            self.assertLessEqual(archive.assessment["metrics"]["horizontal_drift_m"], 0.001)
            self.assertLess(archive.assessment["metrics"]["max_height_error_m"], 0.025)
            self.assertFalse((output / ".incomplete").exists())

    @staticmethod
    def no_plots(root):
        path = root / "overrides.json"
        path.write_text('{"recording":{"plots":false}}', encoding="utf-8")
        return path

    def test_rejects_empty_current_and_occupied_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            blocked = root / "existing"
            blocked.mkdir()
            keep = blocked / "config.json"
            keep.write_text("belongs to existing run", encoding="utf-8")
            for option in ("", ".", str(blocked)):
                with self.subTest(option=option):
                    run = invoke(root, "--output-dir", option, "--duration", "0.003")
                    self.assertEqual(run.returncode, 2, run.stderr + run.stdout)
                    self.assertEqual(json.loads(run.stdout)["status"], "parameter_error")
            self.assertEqual(keep.read_text(encoding="utf-8"), "belongs to existing run")
            self.assertFalse((root / ".incomplete").exists())

    def test_yaw_override_default_numbering_and_headless_plots(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = ("--duration", "0.004", "--dt", "0.002", "--initial-yaw-deg", "30")
            first = invoke(root, *args)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            out = root / "runs/hover/2ms/yaw30"
            for name in ("time_series.png", "control_history.png", "metrics.csv"):
                self.assertGreater((out / name).stat().st_size, 0)
            second = invoke(root, *args, "--config-overrides", str(self.no_plots(root)))
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual(Path(json.loads(second.stdout)["output_dir"]), out / "run_001")
            np.testing.assert_allclose(open_archive(out).history["quaternion_wxyz"][0],
                                       [np.cos(np.pi / 12), 0, 0, np.sin(np.pi / 12)], atol=1e-12)
            self.assertFalse((out / "run_001/time_series.png").exists())

    def test_cancelled_attempt_is_not_a_complete_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "cancelled"
            options = Namespace(scenario="hover", dt=None, duration=0.003, initial_yaw_deg=None,
                                config_overrides=None, output_dir=str(output))
            calls = iter((False, False, True))
            code, summary = execute(options, resource_root=ROOT, cancelled=lambda: next(calls, True))
            self.assertEqual((code, summary["status"], summary["passed"]), (1, "cancelled", False))
            self.assertTrue((output / ".incomplete").is_file())
            self.assertFalse((output / "history.npz").exists())
            state = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(state["last_valid_step"], 1)
            self.assertEqual(summary["first_failure"]["step"], 2)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                open_archive(output)

    def test_first_sample_failure_is_identified_and_reader_checks_data(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            options = Namespace(scenario="hover", dt=None, duration=0.004, initial_yaw_deg=None,
                                config_overrides=str(self.no_plots(root)), output_dir=str(root / "out"))
            code, _ = execute(options, resource_root=ROOT, cancelled=lambda: False)
            self.assertEqual(code, 0)
            archive = open_archive(root / "out")
            values = {name: array.copy() for name, array in archive.history.items()}
            values["I"][2, 0] = 31
            values["bus_residual_V"][3] = np.nan
            report = assess(values, archive.config)
            self.assertFalse(report["passed"])
            self.assertEqual(report["first_failure"]["step"], 2)
            self.assertEqual(report["first_failure"]["channel"], "I")
            values["bus_residual_V"][3] = archive.history["bus_residual_V"][3]
            values["quaternion_wxyz"][1] = 0
            np.savez(root / "out/history.npz", **values)
            with self.assertRaisesRegex(ValueError, "quaternion"):
                open_archive(root / "out")

    def test_late_cancellation_removes_only_its_unpublished_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "late"
            options = Namespace(scenario="hover", dt=None, duration=0.002, initial_yaw_deg=None,
                                config_overrides=str(self.no_plots(root)), output_dir=str(output))
            code, summary = execute(options, resource_root=ROOT,
                                    cancelled=lambda: (output / "history.npz").exists())
            self.assertEqual((code, summary["status"]), (1, "cancelled"))
            self.assertFalse((output / "history.npz").exists())
            self.assertTrue((output / ".incomplete").exists())
            self.assertEqual(json.loads((output / "config.json").read_text())["status"], "cancelled")
            self.assertFalse(json.loads((output / "assessment.json").read_text())["passed"])
