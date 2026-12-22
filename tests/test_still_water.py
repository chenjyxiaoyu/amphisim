"""Static-water integration and independent symmetric reference values."""

from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate

ROOT = Path(__file__).resolve().parents[1]


def model(scenario="still_exit", overrides=None, **options):
    return prepare(ScenarioResolver(ROOT).resolve(scenario, {}, overrides), ROOT, **options)


class StillWaterTests(unittest.TestCase):
    def test_deep_trim(self):
        _, trim = initialize(model())
        np.testing.assert_allclose(trim.thrust_N, 0.514849125, atol=1e-9)
        np.testing.assert_allclose(trim.rpm, 119.887778, atol=1e-6)
        np.testing.assert_allclose(trim.force_residual_W_N, 0, atol=1e-10)

    def test_tilted_trim_exposes_unbalanced_force(self):
        _, trim = initialize(model(overrides={"initial_roll_deg": 5}))
        self.assertGreater(np.linalg.norm(trim.force_residual_W_N[:2]), 0.1)
        self.assertFalse(trim.balanced)

    def test_single_axis_and_free_body_agree_through_geometric_crossing(self):
        from dataclasses import replace

        from amphisim.simulation.step import Workspace, step

        options = {"reference": {"initial_z_m": -0.12, "reference_start_s": 0.,
                                 "reference_duration_s": 0.5},
                   "timing": {"dt_s": 0.002, "duration_s": 0.5}}
        free = model(overrides=options, fixed_duty=True)
        heave = model(overrides={**options, "motion_mode": "heave"}, fixed_duty=True)
        original, _ = initialize(free)
        single, _ = initialize(heave)
        duty = np.full(4, 0.35)
        original, single = replace(original, duty=duty), replace(single, duty=duty)
        work_free, work_heave = Workspace(), Workspace()
        for k in range(250):
            full, original = step(free, original, None, work_free, advance=True)
            reduced, single = step(heave, single, None, work_heave, advance=True)
            for a, b in ((original.body.position_W, single.body.position_W),
                         (original.body.velocity_W, single.body.velocity_W),
                         (original.shaft_speed_radps, single.shaft_speed_radps),
                         (full.electrical.bus.I_A, reduced.electrical.bus.I_A),
                         (full.electrical.bus.bus_V, reduced.electrical.bus.bus_V)):
                np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, err_msg=f"step {k}")
            np.testing.assert_allclose(original.body.position_W[:2], 0, atol=1e-10)
            np.testing.assert_allclose(original.body.quaternion_wxyz[1:3], 0, atol=1e-10)
        self.assertGreater(single.body.position_W[2], -0.08)


class StaticReplayTests(unittest.TestCase):
    def test_checkpoint_round_trip_surrounds_a_control_tick(self):
        import json
        from tempfile import TemporaryDirectory

        from amphisim.six_dof import checkpoint_snapshot, load_checkpoint

        options = {"timing": {"dt_s": 0.002, "duration_s": 0.04, "control_period_s": 0.008},
                   "reference": {"reference_start_s": 0., "reference_duration_s": 0.04,
                                 "initial_z_m": -0.085}}
        prepared = model(overrides=options)
        states = {}
        continuous = simulate(prepared, on_checkpoint=lambda checkpoint: states.update({checkpoint.state.step: checkpoint}))
        self.assertEqual(continuous.status, "complete", continuous.report.failure)
        with TemporaryDirectory() as directory:
            for k in (3, 4, 5):
                path = Path(directory) / "checkpoint.json"
                path.write_text(json.dumps(checkpoint_snapshot(states[k])))
                checkpoint = load_checkpoint(path)
                resumed = simulate(prepared, resume=checkpoint)
                self.assertEqual(resumed.status, "complete", resumed.report.failure)
                self.assertEqual(resumed.history["t"][0], k * prepared.clock.dt_s)
                for name, array in continuous.history.arrays.items():
                    np.testing.assert_array_equal(resumed.history[name], array[k:], err_msg=name)
                with self.assertRaisesRegex(ValueError, "digest"):
                    simulate(model(overrides={**options, "initial_yaw_deg": 1.0}), resume=checkpoint)

    def test_first_difference_exports_both_windows_and_marks_missing_rows(self):
        from amphisim.results.comparison import first_difference

        baseline = {"t": np.arange(20.), "rpm": np.repeat(np.arange(20.)[:, None], 4, axis=1)}
        changed = {name: values.copy() for name, values in baseline.items()}
        changed["rpm"][8, 1] += 0.01
        changed["rpm"][13, 2] += 0.1
        result = first_difference(baseline, changed)
        self.assertEqual((result["sample_index"], result["channel"]), (8, "rpm"))
        self.assertEqual(result["streams"]["candidate"]["sample_indices"], list(range(3, 14)))
        truncated = first_difference(baseline, {name: values[:3] for name, values in baseline.items()})
        self.assertEqual(truncated["streams"]["candidate"]["missing_before_start"], [-2, -1])
        self.assertEqual(truncated["streams"]["candidate"]["missing_after_end"], list(range(3, 9)))

    def test_failed_recording_preserves_next_step_and_committed_prefix(self):
        from amphisim.results.recording import Recorder

        class RejectOne(Recorder):
            def write(self, index, row, term_ids):
                if index == 7:
                    raise ValueError("injected recorder failure")
                super().write(index, row, term_ids)

        options = {"timing": {"dt_s": 0.002, "duration_s": 0.04},
                   "reference": {"reference_start_s": 0., "reference_duration_s": 0.04}}
        prepared = model(overrides=options)
        failed = simulate(prepared, recorder_factory=RejectOne)
        self.assertEqual((failed.status, failed.last_valid_step, failed.checkpoint.state.step), ("failed", 6, 7))
        data = failed.report.failure_window["streams"]["committed"]
        self.assertEqual(data["sample_indices"], list(range(2, 7)))
        self.assertEqual(data["missing_after_end"], list(range(7, 13)))
        resumed = simulate(prepared, resume=failed.checkpoint)
        continuous = simulate(prepared)
        for name in continuous.history.arrays:
            np.testing.assert_array_equal(np.concatenate([failed.history[name], resumed.history[name]]),
                                          continuous.history[name])

    def test_stability_uses_interpolated_window_start_and_reports_short_window(self):
        from amphisim.results.assessment import assess

        prepared = model(overrides={
            "timing": {"dt_s": 0.01, "duration_s": 0.03},
            "reference": {"reference_start_s": 0., "reference_duration_s": 0.03},
        })
        result = simulate(prepared)
        dt = 0.3
        samples = {name: np.repeat(values[:1], 8, axis=0) for name, values in result.history.arrays.items()}
        samples["t"] = np.arange(8) * dt
        samples["height_background_m"][:] = 0.2
        samples["height_local_m"][:] = 0.2
        samples["disk_min_clearance_m"][:] = 0.19
        samples["height_background_m"][:2] = -0.2
        samples["height_local_m"][:2] = -0.2
        samples["disk_min_clearance_m"][:2] = -0.21
        samples["position_world_m"][:, 2] = 0.4
        samples["reference_position_world_m"][:, 2] = 0.4
        samples["velocity_world_mps"][3, 2] = 0.4
        config = result.manifest
        config["scenario"]["reference"]["reference_duration_s"] = 1.05
        metadata = {"resolved_config": config, "status": "complete", "last_valid_step": 7,
                    "runtime": {"dt_s": dt, "intervals": 7}}
        report = assess(samples, metadata)
        self.assertTrue(report["checks"]["local_crossing"])
        self.assertEqual(report["stability"], "failed")
        samples["velocity_world_mps"][3, 2] = 0.0
        self.assertTrue(assess(samples, metadata)["passed"])
        config["scenario"]["reference"]["reference_duration_s"] = 1.101
        self.assertEqual(assess(samples, metadata)["stability"], "insufficient_window")

    def test_archived_cancellation_resume_and_first_difference_export(self):
        from argparse import Namespace
        import json
        from shutil import copytree
        from tempfile import TemporaryDirectory

        from amphisim.results.reader import open_archive
        from amphisim.six_dof import execute
        from amphisim.validation.comparison import compare_archives

        with TemporaryDirectory() as directory:
            output = Path(directory)
            overrides = output / "overrides.json"
            overrides.write_text(json.dumps({
                "reference": {"reference_start_s": 0.0, "reference_duration_s": 0.04},
                "timing": {"dt_s": 0.002, "duration_s": 0.04, "control_period_s": 0.008},
                "recording": {"plots": False},
            }))
            options = Namespace(scenario="still_exit", dt=None, duration=None, initial_yaw_deg=None,
                                config_overrides=overrides, output_dir=output / "partial", resume=None)
            calls = iter([False] * 7)

            def simulate_cli(cancelled):
                options.output_dir = str(options.output_dir)
                return execute(options, resource_root=ROOT, cancelled=cancelled)[1]

            self.assertEqual(simulate_cli(lambda: next(calls, True))["status"], "cancelled")
            options.output_dir = output / "suffix"
            options.resume = output / "partial" / "checkpoint.json"
            self.assertEqual(simulate_cli(lambda: False)["status"], "complete")
            options.output_dir = output / "full"
            options.resume = None
            self.assertEqual(simulate_cli(lambda: False)["status"], "complete")
            full = open_archive(output / "full")
            suffix = open_archive(output / "suffix")
            np.testing.assert_array_equal(suffix.history["t"], full.history["t"][7:])
            for name in full.history:
                np.testing.assert_array_equal(suffix.history[name], full.history[name][7:], err_msg=name)
            injected = output / "injected"
            copytree(output / "full", injected)
            arrays = {name: values.copy() for name, values in full.history.items()}
            arrays["rpm"][8, 1] += 0.01
            np.savez(injected / "history.npz", **arrays)
            path = output / "difference.json"
            compare_archives(output / "full", injected, path)
            report = json.loads(path.read_text())
            self.assertEqual((report["step"], report["channel"]), (8, "rpm"))
            self.assertEqual(report["streams"]["candidate"]["sample_indices"], list(range(3, 14)))
