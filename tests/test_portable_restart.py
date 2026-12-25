"""Regression of the public on-disk research restart boundary."""
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import checkpoint_snapshot, load_checkpoint
from amphisim.simulation.run import simulate


class PortableRestartTests(unittest.TestCase):
    def test_dry_resume_reproduces_held_commands(self):
        with TemporaryDirectory() as directory:
            self.check_restart(Path(directory))

    def check_restart(self, tmp_path):
        resources = Path(__file__).resolve().parents[1]
        config = ScenarioResolver(resources).resolve("hover", {"duration": .008}, {
            "control_protocol": "research_v1", "control_mode": "pid", "timing": {"control_period_s": .004},
                         "limited_sensor": {"period_s": .002, "delay_s": .001},
        })
        model = prepare(config, resources)
        whole = simulate(model)
        marks = []
        prefix = simulate(model, on_checkpoint=marks.append, cancelled=lambda: len(marks) == 3)
        path = tmp_path / "checkpoint.json"
        path.write_text(json.dumps(checkpoint_snapshot(prefix.checkpoint)), encoding="utf-8")
        suffix = simulate(model, resume=load_checkpoint(path))
        assert whole.status == suffix.status == "complete"
        for key in whole.history.arrays:
            np.testing.assert_array_equal(
                np.concatenate((prefix.history[key], suffix.history[key])), whole.history[key],
                err_msg=key,
            )

    def test_wave_resume_with_queued_packets_before_wake_update(self):
        from amphisim.simulation.build import bind_clocks
        from amphisim.simulation.clocks import ClockSensor

        root = Path(__file__).resolve().parents[1]
        config = ScenarioResolver(root).resolve("spectrum_coupled_exit", overrides={
            "control_protocol": "research_v1",
            "timing": {"duration_s": .012},
            "model_versions": {"wake_period_s": .006},
            "reference": {"reference_start_s": .001, "reference_duration_s": .011, "target_z_m": -.3999},
        })
        model = bind_clocks(prepare(config, root), ClockSensor(
            imu=500, rpm=500, switch=1000, delay_s=.002, max_age_s=.008, noise=True,
        ))
        self.assertEqual(model.clock.wake_stride, 6)
        baseline = simulate(model)
        self.assertEqual(baseline.status, "complete", baseline.report.failure)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            for boundary in (0, 1, 5):
                with self.subTest(boundary=boundary):
                    marks = []
                    prefix = simulate(model, on_checkpoint=marks.append, cancelled=lambda: len(marks) == boundary)
                    path.write_text(json.dumps(checkpoint_snapshot(prefix.checkpoint)), encoding="utf-8")
                    loaded = load_checkpoint(path)
                    resumed = simulate(model, resume=loaded)
                    self.assertEqual(resumed.status, "complete", resumed.report.failure)
                    self.assertEqual(resumed.history["t"][0], boundary * model.clock.dt_s)
                    for key in baseline.history.arrays:
                        np.testing.assert_array_equal(resumed.history[key], baseline.history[key][boundary:], err_msg=key)
                    with self.assertRaisesRegex(ValueError, "digest"):
                        simulate(bind_clocks(prepare(config, root), ClockSensor(delay_s=.001, rpm=500)), resume=loaded)

    def test_modified_algorithm_or_nominal_identity_rejected(self):
        root = Path(__file__).resolve().parents[1]
        resolver = ScenarioResolver(root)
        base = {"control_protocol": "research_v1", "control_mode": "pid"}
        model = prepare(resolver.resolve("hover", {"duration": .008}, base), root)
        result = simulate(model, cancelled=lambda: True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            path.write_text(json.dumps(checkpoint_snapshot(result.checkpoint)), encoding="utf-8")
            loaded = load_checkpoint(path)
            for patch in ({"control_mode": "hold_example"}, {"nominal_water_uncertainty_m": .123}):
                changed = prepare(resolver.resolve("hover", {"duration": .008}, base | patch), root)
                with self.assertRaisesRegex(ValueError, "digest"):
                    simulate(changed, resume=loaded)
