"""Public simulation and archive checks for the equivalent speedup candidates."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.results.reader import open_archive
from amphisim.results.six_dof import json_ready
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step
from amphisim.six_dof import execute

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = "spectrum_coupled_exit"
OVERRIDES = {
    "timing": {"duration_s": .05},
    "reference": {"initial_z_m": -.015, "reference_start_s": 0., "reference_duration_s": .025},
    "model_versions": {"wake_period_s": .01},
    "recording": {"level": "full", "plots": False},
}


class SpeedupEquivalenceTest(unittest.TestCase):
    def test_wave_step_matches_full_particle_sampling_in_all_regimes(self):
        model = prepare(ScenarioResolver(ROOT).resolve(SCENARIO, overrides=OVERRIDES), ROOT)
        initial, _ = initialize(model)
        wet = model.wet_step
        reference = replace(model, wet_step=replace(wet, water=replace(wet.water, background_sample=wet.water.surface.sample)))

        workspace = Workspace()
        summaries = []
        for label, height in (("wet", -.5), ("interface", -.08), ("dry", .5)):
            for final in (False, True):
                with self.subTest(label=label, final=final):
                    entries = (initial.body.position_W[0], initial.body.position_W[1], height)
                    state = replace(initial, body=replace(initial.body, position_W=entries),
                                    step=model.clock.intervals if final else 0)
                    expected_view, expected_next = step(reference, state, None, Workspace(), advance=not final)
                    observed_view, observed_next = step(model, state, None, workspace, advance=not final)
                    observed_fraction = observed_view.wet_diagnostics.disk.wet_fraction
                    if label == "interface":
                        self.assertGreater(observed_fraction.max(), 0)
                        self.assertLess(observed_fraction.min(), 1)
                    else:
                        np.testing.assert_array_equal(observed_fraction, np.full(4, label == "wet"))
                    self.assertEqual(json_ready(asdict(observed_view)), json_ready(asdict(expected_view)))
                    self.assertEqual(json_ready(asdict(observed_next)), json_ready(asdict(expected_next)))
                    if final:
                        self.assertIs(observed_next, state)
                    summaries.append((observed_view, json_ready(asdict(observed_view))))
                    step(model, state, None, Workspace(), advance=not final)
        for observed, snapshot in summaries:
            self.assertEqual(json_ready(asdict(observed)), snapshot)

    def test_archived_wake_and_loads_match_after_non_frame_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def run(name, stop, resume=None):
                options = SimpleNamespace(scenario=SCENARIO, output_dir=str(root / name), overrides=OVERRIDES,
                                          resume=resume, config_overrides=None, dt=None, duration=None, initial_yaw_deg=None)
                return execute(options, resource_root=ROOT, cancelled=stop)[1]

            complete = run("continuous", lambda: False)
            self.assertEqual(complete["status"], "complete")
            ticks = 0

            def cancel():
                nonlocal ticks
                ticks += 1
                return ticks > 16

            interrupted = run("cancelled", cancel)
            self.assertEqual(interrupted["status"], "cancelled")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                open_archive(root / "cancelled")
            checkpoint = root / "cancelled" / "checkpoint.json"
            index = json.loads(checkpoint.read_text())["state"]["step"]
            self.assertEqual(index, 16)
            resumed = run("resumed", lambda: False, resume=str(checkpoint))
            self.assertEqual(resumed["status"], "complete")
            continuous = open_archive(root / "continuous")
            restarted = open_archive(root / "resumed")
            for name, values in restarted.history.items():
                np.testing.assert_array_equal(values, continuous.history[name][index:], err_msg=name)
            frame_offset = index // 10
            for name, values in restarted.wake.items():
                full = continuous.wake[name]
                expected = full[index:] - frame_offset if name == "sample_frame" else full[frame_offset:] if full.ndim else full
                np.testing.assert_array_equal(values, expected, err_msg=name)
