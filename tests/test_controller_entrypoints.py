"""Common controller identity and archive contracts across run entry points."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.interactive import RunOptions, RunSession
from amphisim.results.reader import open_archive
from amphisim.simulation.batch import run_batch
from amphisim.six_dof import execute


ROOT = Path(__file__).resolve().parents[1]
PATCH = {
    "control_protocol": "research_v1", "control_mode": "hold_example",
    "timing": {"duration_s": .012, "control_period_s": .002},
    "reference": {"reference_start_s": 0., "reference_duration_s": .012, "target_z_m": -.3999},
    "limited_sensor": {"period_s": .002, "delay_s": .001, "max_age_s": .008},
    "recording": {"level": "trajectory", "plots": False},
}
SCENE = "spectrum_coupled_exit"


class ControllerEntrypointTests(unittest.TestCase):
    def test_single_interactive_and_batch_share_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = RunOptions(SCENE, str(root / "single"), PATCH | {"wave_seed": 17})
            execute(options, resource_root=ROOT, cancelled=lambda: False)
            session = RunSession(ROOT)
            try:
                session.start(RunOptions(SCENE, str(root / "interactive"), options.overrides)).result(timeout=30)
            finally:
                session.close()
            for name, workers in (("serial", 1), ("parallel", 2)):
                run_batch(SCENE, (17, 18), root / name, resource_root=ROOT, workers=workers, overrides=PATCH)
            archives = [open_archive(root / path) for path in
                        ("single", "interactive", "serial/trial_0001", "parallel/trial_0001")]
            identity = archives[0].config["manifest"]["control_identity"]
            self.assertEqual(identity["state_version"], 1)
            for archive in archives[1:]:
                self.assertEqual(archive.config["manifest"]["control_identity"], identity)
                self.assertEqual(archive.capabilities, archives[0].capabilities)
                for key in archive.history:
                    np.testing.assert_array_equal(archive.history[key], archives[0].history[key], err_msg=key)
            saved = root / "parallel/trial_0001/trial.json"
            self.assertEqual(json.loads(saved.read_text())["controller"]["mode"], "hold_example")
            resumed = run_batch(SCENE, (17, 18), root / "parallel", resource_root=ROOT, overrides=PATCH, resume=True)
            self.assertEqual(resumed["performance"]["trials_reused"], 2)
            for modified in ({"control_mode": "pid"}, {"nominal_water_uncertainty_m": .105},
                             {"limited_sensor": {"delay_s": .002}}):
                with self.assertRaisesRegex(ValueError, "batch plan differs"):
                    run_batch(SCENE, (17, 18), root / "parallel", resource_root=ROOT,
                              overrides=PATCH | modified, resume=True)

    def test_shared_trim_can_interleave_independent_controller_states(self):
        from amphisim.configuration import ScenarioResolver
        from amphisim.simulation.build import prepare, prepare_replay_plant
        from amphisim.simulation.initialize import freeze_plant_start, initialize
        from amphisim.simulation.step import Workspace, step

        resolver = ScenarioResolver(ROOT)
        model = prepare(resolver.resolve(SCENE, overrides=PATCH | {"control_mode": "load_aware"}), ROOT)
        start = freeze_plant_start(prepare_replay_plant(model))
        first, _ = initialize(model, plant_start=start)
        second, _ = initialize(model, plant_start=start)
        a, b = Workspace(), Workspace()
        for _ in range(model.clock.intervals):
            left, first = step(model, first, None, a, advance=True)
            right, second = step(model, second, None, b, advance=True)
            np.testing.assert_array_equal(left.duty, right.duty)
            np.testing.assert_array_equal(first.body.position_W, second.body.position_W)
            self.assertEqual(model.control.encode_state(first.dispatch.controller_state),
                             model.control.encode_state(second.dispatch.controller_state))
        self.assertEqual(start.state.step, 0)
