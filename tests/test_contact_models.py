"""Public model selection, permission isolation and removable contact implementations."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.checkpoint import Checkpoint, restore
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import Workspace, step
from amphisim.simulation.prescribed import evaluate_prescribed

ROOT = Path(__file__).resolve().parents[1]
PAIR = ("hub_curve", "disk_shallow")
WAVE = "spectrum_coupled_exit"


def prepared(scene, **patch):
    return prepare(ScenarioResolver(ROOT).resolve(scene, overrides=patch), ROOT)


class ContactModelTests(unittest.TestCase):
    def test_single_controller_and_fixed_nominal_grid(self):
        for path in sorted((ROOT / "configs/scenarios").glob("*.json")):
            with self.subTest(scene=path.stem):
                hub, disk = [prepared(path.stem, contact_model=name) for name in PAIR]
                self.assertEqual(hub.manifest()["observations"], disk.manifest()["observations"])
                self.assertEqual(json.loads(json.dumps(hub.manifest()["observations"])), hub.manifest()["observations"])
                for model in (hub, disk):
                    if model.pid is not None:
                        self.assertIsNone(model.load_estimator)
                        continue
                    self.assertEqual(model.manifest()["controller_id"], "load_aware")
                    self.assertIsNotNone(model.sensor)
                    self.assertEqual(model.load_estimator is None, model.wet_step is None)
        fine = prepare(ScenarioResolver(ROOT).resolve(WAVE), ROOT, disk_resolution=(8, 24))
        self.assertEqual(fine.wet_step.grid.offset_B.shape, (4, 192, 3))
        self.assertEqual(fine.load_estimator.offsets_B.shape, (4, 48, 3))
        self.assertEqual(fine.manifest()["contact_model"], "hub_curve")

    def test_no_hidden_load_feedback_and_no_cross_model_restart(self):
        models = [prepared(WAVE, contact_model=name) for name in PAIR]
        state, _ = initialize(models[0])
        state = replace(state, body=replace(state.body, position_W=np.array([0., 0., -.09])))
        a, b = [step(m, state, None, Workspace(), advance=True) for m in models]
        self.assertFalse(np.allclose(a[0].propeller.used, b[0].propeller.used))
        np.testing.assert_array_equal(a[0].command_weights, b[0].command_weights)
        np.testing.assert_array_equal(a[0].duty, b[0].duty)
        with self.assertRaisesRegex(ValueError, "digest"):
            restore(models[1], Checkpoint(models[0].model_digest, a[1]))
        for model, (_, candidate) in zip(models, (a, b)):
            resumed = restore(model, Checkpoint(model.model_digest, candidate))
            self.assertEqual(resumed.load_estimate, candidate.load_estimate)

    def test_independent_static_heave_and_prescribed_motion(self):
        for name in PAIR:
            model = prepared("still_exit", contact_model=name, motion_mode="heave")
            state, _ = initialize(model)
            body = replace(state.body, position_W=np.array([0., 0., -.1]))
            view, _ = step(model, replace(state, body=body), None, Workspace(), advance=False)
            samples, _ = evaluate_prescribed(model, model.wet_step.curve, [0.], [body], [[120.]*4])
            np.testing.assert_allclose(samples[0].loads.used, view.propeller.used)
            self.assertEqual(view.propeller.used.shape, (4, 2))
            if name == "disk_shallow":
                self.assertLess(view.propeller.used.max(), .5)

    def test_invalid_combinations_fail_before_running(self):
        for patch in ({"observation_mode": "ideal"}, {"control_mode": "wet_switch"},
                      {"contact_model": "other"}):
            with self.assertRaises(ValueError):
                prepared(WAVE, **patch)
        config = ScenarioResolver(ROOT).resolve(WAVE, overrides={"contact_model": "disk_shallow"})
        with self.assertRaisesRegex(ValueError, "disk_shallow"):
            prepare(config, ROOT, disk_weighting="area")

    def test_single_model_installations_can_publish_and_read(self):
        script = """
from pathlib import Path
import sys
from amphisim.interactive import RunOptions
from amphisim.results.reader import open_archive
from amphisim.six_dof import execute

name = sys.argv[1]
patch = dict(contact_model=name, timing=dict(duration_s=.012),
             reference=dict(reference_start_s=0., reference_duration_s=.006),
             recording=dict(plots=False, level="full"))
options = RunOptions("spectrum_coupled_exit", "archive", patch)
_, result = execute(options, resource_root=Path.cwd(), cancelled=lambda:False)
assert result["status"] == "complete", result
archive = open_archive(Path("archive"))
resolved = archive.config["resolved_config"]
assert resolved["contact_model"] == name
assert resolved["controller_id"] == "load_aware"
assert resolved["exit_curve_source"]["active"] == (name == "hub_curve")
if name == "disk_shallow":
    assert archive.assessment["domains"]["exit_fr"]["all_rotors"]["status"] == "not_applicable"
assert len(archive.history["t"]) == 13
"""
        for keep, remove in (PAIR, PAIR[::-1]):
            with self.subTest(keep=keep), TemporaryDirectory() as temp:
                root = Path(temp)
                ignore = [remove + ".py", "__pycache__"]
                if remove == "hub_curve":
                    ignore += ["exit.py", "exit_reference_v1.json"]
                for part in ("amphisim", "configs", "data"):
                    shutil.copytree(ROOT / part, root / part, ignore=shutil.ignore_patterns(*ignore))
                subprocess.run([sys.executable, "-B", "-c", script, keep], check=True, cwd=root)
