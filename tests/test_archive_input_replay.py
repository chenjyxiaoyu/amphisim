"""Independent archival replay and corrupted-input behavior at the public entry points."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from amphisim.replay_inputs import verify
from amphisim.results.reader import open_archive
from amphisim.simulation.job import execute


ROOT = Path(__file__).resolve().parents[1]


def make_archive(directory, level):
    options = SimpleNamespace(
        scenario="hover", config_overrides=None, dt=None, duration=.010,
        initial_yaw_deg=None, output_dir=str(directory), overrides={
            "control_protocol": "research_v1", "control_mode": "pid",
            "timing": {"control_period_s": .002},
            "limited_sensor": {"period_s": .002, "delay_s": .001},
            "recording": {"level": level, "plots": False},
        },
    )
    _, report = execute(options, resource_root=ROOT, cancelled=lambda: False)
    if report["status"] != "complete":
        raise AssertionError(report)


def replace_column(path, update):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    update(arrays)
    np.savez_compressed(path, **arrays)


class ReplayTests(unittest.TestCase):
    def test_two_directions_and_slim_capabilities(self):
        with TemporaryDirectory() as directory:
            full = Path(directory) / "full"
            make_archive(full, "full")
            archive = open_archive(full)
            self.assertTrue({"control_replay", "plant_replay"} <= archive.capabilities)
            self.assertEqual(verify(full, "control"), {"passed": True, "valid_prefix": 5})
            self.assertEqual(verify(full, "plant", resources=ROOT), {"passed": True, "valid_prefix": 11})
            (full / "initial_checkpoint.json").unlink()
            self.assertTrue(verify(full, "control")["passed"])
            self.assertFalse(verify(full, "plant", resources=ROOT)["passed"])
            self.assertNotIn("plant_replay", open_archive(full).capabilities)
            for level in ("trajectory", "summary"):
                slim = Path(directory) / level
                make_archive(slim, level)
                self.assertNotIn("control_replay", open_archive(slim).capabilities)
                self.assertFalse((slim / "control_frames.npz").exists())

    def test_input_error_is_distinct_from_first_numerical_difference(self):
        with TemporaryDirectory() as directory:
            full = Path(directory) / "full"
            make_archive(full, "full")
            frames = full / "control_frames.npz"
            original = frames.read_bytes()
            replace_column(frames, lambda fields: fields.pop("shaft"))
            self.assertIn("columns", verify(full, "control")["reason"])
            self.assertTrue(verify(full, "plant", resources=ROOT)["passed"])
            frames.write_bytes(original)
            replace_column(frames, lambda fields: fields["sampled_s"].__setitem__((0, 0), .001))
            self.assertEqual(verify(full, "control")["channel"], "sampled_s")
            frames.write_bytes(original)
            replace_column(frames, lambda fields: fields["reference"].__setitem__((0, 6), .001))
            self.assertIn("digest mismatch", verify(full, "control")["reason"])
            frames.write_bytes(original)
            path = full / "plant_start.json"
            original_start = path.read_text(encoding="utf-8")
            content = json.loads(original_start)
            content["rotor_ids"].reverse()
            path.write_text(json.dumps(content), encoding="utf-8")
            self.assertIn("rotor order", verify(full, "plant", resources=ROOT)["reason"])
            path.write_text(original_start, encoding="utf-8")

            def corrupt_duty(fields):
                fields["duty"][2, 0] = 0.

            replace_column(full / "history.npz", corrupt_duty)
            report = verify(full, "control")
            self.assertEqual((report["step"], report["valid_prefix"], report["channel"]), (2, 0, "issued_duty"))
            report = verify(full, "plant", resources=ROOT)
            self.assertEqual((report["step"], report["valid_prefix"]), (2, 2), report)
