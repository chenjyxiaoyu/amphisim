"""Public seams for archive, offline replay and interactive run orchestration."""

import json
from pathlib import Path
from shutil import move, copytree
from tempfile import TemporaryDirectory
import unittest

import imageio_ffmpeg
import numpy as np

from amphisim.interactive import RunOptions, RunSession
from amphisim.results.reader import open_archive, open_wake_grid
from amphisim.six_dof import execute
from amphisim.visualization.replay import Replay, export_video
from amphisim.visualization.plots import render_archive

ROOT = Path(__file__).resolve().parents[1]
WAVE = {
    "timing": {"duration_s": .05},
    "reference": {"initial_z_m": -.015, "reference_start_s": 0., "reference_duration_s": .025},
    "model_versions": {"wake_period_s": .01},
    "recording": {"plots": False},
}


class ArchiveToolingTests(unittest.TestCase):
    def test_levels_inventory_wake_corruption_and_detached_video(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs"
            for name in ("configs", "data"):
                copytree(ROOT / name, inputs / name)
            paths = {}
            for level in ("full", "trajectory", "summary"):
                destination = root / level
                patch = {**WAVE, "recording": {"plots": False, "level": level}}
                _, report = execute(RunOptions("spectrum_coupled_exit", str(destination), patch),
                                    resource_root=inputs, cancelled=lambda: False)
                self.assertEqual(report["status"], "complete", report)
                paths[level] = destination
            move(inputs, root / "inputs-moved")
            full, trajectory, summary = [open_archive(path) for path in paths.values()]
            self.assertEqual(len(full.config["manifest"]["inventory"]), 125)
            self.assertEqual(full.history["step_actual_acceleration_world_mps2"].shape, (50, 3))
            np.testing.assert_array_equal(full.history["z"], trajectory.history["position_world_m"][:, 2])
            self.assertEqual(summary.capabilities, {"assessment"})
            self.assertIsNone(summary.assessment["metrics"]["recovery_after_last_crossing_s"])
            self.assertFalse((paths["summary"] / "history.npz").exists())
            with self.assertRaisesRegex(ValueError, "replay"):
                Replay(paths["trajectory"])
            grid = open_wake_grid(paths["full"])
            self.assertEqual(set(grid) - {"rate_mps"}, {"height_m", "time_s", "lower_xy_m", "sample_frame", "dx_m"})
            np.testing.assert_array_equal(grid["sample_frame"], np.arange(51) // 10)
            replay = Replay(paths["full"])
            for i in (0, 9, 10, 50):
                frame = replay.frame(i / 1000)
                self.assertEqual(frame.wake_frame, i // 10)
                self.assertEqual(frame.rotor_ids, ("M1", "M2", "M3", "M4"))
                np.testing.assert_allclose(frame.quaternion_wxyz, full.history["quaternion_wxyz"][i], atol=1e-15)
                np.testing.assert_allclose(frame.hubs_m, full.history["rotor_position_world_m"][i], atol=1e-14)
                np.testing.assert_allclose(replay.elevation(frame, frame.hubs_m[:, :2]),
                                           full.history["local_water_elevation_rotor_m"][i], atol=1e-12)
            render_archive(paths["trajectory"], root / "plots")
            self.assertTrue((root / "plots/trajectory.png").is_file())
            video = root / "replay.mp4"
            times = export_video(replay, video, fps=20, views=True)
            self.assertEqual(times.tolist(), [0., .05])
            with self.subTest("video decoded"):
                frames = imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24")
                try:
                    metadata = next(frames)
                    decoded = list(frames)
                finally:
                    frames.close()
                self.assertAlmostEqual(metadata["duration"], .1)
                self.assertEqual(len(decoded), 2)
                self.assertNotEqual(decoded[0], decoded[-1])
            self.corrupt(paths["full"])

    def corrupt(self, directory):
        wake = directory / "wake_grid.npz"
        with np.load(wake, allow_pickle=False) as archive:
            data = dict(archive)
        data["sample_frame"][9] = 1
        np.savez(wake, **data)
        with self.assertRaisesRegex(ValueError, "wake (mapping|frame axes)"):
            open_wake_grid(directory)
        history = directory / "history.npz"
        with np.load(history, allow_pickle=False) as archive:
            data = dict(archive)
        data["force_terms_world_N"][0, 0, 2] += 1
        np.savez(history, **data)
        with self.assertRaisesRegex(ValueError, "adopted terms"):
            open_archive(directory)
        config = directory / "config.json"
        metadata = json.loads(config.read_text())
        metadata["schema_version"] = 99
        config.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "unsupported archive schema"):
            open_archive(directory)

    def test_interactive_matches_cli_and_restart_discards_old_state(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = RunSession(ROOT)
            patch = {"timing": {"duration_s": .06}, "recording": {"plots": False}}
            try:
                _, baseline = execute(RunOptions(output_dir=str(root / "cli"), overrides=patch),
                                      resource_root=ROOT, cancelled=lambda: False)
                _, result = session.start(RunOptions(output_dir=str(root / "gui"), overrides=patch)).result(20)
                self.assertEqual(result["scenario"], "hover")
                self.assertEqual(result["output_dir"], str(root / "gui"))
                a, b = (open_archive(root / name) for name in ("cli", "gui"))
                self.assertEqual(a.config["resolved_config"], b.config["resolved_config"])
                self.assertEqual(a.assessment, b.assessment)
                np.testing.assert_array_equal(a.history["position_world_m"], b.history["position_world_m"])
                self.assertTrue(baseline["passed"])
                invalid = RunOptions(output_dir=str(root / "bad"), overrides={"bad_field": 1})
                self.assertEqual(session.start(invalid).result(20), execute(invalid, resource_root=ROOT, cancelled=lambda: False))
                occupied = session.start(RunOptions(output_dir=str(root / "gui"), overrides=patch)).result(20)
                self.assertEqual(occupied[0], 2)
                link = root / "link"
                link.symlink_to(root / "gui", target_is_directory=True)
                self.assertEqual(session.start(RunOptions(output_dir=str(link / "child"), overrides=patch)).result(20)[0], 2)

                future = session.start(RunOptions(output_dir=str(root / "cancel"), overrides={
                    **patch, "timing": {"duration_s": 3.},
                }))
                self.assertGreater(session.events.get(timeout=10)[0], 0)
                session.cancel()
                _, stopped = future.result(20)
                self.assertEqual(stopped["status"], "cancelled")
                with np.load(root / "cancel/partial_history.npz", allow_pickle=False) as prefix:
                    self.assertEqual(len(prefix["t"]), stopped["last_valid_step"] + 1)
                    self.assertLess(len(prefix["t"]), 3001)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    open_archive(root / "cancel")
                _, restarted = session.start(RunOptions(output_dir=str(root / "restart"), overrides=patch)).result(20)
                self.assertEqual(restarted["status"], "complete")
                np.testing.assert_array_equal(a.history["position_world_m"], open_archive(root / "restart").history["position_world_m"])
            finally:
                session.close()
