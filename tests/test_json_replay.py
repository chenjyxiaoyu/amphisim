from contextlib import redirect_stdout
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import imageio_ffmpeg
import numpy as np
from matplotlib.figure import Figure

from amphisim import six_dof
from amphisim.visualization import replay


class JsonReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = {"scenario": "travel_exit", "output_root": "runs",
                       "environment": "traveling_wave", "water_surface": {"period_s": 1.8},
                       "reference": {"reference_start_s": 0., "reference_duration_s": .008},
                       "timing": {"duration_s": .008, "control_period_s": .004, "dt_s": .002},
                       "recording": {"plots": False}}

    def run_config(self):
        path = self.root / "simulation.json"
        path.write_text(json.dumps(self.config))
        with redirect_stdout(io.StringIO()) as output:
            six_dof.main(["--config", str(path)])
        return json.loads(output.getvalue())

    def test_independent_runs(self):
        first = self.run_config()
        self.assertTrue(first["output_dir"], first)
        second = self.run_config()
        self.assertNotEqual(first["output_dir"], second["output_dir"])
        self.config["timing"]["dt_s"] = -1
        self.assertIn("dt_s", self.run_config()["error"])
        archive = replay.Replay(first["output_dir"])
        self.assertEqual(archive.directory.parent, self.root / "runs")
        self.assertEqual(archive.time.tolist(), [0., .002, .004, .006, .008])
        resolved = archive.archive.config["resolved_config"]
        self.assertEqual(resolved["environment"]["water_surface"]["period_s"], 1.8)
        self.assertEqual(resolved["scenario"]["timing"]["control_period_s"], .004)

    def test_replay_selection(self):
        old = self.run_config()["output_dir"]
        new = self.run_config()["output_dir"]
        broken = self.root / "runs" / "broken"
        broken.mkdir()
        (broken / "config.json").write_text("{}")
        config = self.root / "replay.json"
        config.write_text('{"output_root":"runs"}')
        self.assertEqual(replay.load_config(config).replay.directory, Path(new))
        config.write_text(json.dumps({"run_dir": str(Path(old).relative_to(self.root))}))
        self.assertEqual(replay.load_config(config).replay.directory, Path(old))

    def test_scene_and_thrust(self):
        run = replay.Replay(self.run_config()["output_dir"])
        frame = run.frame(.004)
        self.assertEqual(frame.blade_colors, ("#006ccc",) * 4)
        axis = Figure().add_subplot(projection="3d")
        replay.draw(axis, run, 0.)
        limits = axis.get_w_lims()
        replay.draw(axis, run, .008, top=True)
        np.testing.assert_allclose(axis.get_w_lims(), limits)
        panel = Figure().add_subplot()
        replay.draw_thrust(panel, run, .004)
        for i in range(4):
            np.testing.assert_equal(panel.lines[i].get_ydata(), run.history["T"][:, i])
        self.assertEqual(panel.lines[-1].get_xdata()[0], .004)
        self.assertEqual(frame.thrust_N.tolist(), run.history["T"][2].tolist())
        self.assertTrue((run.bounds[0] < frame.hubs_m).all())
        self.assertTrue((run.bounds[1] > frame.hubs_m).all())

    def test_headless_exports(self):
        directory = self.run_config()["output_dir"]
        config = self.root / "replay.json"
        config.write_text(json.dumps({"run_dir": directory, "window": False,
                                      "plots_dir": "plots", "combined_video": "sync.mp4"}))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(replay.main(["--config", str(config)]), 0)
        from matplotlib.image import imread
        self.assertEqual(imread(self.root / "plots/trajectory.png").ndim, 3)
        frames = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(self.root / "sync.mp4"),
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            capture_output=True, check=True,
        )
        self.assertEqual(len(frames.stdout), 2 * 1200 * 500 * 3)

    def test_output_root_field_and_offscreen_shadow(self):
        self.config["output_root"] = "simulation.json"
        self.assertIn("output_root", self.run_config()["error"])
        self.config["output_root"] = "runs"
        self.config["reference"].update(initial_z_m=.15, target_z_m=.20)
        run = replay.Replay(self.run_config()["output_dir"])
        axis = Figure().add_subplot(projection="3d")
        for t in (0., .008):
            replay.draw(axis, run, t)
            self.assertGreater(axis.get_zlim()[0], .035)
            self.assertEqual(len(axis.child_axes), 1)
            self.assertTrue(axis.child_axes[0].collections)
