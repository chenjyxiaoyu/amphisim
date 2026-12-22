"""Verify configured priority gains affect command or committed controller state."""

from dataclasses import replace
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.control.attitude_priority import PriorityState
from amphisim.core.frames import quaternion_from_zyx
from amphisim.core.types import BodyState, Reference
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import step, Workspace


ROOT = Path(__file__).resolve().parents[1]


class ControlConfigTests(unittest.TestCase):
    def test_priority_controller_settings_affect_running_model(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            copytree(ROOT / "configs", root / "configs")
            copytree(ROOT / "data", root / "data")
            path = root / "configs/controller.json"
            default = json.loads(path.read_text())

            def sample(settings, *, roll=3., rate=.2, recovering=False, xy_error=.07,
                       integral=(.05, -.04), engagement=.92, vertical_error=.05):
                path.write_text(json.dumps(settings))
                cfg = ScenarioResolver(root).resolve("attitude_priority_hover", overrides={
                    "horizontal_position_hold": True, "timing": {"control_period_s": .1},
                })
                model = prepare(cfg, root)
                state, _ = initialize(model)
                body = BodyState([0, 0, .4], [.013, -.01, -.02],
                                 quaternion_from_zyx(np.deg2rad(roll), .02, .12), [rate, -.025, .14])
                priority = PriorityState(.15, integral, recovering, engagement)
                reference = Reference(0., [xy_error, -.035, .4 + vertical_error], [.02, .012, 0.], 0.)
                view, after = step(model, replace(state, body=body, priority=priority), reference, Workspace(), advance=True)
                return np.r_[view.control_command.requested_wrench, view.duty, view.recovery_active,
                             after.priority.xy_integral]

            fixtures = {
                "priority_xy_pid": ([4., 4., 2.], {}),
                "priority_tilt_deg": (10., {"xy_error": 2.}),
                "priority_xy_integral_limit_m_s": (.1, {"integral": (.64, 0.)}),
                "priority_attitude_kp": ([20, 20, 3], {}),
                "priority_attitude_kd": ([4, 4, 2], {}),
                "recovery_enter_deg": (65., {"roll": 60.}),
                "recovery_exit_deg": (10., {"roll": 12., "recovering": True}),
                "recovery_exit_rate_radps": (.6, {"roll": 8., "rate": .7, "recovering": True}),
                "engage_s": (.8, {"xy_error": 2., "engagement": 0.}),
                "speed_feedback": (0., {}),
            }
            for key, (value, inputs) in fixtures.items():
                with self.subTest(key=key):
                    before = sample(default, **inputs)
                    after = sample({**default, key: value}, **inputs)
                    self.assertFalse(np.allclose(before, after, atol=1e-10, rtol=0))
