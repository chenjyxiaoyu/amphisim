from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.control.observations import LimitedSensor, ObservationTimeout, SensorState
from amphisim.core.types import BodyState
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.simulation.step import step, Workspace
from amphisim.six_dof import checkpoint_snapshot, load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


class LimitedObservationTests(unittest.TestCase):
    def test_delayed_commands_ignore_hidden_body_shaft_and_water(self):
        cfg = ScenarioResolver(ROOT).resolve("still_exit", overrides={
            "control_mode": "wet_switch", "observation_mode": "limited",
            "limited_sensor": {"delay_s": .003, "period_s": .01},
        })
        model = prepare(cfg, ROOT)
        state, _ = initialize(model)
        space = Workspace()
        for _ in range(3):
            view, state = step(model, state, None, space, advance=True)
            self.assertFalse(view.control_updated)
        alternate = replace(state, body=BodyState([0, 0, .3], [0, 0, .2], [1, 0, 0, 0], [0, 0, 0]),
                            shaft_speed_radps=np.full(4, 300.))
        for _ in range(4):
            a, state = step(model, state, None, space, advance=True)
            b, alternate = step(model, alternate, None, space, advance=True)
            self.assertEqual(a.observed_time_s, 0.)
            np.testing.assert_array_equal(a.duty, b.duty)
            np.testing.assert_array_equal(a.command_weights, np.ones((4, 2)))
            self.assertFalse(np.allclose(a.propeller.T_N, b.propeller.T_N))

    def test_detection_filters_chatter_and_switches_after_exit(self):
        cfg = ScenarioResolver(ROOT).resolve("still_exit", overrides={
            "control_mode": "wet_switch", "observation_mode": "limited",
            "reference": {"initial_z_m": -.08, "reference_start_s": 0., "reference_duration_s": .04},
        })
        model = prepare(cfg, ROOT)
        state, _ = initialize(model)
        space = Workspace()
        commands = []
        for k in range(65):
            clearance = (.001 if k % 2 else -.001) if k < 20 else .02
            current = replace(state, body=BodyState([0, 0, clearance - .08], [0, 0, .2], [1, 0, 0, 0], [0, 0, 0]))
            view, state = step(model, current, None, space, advance=True)
            self.assertLessEqual(view.electrical.bus.I_A.max(), 30.)
            self.assertLess(abs(view.electrical.bus.residual_V), 1e-8)
            self.assertTrue(((view.duty >= 0) & (view.duty <= 1)).all())
            commands.append(view)
        self.assertTrue(all(view.command_weights.all() for view in commands[:20]))
        crossing = next(i for i, view in enumerate(commands) if not view.command_weights.any())
        self.assertGreaterEqual(crossing, 20)
        self.assertGreater(commands[crossing].control_command.rpm.mean(),
                           commands[crossing - 1].control_command.rpm.mean())

    def test_sensor_refresh_expiry_and_json_restart(self):
        zero = np.zeros(3)
        body = BodyState(zero, zero, [1, 0, 0, 0], zero)
        sensor = LimitedSensor(period_s=.01, max_age_s=.001)
        sampled = sensor.sample(SensorState(), 0, .001, body, np.zeros(4), [False] * 4, .02)
        with self.assertRaises(ObservationTimeout):
            sensor.sample(sampled, 2, .001, body, np.zeros(4), [False] * 4, .02)
        cfg = ScenarioResolver(ROOT).resolve("still_exit", overrides={
            "control_mode": "wet_switch", "observation_mode": "limited",
            "limited_sensor": {"delay_s": .002, "period_s": .003, "noise_std": 1e-6, "seed": 4},
            "timing": {"duration_s": .02},
            "reference": {"reference_start_s": 0., "reference_duration_s": .01},
        })
        model = prepare(cfg, ROOT)
        saved = []
        full = simulate(model, on_checkpoint=saved.append)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            path.write_text(json.dumps(checkpoint_snapshot(saved[6])))
            resumed = simulate(model, resume=load_checkpoint(path))
        self.assertEqual(resumed.status, "complete", resumed.report.failure)
        for name, value in full.history.arrays.items():
            np.testing.assert_array_equal(value[7:], resumed.history[name], err_msg=name)
