"""Acceptance tests at the resolved configuration and independent decision boundary."""

from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.control_port import ControlFrame, Decision, Stamp
from amphisim.core.types import BodyState, Reference
from amphisim.nominal import build_nominal
from amphisim.simulation.build import prepare, prepare_control

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = {"control_protocol": "research_v1", "control_mode": "hold_example"}


def frame(duty=(.1, .2, .3, .4), now=.01):
    return ControlFrame(
        now, .001, Reference(now, [0, 0, 1], [0, 0, 0], 0),
        BodyState([0, 0, 1], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0]),
        [100, 200, 300, 400], (False,) * 4,
        Stamp(now, now), Stamp(now, now), Stamp(now, now),
        duty, 0., (((False,) * 4, 1),),
    )


class ControlPortTests(unittest.TestCase):
    def test_independent_hold_and_restore(self):
        config = ScenarioResolver(ROOT).resolve("still_exit", overrides=RESEARCH)
        bound = prepare_control(config, ROOT)
        first = bound.initial_state([0.] * 4, 0.)
        result = bound.compute(frame(), first)
        restored = bound.decode_state(bound.encode_state(result.next_state))
        second = bound.compute(frame(now=.011), restored)
        np.testing.assert_array_equal(second.duty, [.1, .2, .3, .4])
        self.assertEqual((first, result.next_state, second.next_state), (0, 1, 2))
        self.assertEqual(bound.compute(frame(), first).next_state, 1)
        self.assertEqual(bound.nominal.rotor_ids, ("M1", "M2", "M3", "M4"))

    def test_startup_rejects_invalid_research_configuration(self):
        resolver = ScenarioResolver(ROOT)
        for settings, message in [
            ({"control_mode": "missing"}, "unknown research"),
            ({"controller_version": 2}, "controller_version"),
            ({"controller_params": {"gain": 1}}, "controller_params"),
            ({"observation_mode": "ideal"}, "limited observations"),
            ({"control_protocol": "scenario_v1"}, "legacy control ID"),
        ]:
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, message):
                resolver.resolve("still_exit", overrides=RESEARCH | settings)
        legacy = resolver.resolve("hover")
        self.assertNotIn("control_protocol", legacy.snapshot()["scenario"])
        self.assertIsNotNone(prepare(legacy, ROOT).pid)

    def test_frame_and_decision_own_read_only_values(self):
        duty = np.array([.1, .2, .3, .4])
        position = np.zeros(3)
        candidate = replace(frame(duty), body=replace(frame().body, position_W=position))
        timestamp = np.array(.01)
        yaw = np.array(0.)
        sample = replace(candidate, now_s=timestamp, body_time=Stamp(timestamp, timestamp),
                         reference=Reference(timestamp, [0, 0, 1], [0, 0, 0], yaw))
        timestamp[()] = 10.
        yaw[()] = 2.
        self.assertEqual((sample.now_s, sample.body_time.arrived_s, sample.reference.yaw_rad), (.01, .01, 0.))
        result = Decision(duty, 0)
        duty[:] = 0.
        position[:] = 1.
        np.testing.assert_array_equal(candidate.held_duty, [.1, .2, .3, .4])
        np.testing.assert_array_equal(result.duty, [.1, .2, .3, .4])
        np.testing.assert_array_equal(candidate.body.position_W, [0., 0., 0.])
        for value in (candidate.held_duty, candidate.body.position_W, candidate.shaft_speed_radps, result.duty):
            with self.assertRaises(ValueError):
                value.setflags(write=True)

    def test_invalid_frames_and_states(self):
        sample = frame()
        for changes in [
            {"shaft_speed_radps": [1, 2]}, {"shaft_speed_radps": [1, 2, 3, np.nan]},
            {"held_since_s": .02}, {"shaft_time": Stamp(.009, .02)},
            {"period_s": 0.}, {"wet_switch": (True,) * 3}, {"wet_switch": None},
            {"held_duty": [0., 0., 0., 1.1]},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(sample, **changes)
        with self.assertRaises(ValueError):
            Stamp(.01, .009)
        with self.assertRaises(ValueError):
            Decision([0., 0., 0., -.1], 0)
        config = ScenarioResolver(ROOT).resolve("still_exit", overrides=RESEARCH)
        bound = prepare_control(config, ROOT)
        with self.assertRaisesRegex(ValueError, "state envelope"):
            bound.decode_state(bound.encode_state(0) | {"state_version": 2})

    def test_object_variants_and_allowed_measurement_positive_control(self):
        class ShaftProbe:
            def __init__(self, nominal):
                self.nominal = build_nominal(nominal.export())

            def compute(self, observation, state):
                voltage = self.nominal.powertrain.battery.open_circuit_voltage_V
                speed = observation.shaft_speed_radps
                return Decision(speed / (100 * voltage), state + 1)

        resolver = ScenarioResolver(ROOT)
        research = resolver.resolve("still_exit", overrides=RESEARCH)
        first = prepare_control(research, ROOT)
        probe = replace(first, algorithm=ShaftProbe(first.nominal))
        baseline = prepare(resolver.resolve("still_exit"), ROOT)
        variants = [
            ({}, {"factor": "open_circuit_voltage_V", "multiplier": .9}),
            ({}, {"factor": "thrust_water_N", "multiplier": .9}),
            ({"added_mass_scale": .9}, None),
            ({"contact_model": "disk_shallow"}, None),
        ]
        for overrides, trial in variants:
            with self.subTest(overrides=overrides, trial=trial):
                plant = prepare(resolver.resolve("still_exit", overrides=overrides), ROOT,
                                plant_trial=trial)
                if trial and trial["factor"] == "open_circuit_voltage_V":
                    self.assertLess(plant.powertrain.battery.open_circuit_voltage_V,
                                    baseline.powertrain.battery.open_circuit_voltage_V)
                elif trial:
                    self.assertNotEqual(plant.propeller_map.source_sha256,
                                        baseline.propeller_map.source_sha256)
                else:
                    for key, value in overrides.items():
                        self.assertEqual(plant.configuration["scenario"][key], value)

                next_control = prepare_control(
                    resolver.resolve("still_exit", overrides=RESEARCH | overrides), ROOT)
                self.assertEqual(first.nominal.sha256, next_control.nominal.sha256)
                after = replace(next_control, algorithm=ShaftProbe(next_control.nominal)).compute(frame(), 0)
                np.testing.assert_array_equal(after.duty, probe.compute(frame(), 0).duty)
                self.assertEqual(after.next_state, 1)
        changed = replace(frame(), shaft_speed_radps=[400, 300, 200, 100])
        np.testing.assert_array_equal(probe.compute(changed, 0).duty, probe.compute(frame(), 0).duty[::-1])
        self.assertFalse(np.array_equal(probe.compute(changed, 0).duty, probe.compute(frame(), 0).duty))
        nominal = build_nominal(first.nominal.export())
        self.assertEqual(nominal.propeller.source_sha256, baseline.propeller_map.source_sha256)
        self.assertAlmostEqual(nominal.powertrain.battery.open_circuit_voltage_V,
                               baseline.powertrain.battery.open_circuit_voltage_V)
        self.assertGreater(nominal.hydrostatics(replace(frame().body, position_W=[0, 0, -.1]))[0], 0.)
        self.assertEqual(json.loads(json.dumps(first.encode_state(0))), first.encode_state(0))

    def test_invalid_vehicle_order_is_rejected_at_resolution(self):
        import shutil
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(ROOT / "configs", root / "configs")
            config_file = root / "configs/vehicles/quad_x_1400.json"
            config = json.loads(config_file.read_text())
            config["rotors"][0], config["rotors"][1] = config["rotors"][1], config["rotors"][0]
            config_file.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "rotor order"):
                ScenarioResolver(root).resolve("still_exit", overrides=RESEARCH)
