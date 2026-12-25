"""Independent entry points for migrated controllers."""

from dataclasses import replace
import json
from math import expm1
from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.control_port import ControlFrame, Stamp
from amphisim.core.types import BodyState, Reference
from amphisim.nominal import bind_control_snapshot
from amphisim.simulation.build import prepare, prepare_control
from amphisim.validation.control_migration import PassthroughLaw, _comparison

ROOT = Path(__file__).resolve().parents[1]


def settings(scenario, mode, **overrides):
    return ScenarioResolver(ROOT).resolve(scenario, overrides={
        "control_protocol": "research_v1", "control_mode": mode, **overrides,
    })


def frame_at(now=0., *, sampled=None, period=.001, z=.4, target=.4, speed=1000.,
             switches=(False,) * 4, runs=None, held=(.1,) * 4):
    stamp = Stamp(now if sampled is None else sampled, now)
    return ControlFrame(
        now, period, Reference(now, [0, 0, target], [0, 0, 0], 0.),
        BodyState([0, 0, z], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0]),
        [speed] * 4, switches, stamp, stamp, stamp, held, 0.,
        ((switches, 1),) if runs is None else runs,
    )


class PolicyTests(unittest.TestCase):
    def test_pid_fixed_frame_and_state_round_trip(self):
        policy = prepare_control(settings("hover", "pid"), ROOT)
        frame = frame_at()
        state = policy.initial_state(frame.held_duty, 0.)
        decision = policy.compute(frame, state)
        np.testing.assert_allclose(decision.duty, [0.5551167003140158] * 4, atol=1e-12, rtol=0)
        resumed = policy.decode_state(json.loads(json.dumps(policy.encode_state(decision.next_state))))
        self.assertEqual(resumed, decision.next_state)

    def test_pid_multirate_switches_use_the_physics_tick_and_keep_integral(self):
        policy = prepare_control(settings("still_exit", "pid", timing={"control_period_s": .005}), ROOT)
        dry, wet = (False,) * 4, (True,) * 4
        frame = frame_at(now=.005, period=.005, z=-.01, target=0., switches=wet,
                         runs=((dry, 2), (wet, 3)))
        before = policy.initial_state(frame.held_duty, 0.)
        first = policy.compute(frame, before)
        alpha = -expm1(-.001 / .05)
        expected = 0.
        for indicator in (0., 1., 1., 1.):
            expected += (indicator - expected) * alpha
        np.testing.assert_allclose(first.next_state.detection, [expected] * 4, atol=1e-15)
        np.testing.assert_array_equal(first.diagnostics.load_weights, np.zeros((4, 2)))
        self.assertAlmostEqual(first.next_state.integral, .005 * .01)
        first_wet = policy.compute(frame_at(z=-.01, switches=wet), before)
        np.testing.assert_array_equal(first_wet.diagnostics.load_weights, np.ones((4, 2)))
        with self.assertRaises(TypeError):
            replace(frame, buoyancy_N=999.)

        next_frame = frame_at(.01, period=.005, z=-.01, target=0., switches=wet, runs=((wet, 5),))
        restored = policy.decode_state(json.loads(json.dumps(policy.encode_state(first.next_state))))
        replay = policy.compute(next_frame, restored)
        uninterrupted = policy.compute(next_frame, first.next_state)
        self.assertEqual(replay.next_state, uninterrupted.next_state)
        np.testing.assert_array_equal(replay.duty, uninterrupted.duty)

    def test_load_aware_sampling_interval_duplicate_smoothing_and_restart(self):
        bound = prepare_control(settings("still_exit", "load_aware", nominal_water_uncertainty_m=0.), ROOT)
        base = bound.algorithm.estimator
        estimator = replace(
            base, inertia=np.full(4, .0002), torque_endpoints=lambda speed: (np.full(4, .1), np.full(4, .9)),
            drives=(lambda duty, speed: (np.full(4, .6), np.zeros(4, dtype=bool)),),
        )
        bound = replace(bound, algorithm=replace(bound.algorithm, estimator=estimator))
        state = bound.initial_state([.1] * 4, 0.)
        self.assertEqual(state.estimate.commands, ((0., (.1,) * 4),))
        f0 = frame_at(z=0., target=.4, speed=100.)
        d0 = bound.compute(f0, state)
        self.assertEqual(d0.next_state.estimate.commands, ((0., tuple(d0.duty)),))

        f1 = frame_at(.005, sampled=.004, period=.005, z=0., speed=102.)
        evaluation = bound.algorithm.evaluate(f1, d0.next_state)
        prior, torque, _, raw, _, confidence, _ = evaluation.evidence
        np.testing.assert_allclose(torque, .6 - .0002 * (102. - 100.) / .004, atol=1e-14)
        np.testing.assert_allclose(raw, .5, atol=1e-14)
        target = prior + confidence[:, None] * (np.array([.5**estimator.gamma, .5]) - prior)
        old = np.asarray(d0.next_state.estimate.weights)
        np.testing.assert_allclose(evaluation.weights, old + (target - old) * -expm1(-.005 / estimator.tau_s))
        f2 = frame_at(.006, sampled=.004, z=0., speed=102.)
        duplicate = bound.algorithm.evaluate(f2, evaluation.next_state)
        self.assertEqual(set(duplicate.evidence[-1]), {"duplicate"})
        np.testing.assert_array_equal(duplicate.weights, evaluation.weights)
        restored = bound.decode_state(json.loads(json.dumps(bound.encode_state(evaluation.next_state))))
        actual = bound.compute(f2, restored)
        self.assertIsNone(_comparison(6, .006, duplicate.decision(), actual, bound.nominal.rotor_ids))

    def test_load_aware_air_and_upper_law_passthrough(self):
        bound = prepare_control(settings("attitude_priority_hover", "load_aware"), ROOT)
        alternative = replace(bound, algorithm=replace(bound.algorithm, law=PassthroughLaw(bound.algorithm.law)))
        f0 = frame_at(switches=(True,) * 4)
        state = bound.initial_state(f0.held_duty, 0.)
        expected = bound.compute(f0, state)
        self.assertFalse(expected.next_state.estimate.commands)
        np.testing.assert_array_equal(expected.diagnostics.load_weights, np.zeros((4, 2)))
        actual = alternative.compute(f0, state)
        self.assertIsNone(_comparison(0, 0., expected, actual, bound.nominal.rotor_ids))

    def test_research_decisions_depend_on_approved_observations_not_plant_trials(self):
        baseline = settings("still_exit", "pid")
        nominal_plant = ScenarioResolver(ROOT).resolve("still_exit")
        changed_plant = ScenarioResolver(ROOT).resolve("still_exit", overrides={
            "contact_model": "disk_shallow", "added_mass_scale": 2.,
        })
        plant = prepare(changed_plant, ROOT, plant_trial={"components": [
            {"factor": "open_circuit_voltage_V", "multiplier": .9},
            {"factor": "torque_water_Nm", "multiplier": 1.1},
        ]})
        nominal = prepare(nominal_plant, ROOT)
        self.assertNotEqual(plant.propeller_map.source_sha256, nominal.propeller_map.source_sha256)
        self.assertLess(plant.powertrain.battery.open_circuit_voltage_V,
                        nominal.powertrain.battery.open_circuit_voltage_V)
        for mode in ("pid", "load_aware"):
            with self.subTest(mode=mode):
                a = prepare_control(baseline if mode == "pid" else settings("still_exit", mode), ROOT)
                b = prepare_control(settings("still_exit", mode, contact_model="disk_shallow", added_mass_scale=2.), ROOT)
                frame = frame_at(z=.02, target=.05)
                state = a.initial_state(frame.held_duty, 0.)
                expected = a.compute(frame, state)
                actual = b.compute(frame, state)
                self.assertEqual(a.nominal.sha256, b.nominal.sha256)
                self.assertIsNone(_comparison(0, 0., expected, actual, a.nominal.rotor_ids))
                measured = replace(frame, body=replace(frame.body, position_W=[0, 0, .04]))
                self.assertFalse(np.array_equal(a.compute(measured, state).duty, expected.duty))

    def test_nominal_reconstruction_and_invalid_state_rejection(self):
        bound = prepare_control(settings("still_exit", "load_aware"), ROOT)
        rebuilt = bind_control_snapshot(
            bound.mode, bound.nominal, json.loads(json.dumps(bound.tuning_snapshot())),
            parameters=bound.parameters_snapshot(), version=bound.registration.version,
        )
        f0 = frame_at(z=-.1, target=-.05)
        state = bound.initial_state(f0.held_duty, 0.)
        a, b = bound.compute(f0, state), rebuilt.compute(f0, state)
        self.assertIsNone(_comparison(0, 0., a, b, bound.nominal.rotor_ids))
        broken = bound.encode_state(a.next_state)
        broken["state"]["estimate"]["commands"] = None
        with self.assertRaisesRegex(ValueError, "controller state"):
            bound.decode_state(broken)

    def test_estimator_timing_incompatible_at_assembly(self):
        for options in ({"period_s": .01}, {"delay_s": .009}, {"max_age_s": .01}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "shaft validity deadline"):
                prepare_control(settings("still_exit", "load_aware", limited_sensor=options), ROOT)

    def test_comparison_marks_rotor_for_shaft_evidence_and_restored_duty(self):
        ids = ("M1", "M2", "M3", "M4")
        diff = _comparison(2, .002, {"duty": [0., 0., 0., 0.]}, {"duty": [0., 0., .01, 0.]}, ids)
        self.assertEqual((diff["step"], diff["t_s"], diff["field"], diff["rotor_id"], diff["actual"]),
                         (2, .002, "duty[2]", "M3", .01))
        expected = {"load_evidence": [None, None, None, None, [[0.] * 4, [0.] * 4]]}
        actual = {"load_evidence": [None, None, None, None, [[0.] * 4, [0., .1, 0., 0.]]]}
        self.assertEqual(_comparison(2, .002, expected, actual, ids)["rotor_id"], "M2")
