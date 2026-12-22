import unittest

import numpy as np

from amphisim.control.attitude_priority import PriorityState, AttitudePriority
from amphisim.control.observations import sample_ideal
from amphisim.core.frames import quaternion_from_zyx
from amphisim.core.types import BodyState, Reference


class AttitudePriorityTests(unittest.TestCase):
    def test_inversion_hysteresis_and_independent_integrator(self):
        law = AttitudePriority(1., 10., np.eye(3), (8, 5, 2), 1.)
        ref = Reference(0., [0, 0, 1], [0, 0, 0], 0.)
        state = PriorityState()
        for roll, rate, expected in ((0, 0, False), (55, 0, False), (180, 0, True),
                                     (40, 0, True), (10, .9, True), (10, .8, False)):
            body = BodyState(np.zeros(3), np.zeros(3),
                             quaternion_from_zyx(np.deg2rad(roll), 0., .2), [rate, 0., 0.])
            request = law.request(sample_ideal(body, np.zeros(4)), ref, state, .01)
            self.assertEqual(request.state.recovering, expected)
            if roll == 180:
                self.assertGreater(request.moment_B[0], 0.)
                self.assertEqual(request.moment_B[2], 0.)
                self.assertEqual(request.thrust_N, 0.)
            if roll == 0:
                self.assertLess(request.moment_B[2], 0.)
            state = request.feedback(0.)
            self.assertEqual(state.height_integral, 0.)
        self.assertEqual(law.request(sample_ideal(body, np.zeros(4)), ref, state, 2.).feedback(100.).height_integral, 1.)

    def test_roll_pulse_requests_opposing_torque(self):
        law = AttitudePriority(1., 10., np.diag([1., 2., 3.]), (8, 5, 2), 1.)
        body = BodyState(np.zeros(3), np.zeros(3), [1., 0., 0., 0.], [.2, 0., 0.])
        target = Reference(0., [0, 0, 0], [0, 0, 0], 0.)
        request = law.request(sample_ideal(body, np.zeros(4)), target, PriorityState(), .01)
        np.testing.assert_allclose(request.moment_B, [-2., 0., 0.])
        self.assertEqual(request.thrust_N, 10.)


class PriorityAllocationTests(unittest.TestCase):
    def test_unequal_bus_load_releases_yaw_before_reducing_collective(self):
        from dataclasses import replace
        from pathlib import Path
        from types import SimpleNamespace

        from amphisim.configuration import ScenarioResolver
        from amphisim.simulation.build import prepare

        root = Path(__file__).resolve().parents[1]
        model = prepare(ScenarioResolver(root).resolve("travel_exit"), root)
        converter = replace(model.priority_command,
                            rpm_grid=np.array([0., 100., 18100.]),
                            thrust_rows=np.array([[0., .005, 1.], [0., 1., 2.]]),
                            torque_rows=np.array([[0., 0., 0.], [0., .25, 1.]]))
        target = SimpleNamespace(thrust_N=4.279609277128827,
                                 moment_B=np.array([-.0348905290101556, .02703320089928249, .0023065433842489047]))
        outcome = converter.compute(target, np.full(4, 100 * np.pi / 30),
                                    np.repeat([[1.], [1.], [1.], [0.]], 2, axis=1))
        self.assertEqual(outcome.allocation_stage, 2)
        self.assertLess(outcome.thrust_N.sum(), target.thrust_N)
        np.testing.assert_allclose(outcome.achieved_wrench[1:3], target.moment_B[:2], atol=1e-12)
        self.assertTrue(outcome.limited.all())
        electrical = converter.electrical
        current = outcome.candidate_current_A
        required = electrical.ke_kt * outcome.rpm * np.pi / 30 + electrical.resistance * current
        bus = outcome.candidate_bus_V
        self.assertLessEqual(current.max(), 30.)
        self.assertTrue((required <= electrical.esc_gain * bus).all())
        self.assertAlmostEqual(bus * (electrical.open_circuit_V - bus),
                               electrical.battery_resistance * ((required / electrical.esc_gain) @ current),
                               places=12)

    def test_bus_fallback_stages_and_infeasible_request(self):
        from dataclasses import replace
        from pathlib import Path
        from types import SimpleNamespace

        from amphisim.configuration import ScenarioResolver
        from amphisim.simulation.build import prepare

        root = Path(__file__).resolve().parents[1]
        model = prepare(ScenarioResolver(root).resolve("travel_exit"), root)
        converter = replace(model.priority_command,
                            rpm_grid=np.array([0., 100., 18285.]),
                            thrust_rows=np.array([[0., .005, 1.], [0., 1., 2.]]),
                            torque_rows=np.array([[0., 0., 0.], [0., .25, 1.]]))
        speed = np.full(4, 100 * np.pi / 30)
        def compute(thrust, moment, water):
            request = SimpleNamespace(thrust_N=thrust, moment_B=np.array(moment))
            return converter.compute(request, speed, np.repeat(np.array(water)[:, None], 2, axis=1))
        yaw = compute(2.73054, [.02945, .12053, .10530], [1, 0, 0, 1])
        self.assertEqual(yaw.allocation_stage, 1)
        np.testing.assert_allclose(yaw.achieved_wrench, [2.73054, .02945, .12053, 0.], atol=2e-12)
        roll_pitch = compute(2., [0., -1., 0.], [1, 1, 1, 0])
        self.assertEqual(roll_pitch.allocation_stage, 3)
        self.assertAlmostEqual(roll_pitch.achieved_wrench[2], -.25)
        bounded = replace(converter.electrical, limit_current=np.zeros(4))
        converter = replace(converter, electrical=bounded)
        infeasible = compute(2., [0., -1., 0.], [1, 1, 1, 0])
        self.assertEqual(infeasible.allocation_stage, 4)
        np.testing.assert_array_equal(infeasible.duty, np.zeros(4))
        equal, degenerate = converter.allocation.mix(2., np.zeros(3), np.ones(4), np.zeros(4))
        self.assertTrue(degenerate)
        np.testing.assert_array_equal(equal, np.full(4, .5))
