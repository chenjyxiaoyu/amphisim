import unittest

import numpy as np

from amphisim.backends.numpy_backend import BodySolveError, solve
from amphisim.core.frames import rotation_WB
from amphisim.core.types import BodyState, LoadTerms
from amphisim.vehicle.assembly import angular_damping_term, assemble, pulse_term, rotor_terms
from amphisim.vehicle.definition import DryBody


class BodyDynamicsTests(unittest.TestCase):
    def test_three_milliseconds_of_free_fall(self):
        dry = DryBody(1.4, np.diag([0.02464, 0.02464, 0.04368]), 9.80665, 0.2)
        state = BodyState([0, 0, 0], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0])
        loads = assemble()
        for step in range(3):
            result = solve(dry, state, loads, 0.001, step=step)
            state = result.next_body
            self.assertIsNotNone(state)
        np.testing.assert_allclose(state.position_W, [0, 0, -0.000044129925], atol=1e-15, rtol=0)
        np.testing.assert_allclose(state.velocity_W, [0, 0, -0.02941995], atol=1e-15, rtol=0)

    def test_balanced_force_and_principal_axis_torque(self):
        dry = DryBody(2, np.diag([2, 3, 4]), 10, 0.2)
        state = BodyState([0, 0, 0], [1, -2, 3], [1, 0, 0, 0], [0, 0, 0])
        loads = assemble(LoadTerms(
            ("lift", "pulse", "diagnostic"), ("hull", "hull", "hull"), ("v1",) * 3,
            [True, True, False], [[0, 0, 20], [0, 0, 0], [100, 0, 0]],
            [[0, 0, 0], [2, 0, 0], [0, 10, 0]],
        ))
        np.testing.assert_array_equal(loads.force_W, [0, 0, 20])
        np.testing.assert_array_equal(loads.moment_B, [2, 0, 0])
        result = solve(dry, state, loads, 0.1)
        np.testing.assert_allclose(result.angular_acceleration_B, [1, 0, 0], atol=1e-14)
        np.testing.assert_allclose(2 * result.next_body.velocity_W, [2, -4, 6], atol=1e-14)
        np.testing.assert_allclose(dry.inertia_B @ result.next_body.angular_velocity_B, [0.2, 0, 0])
        expected_q = [0.9999968750146484, 0.002499992187536621, 0, 0]
        np.testing.assert_allclose(result.next_body.quaternion_wxyz, expected_q, atol=1e-14, rtol=0)
        self.assertAlmostEqual(np.linalg.norm(result.next_body.quaternion_wxyz), 1.0)

    def test_locked_coupled_inertia_and_final_sample(self):
        dry = DryBody(2, np.diag([2, 3, 4]), 0, 0.2)
        state = BodyState([7, 8, 0], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0])
        direction = [1, 0, 1, 1, 0, 0]
        loads = assemble(LoadTerms(("pulse",), ("hull",), ("v1",), [True], [[5, 0, 3]], [[4, 0, 0]]),
                         added_inertia=np.outer(direction, direction))
        result = solve(dry, state, loads, 0.1, mode="locked")
        np.testing.assert_allclose(result.acceleration_W, [0, 0, 0.625], atol=1e-14)
        np.testing.assert_allclose(result.angular_acceleration_B, [1.125, 0, 0], atol=1e-14)
        np.testing.assert_allclose(result.constraint, [-3.25, 0, 0, 0, 0, 0], atol=1e-14)
        np.testing.assert_allclose(result.next_body.position_W, [7, 8, 0.003125], atol=1e-14)
        np.testing.assert_array_equal(result.next_body.velocity_W[:2], [0, 0])
        self.assertGreater(result.next_body.quaternion_wxyz[1], 0)
        self.assertLess(result.residual, 1e-14)
        acceleration = np.r_[result.acceleration_W, result.angular_acceleration_B]
        np.testing.assert_allclose(result.effective_inertia @ acceleration,
                                   result.equation_rhs + result.constraint, atol=1e-14)
        final = solve(dry, state, loads, 0.1, mode="locked", advance=False)
        self.assertIsNone(final.next_body)
        np.testing.assert_array_equal(final.constraint, result.constraint)

    def test_rotor_balance_and_inertia_selection(self):
        arm = 0.1414213562373095
        arms = np.array([[arm, arm, 0.08], [-arm, arm, 0.08],
                         [-arm, -arm, 0.08], [arm, -arm, 0.08]])
        ids = ("M1", "M2", "M3", "M4")
        axes = np.tile([0, 0, 1], (4, 1))
        equal = rotor_terms(ids, np.eye(3), arms, axes, np.ones(4), np.zeros((4, 3)), version="fixture")
        loads = assemble(equal, added_mass_kg=1, carried_inertia=np.eye(6) * 2)
        np.testing.assert_array_equal(loads.force_W, [0, 0, 4])
        np.testing.assert_array_equal(loads.moment_B, [0, 0, 0])
        single = rotor_terms(ids, np.eye(3), arms, axes, [1, 0, 0, 0], np.zeros((4, 3)), version="fixture")
        np.testing.assert_allclose(assemble(single).moment_B, [arm, -arm, 0], atol=1e-14)
        np.testing.assert_array_equal(np.diag(loads.extra_inertia), [3, 3, 3, 2, 2, 2])
        with self.assertRaisesRegex(ValueError, "either a scalar mass or a matrix"):
            assemble(added_mass_kg=1, added_inertia=np.eye(6))
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            assemble(carried_inertia=-np.eye(6))

    def test_torque_free_world_angular_momentum_converges(self):
        dry = DryBody(2, np.diag([2, 3, 4]), 0, 0.2)
        omega_initial = [1, 2, 3]
        momentum_initial = [2, 6, 12]
        loads = assemble()
        errors = []
        for dt_s, steps in ((0.002, 50), (0.001, 100)):
            state = BodyState([0, 0, 0], [0, 0, 0], [1, 0, 0, 0], omega_initial)
            for step in range(steps):
                result = solve(dry, state, loads, dt_s, step=step)
                state = result.next_body
            momentum = rotation_WB(state.quaternion_wxyz) @ (dry.inertia_B @ state.angular_velocity_B)
            errors.append(np.linalg.norm(momentum - momentum_initial))
            self.assertAlmostEqual(np.linalg.norm(state.quaternion_wxyz), 1.0)
        self.assertLess(errors[1], 0.6 * errors[0])
        self.assertLess(errors[1], 0.005)

    def test_pulse_envelope_and_damping_energy(self):
        middle = assemble(pulse_term(3, 2, 2, [2, -4]))
        np.testing.assert_array_equal(middle.moment_B, [2, -4, 0])
        for time_s in (1, 2, 4, 5):
            np.testing.assert_array_equal(assemble(pulse_term(time_s, 2, 2, [2, -4])).moment_B, [0, 0, 0])
        dry = DryBody(2, np.diag([2, 3, 4]), 0, 0.2)
        final_errors = []
        for dt_s, steps in ((0.01, 10), (0.005, 20)):
            state = BodyState([0, 0, 0], [0, 0, 0], [1, 0, 0, 0], [2, 0, 0])
            energy = 4.0
            for step in range(steps):
                loads = assemble(angular_damping_term(dry.inertia_B, state.angular_velocity_B, 0.5,
                                                      sectional=False))
                state = solve(dry, state, loads, dt_s, step=step).next_body
                next_energy = 0.5 * state.angular_velocity_B @ dry.inertia_B @ state.angular_velocity_B
                self.assertLess(next_energy, energy)
                energy = next_energy
            final_errors.append(abs(energy - 4 * np.exp(-0.3)))
        self.assertLess(final_errors[1], 0.6 * final_errors[0])

    def test_assembled_inertia_and_dynamic_failure_context(self):
        from amphisim.core.types import BodyLoads

        extra = np.eye(6)
        loads = assemble(added_inertia=extra)
        extra[2, 2] = -3
        self.assertEqual(loads.extra_inertia[2, 2], 1)
        with self.assertRaises(ValueError):
            loads.extra_inertia.setflags(write=True)
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            BodyLoads(np.zeros(3), np.zeros(3), extra, ())
        dry = DryBody(2, np.diag([2, 3, 4]), 0, 0.2)
        state = BodyState([0, 0, 0], [np.nan, 0, 0], [1, 0, 0, 0], [0, 0, 0])
        with self.assertRaises(BodySolveError) as failure:
            solve(dry, state, loads, 0.001, step=17)
        self.assertEqual(failure.exception.step, 17)
        self.assertEqual(failure.exception.time_s, 0.017)
        self.assertEqual(failure.exception.channel, "rigid_body")
        self.assertTrue(np.isinf(failure.exception.residual))
        self.assertEqual(failure.exception.matrix[2, 2], 3)
