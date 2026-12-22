from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.frames import rotation_WB
from amphisim.core.types import BodyState
from amphisim.simulation.build import prepare, required_capabilities
from amphisim.vehicle.definition import Geometry
from amphisim.vehicle.geometry import kinematics

ROOT = Path(__file__).resolve().parents[1]


def prepare_hover():
    config = ScenarioResolver(ROOT).resolve("hover")
    return prepare(config, ROOT, implementations=dict.fromkeys(required_capabilities(config), lambda: None))


class KinematicsTests(unittest.TestCase):
    def test_attitude_convention_round_trip(self):
        np.testing.assert_array_equal(rotation_WB([1, 0, 0, 0]), np.eye(3))
        half = np.sqrt(0.5)
        rotation = rotation_WB([half, 0, 0, half])
        body_vector = np.array([1.0, 2.0, 3.0])
        world_vector = rotation @ body_vector
        np.testing.assert_allclose(world_vector, [-2, 1, 3], atol=1e-12)
        np.testing.assert_allclose(rotation.T @ world_vector, body_vector, atol=1e-12)

    def test_fixed_order_and_m1_moment(self):
        geometry = prepare_hover().geometry
        self.assertEqual(geometry.rotor_ids, ("M1", "M2", "M3", "M4"))
        self.assertEqual(geometry.section_ids, ("hull", "arm_M1", "arm_M2", "arm_M3", "arm_M4"))
        points = kinematics(geometry, BodyState([0, 0, 0], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0]))
        np.testing.assert_allclose(np.cross(points.hub_arm_B[0], [0, 0, 1]),
                                   [0.1414213562373095, -0.1414213562373095, 0], atol=1e-12)
        for arms in (points.hub_arm_B, points.section_arm_B):
            with self.assertRaises(ValueError):
                arms.setflags(write=True)

    def test_pure_translation_uses_integer_time_at_every_point(self):
        model = prepare_hover()
        time_s = model.clock.time_s(3001)
        self.assertEqual(time_s, 3.001)
        velocity = np.array([2, -1, 3])
        points = kinematics(model.geometry, BodyState(
            time_s * velocity, velocity, [1, 0, 0, 0], [0, 0, 0],
        ))
        hub_xy = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * 0.1414213562373095
        arm_xy = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * 0.09882617918901872
        np.testing.assert_allclose(points.hub_W,
                                   np.column_stack((hub_xy + [6.002, -3.001], [9.083]*4)),
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(points.centers_W,
                                   np.column_stack((np.vstack(([0, 0], arm_xy)) + [6.002, -3.001],
                                                    [9.003]*5)),
                                   atol=1e-12, rtol=0)
        np.testing.assert_array_equal(points.hub_velocity_W, np.tile(velocity, (4, 1)))
        np.testing.assert_array_equal(points.section_velocity_W, np.tile(velocity, (5, 1)))

    def test_pure_rotation_with_offset_com_and_explicit_segments(self):
        mounts = [[1, 2, 3], [-1, 2, 3], [-1, -2, 3], [1, -2, 3]]
        segments = (("center", [0, 0, 0]), ("z", [0, 0, 1]), ("x", [1, 0, 0]),
                    ("y", [0, 1, 0]), ("xy", [1, 1, 0]))
        geometry = Geometry.from_mounts(("M1", "M2", "M3", "M4"), mounts, [1, 1, 1],
                                        sections=segments)
        self.assertEqual(geometry.section_ids, ("center", "z", "x", "y", "xy"))
        # A positive quarter turn about B-x maps B-y to W-z and B-z to -W-y.
        half = np.sqrt(0.5)
        points = kinematics(geometry, BodyState(
            [10, 20, 30], [0, 0, 0], [half, half, 0, 0], [0, 0, 2],
        ))
        np.testing.assert_allclose(points.hub_W,
                                   [[10, 18, 31], [8, 18, 31], [8, 18, 27], [10, 18, 27]],
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(points.centers_W,
                                   [[9, 21, 29], [9, 20, 29], [10, 21, 29], [9, 21, 30], [10, 21, 30]],
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(points.hub_velocity_W,
                                   [[-2, 0, 0], [-2, 0, -4], [6, 0, -4], [6, 0, 0]],
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(points.section_velocity_W,
                                   [[2, 0, -2], [2, 0, -2], [2, 0, 0], [0, 0, -2], [0, 0, 0]],
                                   atol=1e-12, rtol=0)

    def test_rejects_broadcastable_state_vectors(self):
        geometry = prepare_hover().geometry
        with self.assertRaisesRegex(ValueError, "three-vectors"):
            kinematics(geometry, BodyState([1], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0]))
