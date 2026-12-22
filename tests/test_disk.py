import unittest

import numpy as np

from amphisim.environment.local_surface import sample
from amphisim.environment.water_surface import StillWater
from amphisim.propeller.disk import DiskGrid, still_water_wetting


class DiskTests(unittest.TestCase):
    def test_static_layers_and_independent_rotors(self):
        angle = np.pi / 6
        axis = [np.sin(angle), 0, np.cos(angle)]
        grid = DiskGrid.build(np.tile(axis, (4, 1)), 0.1)
        hubs = np.column_stack((np.zeros((4, 2)), [0.08, -0.08, 0, 0.05]))
        hubs[-1, 2] = 0.1 * np.sin(angle)
        water = StillWater()
        points, velocity = grid.kinematics(np.eye(3), hubs, np.zeros_like(hubs), [0, 0, 2])
        np.testing.assert_allclose(velocity, np.cross([0, 0, 2], points - hubs[:, None, :]))
        surfaces = sample(water, points, 0.3)
        h0, hd, h = surfaces.clearances(points)
        np.testing.assert_array_equal(h0, hd)
        np.testing.assert_array_equal(h, hd)
        self.assertEqual(surfaces.source, ("still", "background", "detection"))
        wet = still_water_wetting(grid, np.eye(3), hubs[:, 2], h, 0.005)
        np.testing.assert_allclose(wet.geometric_fraction, [0, 1, 0.5, 0], atol=1e-12)
        np.testing.assert_allclose(wet.wet_fraction[:3], [0, 1, 0.5], atol=1e-12)
        self.assertGreater(wet.wet_fraction[3], 0)  # Finite transition band at exact geometric tangency.
        np.testing.assert_array_equal(wet.contact, [False, False, True, True])
        np.testing.assert_array_equal(wet.hub_in_water, [False, True, False, False])
        np.testing.assert_array_equal(wet.point_in_water, h < 0)
        for i in range(4):
            single = DiskGrid.build([axis], 0.1)
            one = still_water_wetting(single, np.eye(3), hubs[i:i+1, 2], h[i:i+1], 0.005)
            np.testing.assert_array_equal(wet.point_fraction[i], one.point_fraction[0])
        np.testing.assert_array_equal(sample(water, points, 0.3).clearances(points)[2], h)
