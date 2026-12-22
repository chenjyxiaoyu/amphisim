import unittest

import numpy as np

from amphisim.core.types import relax
from amphisim.environment.wake_grid import WakeGrid, depression
from amphisim.environment.local_surface import clearance_rates, sample
from amphisim.environment.water_surface import StillWater


class WakeTests(unittest.TestCase):
    def test_analytic_symmetry_and_moving_derivative(self):
        hubs = np.array([[-.1, -.1], [.1, -.1], [-.1, .1], [.1, .1]])
        z = np.zeros(4)
        d = np.full(4, .006)
        origin = [0, 0, 0]
        zero = depression(origin, hubs, hubs*0, .09, 0., z, z)
        np.testing.assert_array_equal(np.r_[zero[0], zero[1], zero[2]], 0.)
        tau, p = .1, .02
        for _ in range(80):
            z = relax(z, p, .001, tau)
        np.testing.assert_allclose(z, np.full(4, p*(1-np.exp(-.08/tau))), atol=1e-16)
        np.testing.assert_allclose(depression(origin, hubs, hubs*0, .09, 0., d, z)[1], 0, atol=1e-15)
        p0 = np.array([.03, .012, .02])
        speed = np.array([[.2, -.1]])
        center = hubs[:1]
        width, width_rate, depth, depth_rate = .09, .04, d[:1], .015
        wake = lambda p: depression(p, center, speed, width, width_rate, depth, depth_rate)
        eps = 1e-6
        for velocity in (np.zeros(3), np.array([.4, .3, -.1])):
            def advance(t):
                point = p0 + t*velocity
                return point[2] - depression(point, center+t*speed, speed, width+t*width_rate, width_rate,
                                             depth+t*depth_rate, depth_rate)[0]
            current = sample(StillWater(), p0, 0, wake=wake)
            self.assertAlmostEqual(clearance_rates(current, velocity)[2], (advance(eps)-advance(-eps))/(2*eps), places=8)
            np.testing.assert_array_equal(current.local.velocity_W, 0)

    def test_frame_causality_symmetry_and_remap(self):
        grid = WakeGrid.build(.08, .19, 9.80665)
        frame = grid.initialize([0, 0])
        hubs = np.array([[-.1, -.1], [.1, -.1], [-.1, .1], [.1, .1]])
        width = np.full(4, .09)
        head = np.full(4, .02)
        kw = dict(dt_s=.001, hubs=hubs, width=width)
        zero = grid.advance(frame, next_step=1, stride=1, center=[0, 0], head=head*0, **kw)
        np.testing.assert_array_equal(zero.eta_m, 0.)
        pending = grid.advance(frame, next_step=1, stride=2, center=[0, 0], head=head, **kw)
        self.assertEqual(pending.step, 0)
        np.testing.assert_array_equal(grid.sample(pending, [0, 0, 0])[0], 0.)
        first = grid.advance(pending, next_step=2, stride=2, center=[0, 0], head=head, **kw)
        self.assertEqual(first.step, 2)
        self.assertGreater(np.linalg.norm(first.eta_m), 0)
        np.testing.assert_allclose(first.eta_m, first.eta_m[::-1, ::-1], atol=1e-18)
        positive = grid.sample(first, [.027, .019, 0])
        negative = grid.sample(first, [-.027, -.019, 0])
        np.testing.assert_allclose(positive[1], -negative[1], atol=1e-16)
        reference = grid.advance(first, next_step=3, stride=1, center=[0, 0], head=head, **kw)
        moved = grid.advance(first, next_step=3, stride=1, center=[.401, -.319], head=head, **kw)
        self.assertGreater(abs(moved.center_m[0]), .2)
        for a, b in zip(grid.sample(reference, [.03, .01, 0]), grid.sample(moved, [.03, .01, 0]), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-16)
