import unittest

import numpy as np

from amphisim.propeller.contact_release import contact_weights, release_limit
from amphisim.propeller.exit import ExitCurve


class ContactBoundaryTests(unittest.TestCase):
    def test_smooth_band_has_no_overshoot_and_flat_endpoints(self):
        band = .005
        points = np.linspace(0, band, 1001)
        gate = release_limit(points, band)
        np.testing.assert_array_equal(release_limit([-band, 0, band / 2, band, 2 * band], band),
                                      [1., 1., .5, 0., 0.])
        self.assertTrue(np.all(np.diff(gate) <= 0))
        self.assertLess(abs(gate[1] - gate[0]) / (points[1]-points[0]), 1.)
        self.assertLess(abs(gate[-1] - gate[-2]) / (points[1]-points[0]), 1.)

    def test_dry_reset_repeat_and_fast_reimmersion(self):
        target = np.array([[.8, .4]])
        prior = np.array([[.3, .2]])

        def sample(a, state, clearance, scale=1.):
            return contact_weights(a, state, np.array([0.]), .0889, 9.80665, .001,
                                   scale, release_limit([clearance], .005))

        used, updated = sample(np.zeros_like(target), prior, -.001)
        np.testing.assert_array_equal(used, prior)
        self.assertTrue(np.all(updated < prior))
        dry, reset = sample(target, prior, .005)
        np.testing.assert_array_equal(dry, np.zeros_like(target))
        np.testing.assert_array_equal(reset, dry)
        np.testing.assert_array_equal(sample(target, prior, .005)[1], reset)
        np.testing.assert_array_equal(prior, [[.3, .2]])
        np.testing.assert_array_equal(sample(target, reset, .006)[0] * [300., 10.], dry)
        restart, next_state = sample(target, reset.copy(), -.001)
        np.testing.assert_array_equal(restart, dry)
        self.assertTrue(np.all(next_state > 0.))
        np.testing.assert_array_equal(sample(target, reset, -.001)[1], next_state)
        np.testing.assert_array_equal(sample(target, None, -.001)[0], target)
        np.testing.assert_array_equal(sample(target, prior, -.001, scale=0.)[0], target)
        with self.assertRaises(ValueError):
            sample(target, np.array([.3, .2]), -.001)

    def test_exit_strategy_endpoints_and_zero_reference(self):
        curve = ExitCurve(1., [-1., .35], [1., 0.], [1., 0.])
        r, g, band = .0889, 9.80665, .005
        rpm = np.array([.7, 1.5]) * 60 / np.sqrt(r/g)
        kwargs = dict(radius_m=r, gravity_mps2=g, band_m=band)
        a, raw, _ = curve.target(0., rpm, strategy="linear", **kwargs)
        b, _, _ = curve.target(0., rpm, strategy="edge", **kwargs)
        np.testing.assert_allclose(raw, [.7, 1.5], atol=1e-15)
        np.testing.assert_allclose(a, b, atol=1e-15)
        a, raw, outside = curve.target([band, np.nextafter(band, np.inf)], 0.,
                                       strategy="linear", **kwargs)
        self.assertTrue(outside.all())
        self.assertTrue(np.all(raw < .7))
        self.assertTrue(np.all(a[0] > 0))
        self.assertFalse(a[1].any())
        bounds, _, _ = curve.target(np.array([-1., .35]) * r * .7, rpm[0],
                                    strategy="edge", **kwargs)
        np.testing.assert_allclose(bounds, [[1, 1], [0, 0]], atol=1e-15)
        with self.assertRaises(ValueError):
            curve.target(0., np.nan, strategy="edge", **kwargs)
