import unittest

import numpy as np

from amphisim.propeller.disk import DiskGrid
from amphisim.propeller.shallow_disk import advance_weights, targets


class ShallowDiskTests(unittest.TestCase):
    def setUp(self):
        self.grid = DiskGrid.build([[0., 0., 1.]], .0889)

    def test_exact_medium_endpoints_override_committed_history(self):
        for h, history, expected in ((.005, 1., 0.), (-.0889, 0., 1.)):
            points = np.full(self.grid.offset_B.shape[:2], h)
            a, lo, hi = targets(points, self.grid.load_weights, .005, .0889)
            used, candidate = advance_weights(a, lo, hi, np.full((1,2),history),
                                               dt=.001,radius=.0889,gravity=9.80665,scale=1.)
            np.testing.assert_array_equal(used, expected)
            np.testing.assert_array_equal(candidate, expected)

    def test_radial_loading_distinguishes_equal_wet_area(self):
        radii = np.linalg.norm(self.grid.offset_B,axis=-1)
        inner = np.where(radii < np.median(radii), -.02, .02)
        outer = -inner
        area = np.full_like(self.grid.load_weights, 1./inner.shape[-1])
        a, _, _ = targets(inner,area,.005,.0889)
        b, _, _ = targets(outer,area,.005,.0889)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-15)
        a, _, _ = targets(inner,self.grid.load_weights,.005,.0889)
        b, _, _ = targets(outer,self.grid.load_weights,.005,.0889)
        self.assertTrue((b>a).all())

    def test_tangent_and_reverse_trajectory_without_memory(self):
        points = np.broadcast_to(np.linspace(-.006,.006,120)[:,None,None],
                                 (120,*self.grid.offset_B.shape[:2]))
        a, lo, hi = targets(points,self.grid.load_weights,.005,.0889)
        reverse = targets(points[::-1],self.grid.load_weights,.005,.0889)[0]
        np.testing.assert_array_equal(reverse[::-1],a)
        self.assertTrue((np.diff(a,axis=0)<=0).all())
        self.assertTrue(((lo<=a) & (a<=hi)).all())
        with self.assertRaises(ValueError):
            targets(points,self.grid.load_weights,.005,.004)
