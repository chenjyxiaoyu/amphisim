import unittest
import numpy as np

from amphisim.validation.convergence import compare, impulse


class ConvergenceTest(unittest.TestCase):
    def test_interpolated_impulse_and_incomplete_window(self):
        t = np.array([0., .15, .3, .45])
        self.assertAlmostEqual(impulse(t, 2*t, .2), .08)
        self.assertIsNone(impulse(t, 2*t, .05))

    def test_pairing_preserves_missing_occurrence(self):
        def snapshot(times):
            return {"metrics":{"quaternion_wxyz":[1,0,0,0],"position_m":[0,0,0],"peak_tilt_deg":0, "peaks":{}, "impulses":{},
                "crossings":{"local":{"M1":[{"direction":"exit","occurrence":i+1,"time_s":t}
                                          for i,t in enumerate(times)]}}}}
        result = compare(snapshot([1.,2.]),snapshot([1.004]))
        self.assertEqual(len(result["unpaired"]),1)
        self.assertAlmostEqual(result["paired"][0]["difference_s"],-.004)
        self.assertEqual(len(result["investigate"]),2)
