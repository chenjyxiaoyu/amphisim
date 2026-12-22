import unittest

import numpy as np

from amphisim.propeller.transition import DirectionState, classify
from amphisim.results.crossing import detect_crossings


class CrossingTests(unittest.TestCase):
    def test_periodic_and_zero_plateaus(self):
        t = np.arange(-250, 1751) / 1000
        h = 0.03 * np.sin(2 * np.pi * t)
        shifted = 0.03 * np.sin(2 * np.pi * (t - 0.1))
        events = detect_crossings(t, np.column_stack((h, shifted, h*0, -h)),
                                  ("M1", "M2", "M3", "M4"))
        first = [e for e in events if e.rotor_id == "M1"]
        np.testing.assert_allclose([e.time_s for e in first], [0, .5, 1, 1.5], atol=1e-14)
        self.assertEqual([e.direction for e in first], ["exit", "entry", "exit", "entry"])
        np.testing.assert_allclose([e.time_s for e in events if e.rotor_id == "M2"], [.1, .6, 1.1, 1.6], atol=1e-14)
        self.assertFalse(any(e.rotor_id == "M3" for e in events))
        self.assertEqual([e.time_s for e in detect_crossings(range(8),
                         np.array([-1, 0, 0, 1, 0, 1, -1, -1])[:, None], ("M1",))], [1, 5.5])

    def test_deep_median_and_direction_dwell(self):
        state = DirectionState(reference_rpm=100)
        def sample(state, t, h, f, rpm, rate):
            return classify(state, time_s=t, clearance_m=h, wet_fraction=f, min_local_m=h,
                            max_local_m=h, max_background_m=h, rpm=rpm,
                            radius_m=.1, band_m=.005, clearance_rate_mps=rate)
        for k in range(51):
            result = sample(state, k / 1000, -.2, 1, 200 + k, 0)
            state = result.candidate
            self.assertEqual(state.reference_valid, k == 50)
        self.assertEqual(state.reference_rpm, 225)
        state = sample(state, .051, -.003, .7, 900, .02).candidate
        for k in range(52, 58):
            result = sample(state, k / 1000, -.003 - k/1e6, .71, 1100, -.02)
            state = result.candidate
            self.assertEqual(result.regime, "entering" if k == 57 else "exiting")
            self.assertEqual(state.reference_rpm, 225)
