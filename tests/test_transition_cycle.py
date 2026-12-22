from pathlib import Path
import unittest

import numpy as np

from amphisim.calibration.build_tables import load_exit_curve, load_reference_map
from amphisim.configuration import ScenarioResolver
from amphisim.propeller.transition import evaluate

ROOT = Path(__file__).resolve().parents[1]


class TransitionTests(unittest.TestCase):
    def setUp(self):
        snapshot = ScenarioResolver(ROOT).resolve("hover").snapshot()
        self.propeller = load_reference_map(ROOT, snapshot["propulsion"]["propeller"], snapshot["environment"])
        self.curve = load_exit_curve(ROOT)

    def test_edge_linear_and_dry_boundary(self):
        h = [np.nextafter(.005, 0), .005001]
        edge = evaluate(self.propeller, self.curve, [120]*2, [119.887778]*2, ["exiting"]*2, h, .001)
        np.testing.assert_allclose(edge.fr, .19025, atol=1e-5)
        np.testing.assert_array_equal(edge.fr_outside, [True]*2)
        np.testing.assert_allclose(edge.target[0], [.00761, .02974], atol=1e-5)
        np.testing.assert_array_equal(edge.target[1], [0, 0])
        linear = evaluate(self.propeller, self.curve, [120]*2, [119.887778]*2,
                          ["exiting"]*2, h, .001, strategy="linear")
        self.assertLess(linear.target[0, 0], edge.target[0, 0])

    def test_prescribed_cycle_uses_previous_and_actual_speed(self):
        p, c = self.propeller, self.curve
        air = p.lookup(120, "air")
        water = p.lookup(120, "water")
        for strategy in ("edge", "linear"):
            previous = np.ones(2)
            heights = np.r_[np.linspace(-p.params.D, p.params.D, 81), np.linspace(p.params.D, -p.params.D, 81)]
            for i, h in enumerate(heights):
                regime = "exiting" if i < 81 else "entering"
                result = evaluate(p, c, 120, 119.887778, regime, h, .001,
                                  strategy=strategy, coupled=True, memory_scale=1, previous_weight=previous)
                ceiling = np.clip(2 * (1 - max(h, 0) / (p.params.D / 2)), 0, 1)
                np.testing.assert_allclose(result.used, np.minimum(previous, ceiling))
                self.assertAlmostEqual(float(result.T_N), float(air.T_N + result.used[0] * (water.T_N-air.T_N)))
                self.assertAlmostEqual(float(result.Q_Nm), float(air.Q_Nm + result.used[1] * (water.Q_Nm-air.Q_Nm)))
                tau = np.sqrt((p.params.D / 2) / 9.80665) * (.25 + .5 * (result.target > result.used))
                np.testing.assert_allclose(result.next_weight,
                    result.used + (result.target-result.used)*(-np.expm1(-.001/tau)))
                previous = result.next_weight

    def test_impulse_converges_for_prescribed_exit(self):
        for strategy in ("edge", "linear"):
            impulses = []
            for dt in (.004, .002, .001):
                previous, impulse = None, np.zeros(2)
                for t in np.arange(round(.4 / dt)) * dt:
                    r = evaluate(self.propeller, self.curve, 120, 119.887778, "exiting",
                                 -.12 + .6*t, dt, memory_scale=.5, previous_weight=previous,
                                 strategy=strategy, coupled=True)
                    impulse += np.array([float(r.T_N), float(r.Q_Nm)]) * dt
                    previous = r.next_weight
                impulses.append(impulse)
            np.testing.assert_array_less(abs(impulses[2]-impulses[1]), abs(impulses[1]-impulses[0]))
