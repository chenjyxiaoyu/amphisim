from pathlib import Path
import unittest

import numpy as np

from amphisim.calibration.build_tables import load_exit_curve
from amphisim.configuration import ScenarioResolver
from amphisim.core.types import BodyState
from amphisim.simulation.build import prepare
from amphisim.simulation.prescribed import evaluate_prescribed

ROOT = Path(__file__).resolve().parents[1]


class PrescribedTests(unittest.TestCase):
    def test_crossing_uses_geometry_even_when_load_direction_is_debounced(self):
        model = prepare(ScenarioResolver(ROOT).resolve("hover"), ROOT, fixed_duty=True)
        times = np.arange(-25, 76)/100
        heights = .03*np.sin(2*np.pi*times)
        bodies = [BodyState([0,0,h-.08], [0,0,.06*np.pi*np.cos(2*np.pi*t)], [1,0,0,0], [0]*3)
                  for t, h in zip(times, heights, strict=True)]
        rpm = np.tile([120,150,180,200], (times.size,1))
        samples, events = evaluate_prescribed(model, load_exit_curve(ROOT), times, bodies, rpm,
                                              initial_reference_rpm=[120]*4, coupled=True, memory_scale=1)
        self.assertEqual(len(events), 8)
        np.testing.assert_allclose([event.time_s for event in events], [0]*4 + [.5]*4, atol=1e-12)
        np.testing.assert_allclose(samples[25].hub_clearance_m[2], [0]*4, atol=1e-12)
        self.assertEqual(samples[25].directions[0].regime, "exiting")
        self.assertFalse(samples[25].directions[0].candidate.reference_valid)
        self.assertEqual(samples[25].directions[0].candidate.reference_source, "estimated")
        self.assertEqual(len(set(samples[25].loads.T_N)), 4)
        np.testing.assert_allclose(samples[25].loads.used, samples[24].loads.next_weight)

    def test_stationary_tilt_uses_disk_area_not_hub_wetting(self):
        from amphisim.core.frames import quaternion_from_zyx

        model = prepare(ScenarioResolver(ROOT).resolve("hover"), ROOT, fixed_duty=True)
        theta = .45
        body = BodyState([0,0,.015-.08*np.cos(theta)], [0]*3,
                         quaternion_from_zyx(theta,0,0), [0]*3)
        samples, events = evaluate_prescribed(model, load_exit_curve(ROOT), [0], [body], [[120]*4])
        item = samples[0]
        wet = item.disk_wetting.wet_fraction
        lanes = np.array([direction.regime == "undecided" for direction in item.directions])
        self.assertTrue(lanes.any())
        np.testing.assert_allclose(item.loads.target[lanes], np.repeat(wet[lanes,None], 2, axis=1))
        self.assertFalse(events)
        self.assertTrue(all(item.candidate.reference_source == "conservative_endpoint" for item in samples[0].directions))

    def test_nonuniform_motion_updates_memory_over_outgoing_interval(self):
        model = prepare(ScenarioResolver(ROOT).resolve("hover"), ROOT, fixed_duty=True)
        samples, _ = evaluate_prescribed(
            model, load_exit_curve(ROOT), [0, .001, .004],
            [BodyState([0,0,h-.08], [0,0,.5], [1,0,0,0], [0]*3) for h in (-.05,-.005,.015)],
            [[120]*4]*3, coupled=True, memory_scale=1, initial_reference_rpm=[120]*4,
        )
        second = samples[1].loads
        tau = np.sqrt((model.propeller_map.params.D / 2) / 9.80665) * (
            .25 + .5 * (second.target > second.used)
        )
        expected = second.used + (second.target-second.used)*(-np.expm1(-.003/tau))
        np.testing.assert_allclose(second.next_weight, expected)
