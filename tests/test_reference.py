from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare


ROOT = Path(__file__).resolve().parents[1]


class CrossingReferenceTests(unittest.TestCase):
    def test_ramp_references_are_independent(self):
        for scenario in ("travel_exit", "spectrum_coupled_exit"):
            ref = prepare(ScenarioResolver(ROOT).resolve(scenario), ROOT).reference
            for t, z, vz in ((0., -.4, 0.), (2., -.4, .16), (4.5, 0., .16), (7., .4, 0.), (10., .4, 0.)):
                np.testing.assert_allclose(ref(t).position_W, [0., 0., z], atol=1e-15)
                np.testing.assert_allclose(ref(t).velocity_W, [0., 0., vz], atol=1e-15)

    def test_inclined_velocity_and_locked_conflict(self):
        resolver = ScenarioResolver(ROOT)
        model = prepare(resolver.resolve("attitude_priority_inclined_exit"), ROOT)
        dx = .8 * np.tan(np.deg2rad(35))
        time = np.linspace(0., 10., 1001)
        values = [model.reference(t) for t in time]
        s = np.clip((time - 2.) / 5., 0., 1.)
        rate = ((time >= 2.) & (time < 7.)) / 5.
        np.testing.assert_allclose([item.position_W for item in values], s[:, None] * [dx, 0., .8] + [0, 0, -.4], atol=1e-15)
        np.testing.assert_allclose([item.velocity_W for item in values], rate[:, None] * [dx, 0., .8], atol=1e-15)
        with self.assertRaisesRegex(ValueError, "incompatible with locked motion"):
            resolver.resolve("attitude_priority_inclined_exit", overrides={"motion_mode": "locked"})
