import json
from pathlib import Path
import unittest

import numpy as np

from amphisim.calibration.build_tables import load_near_water
from amphisim.propeller.near_water import evaluate

ROOT = Path(__file__).resolve().parents[1]


class NearWaterTests(unittest.TestCase):
    def test_bai_nodes_and_disabled_branch(self):
        raw = json.loads((ROOT / "configs/calibrations/near_water_bai_v1.json").read_text())
        R = .0889
        h = np.array([.1, .5, 1, 2, 4])
        indices = [raw["height_over_radius"].index(value) for value in h]
        for mode in ("bai025", "bai056"):
            table = load_near_water(ROOT, mode)
            profile = raw["profiles"][mode]
            ct = np.array(profile["thrust_coefficient"][0])
            cq = np.array(profile["torque_coefficient"][0])
            t = ct[-1]*1.225*(profile["rpm"][0]*np.pi/30*profile["radius_m"])**2*np.pi*R**2
            q = .05
            result = evaluate(table, background_clearance_m=h*R, radius_m=R, air_thrust_N=t, air_torque_Nm=q)
            np.testing.assert_allclose(result.thrust_increment_N, t*(ct[indices]/ct[-1]-1), atol=1e-13)
            np.testing.assert_allclose(result.torque_increment_Nm, q*(cq[indices]/cq[-1]-1), atol=1e-13)
            off = evaluate(None, background_clearance_m=h*R, radius_m=R, air_thrust_N=t, air_torque_Nm=q)
            np.testing.assert_array_equal(off.thrust_increment_N, 0)
            np.testing.assert_array_equal(off.torque_increment_Nm, 0)

    def test_far_clip_and_rotor_isolation(self):
        table = load_near_water(ROOT, "bai025")
        kwargs = dict(radius_m=.0889, air_thrust_N=3.4323275, air_torque_Nm=.051321966)
        initial = evaluate(table, background_clearance_m=[.48, .04, .04, .04], **kwargs)
        changed = evaluate(table, background_clearance_m=[.01, .04, .04, .04], **kwargs)
        np.testing.assert_array_equal(initial.height_clipped, [True, False, False, False])
        self.assertEqual(initial.thrust_increment_N[0], 0)
        self.assertEqual(initial.torque_increment_Nm[0], 0)
        np.testing.assert_array_equal(changed.thrust_increment_N[1:], initial.thrust_increment_N[1:])
        np.testing.assert_array_equal(changed.torque_increment_Nm[1:], initial.torque_increment_Nm[1:])
        wet = evaluate(table, background_clearance_m=.01, wet_fraction=1, **kwargs)
        self.assertFalse(wet.applicable)
        self.assertEqual(wet.thrust_increment_N, 0)

    def test_nonnode_loading_and_log_height_are_bilinear(self):
        table = load_near_water(ROOT, "bai025")
        radius = .0889
        loading = .75 * table.disk_loading[0] + .25 * table.disk_loading[1]
        h_ratio = np.sqrt(table.height_ratio[2] * table.height_ratio[3])
        thrust = loading * np.pi * radius**2
        result = evaluate(table, background_clearance_m=h_ratio*radius,
                          radius_m=radius, air_thrust_N=thrust, air_torque_Nm=.05)
        expected = .75 * table.gains[0, 2:4].mean(axis=0) + .25 * table.gains[1, 2:4].mean(axis=0)
        np.testing.assert_allclose([result.thrust_increment_N, result.torque_increment_Nm],
                                   expected * [thrust, .05], atol=1e-13, rtol=0)
        self.assertFalse(result.loading_clipped)
        self.assertFalse(result.height_clipped)
