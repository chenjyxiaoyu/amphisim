from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from amphisim.calibration.build_tables import load_exit_curve, load_reference_map
from amphisim.configuration import ScenarioResolver
from amphisim.propeller.entry import VentilationParams, cavitation_diagnostic
from amphisim.propeller.transition import evaluate

ROOT = Path(__file__).resolve().parents[1]


class CavitationTests(unittest.TestCase):
    def test_pressure_speed_and_zero_speed(self):
        params = VentilationParams(atmospheric_pressure_Pa=30000, ventilation="off")
        h = np.array([-.01, -.01, 0, .01])
        rpm = np.array([6000, 12000, 0, 12000])
        result = cavitation_diagnostic(params, h, rpm, [1, 1, .5, 0], radius_m=.0889,
                                       gravity_mps2=9.80665, water_density=998)
        expected = (30000 - 2330 + 998*9.80665*.01) / (.5*998*(.75 * (2*np.pi*rpm[:2]/60) * .0889)**2)
        np.testing.assert_allclose(result.sigma[:2], expected)
        np.testing.assert_allclose(result.factor[:2], np.clip(expected, .005, 1)**1.5)
        np.testing.assert_array_equal(result.valid, [True, True, False, False])
        np.testing.assert_array_equal(result.sigma[2:], 0)
        np.testing.assert_array_equal(result.factor[2:], 1)
        higher = cavitation_diagnostic(replace(params, atmospheric_pressure_Pa=60000), h, rpm,
                                       [1,1,.5,0], radius_m=.0889, gravity_mps2=9.80665, water_density=998)
        self.assertTrue(np.all(higher.sigma[:2] > result.sigma[:2]))
        with self.assertRaisesRegex(ValueError, "pressure"):
            VentilationParams(atmospheric_pressure_Pa=2000)

    def test_wet_and_exit_diagnostics_do_not_modify_dry_or_exit_loads(self):
        snap = ScenarioResolver(ROOT).resolve("hover").snapshot()
        p = load_reference_map(ROOT, snap["propulsion"]["propeller"], snap["environment"])
        args = (p, load_exit_curve(ROOT), [12000]*4, [119.887778]*4,
                ["entering", "entering", "exiting", "dry"], [-.03, -.001, -.002, .02], .001)
        params = VentilationParams(atmospheric_pressure_Pa=30000, ventilation="off")
        enabled = evaluate(*args, ventilation=params)
        disabled = evaluate(*args, ventilation=replace(params, cavitation=False))
        self.assertTrue(np.all(enabled.T_N[:2] < disabled.T_N[:2]))
        self.assertTrue(np.all(enabled.Q_Nm[:2] < disabled.Q_Nm[:2]))
        np.testing.assert_array_equal(enabled.T_N[2:], disabled.T_N[2:])
        np.testing.assert_array_equal(enabled.Q_Nm[2:], disabled.Q_Nm[2:])
        np.testing.assert_array_equal(enabled.cavitation.valid, [True, True, True, False])
        np.testing.assert_array_equal(disabled.cavitation.factor, np.ones(4))
        self.assertEqual(enabled.T_N[-1], p.lookup(12000, "air").T_N)
