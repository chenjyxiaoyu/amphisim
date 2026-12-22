import json
from pathlib import Path
import unittest

import numpy as np

from amphisim.environment.local_surface import clearance_rates, sample
from amphisim.environment.spectrum import Components, generate
from amphisim.environment.water_surface import LinearWaves, StillWater

ROOT = Path(__file__).resolve().parents[1]


class WaveTests(unittest.TestCase):
    def test_travel_phase_and_path_rates(self):
        wave = LinearWaves(generate("travel", period_s=1.4, amplitude_m=.035, direction_rad=np.pi/2))
        p = np.array([0., .13, -.05])
        t, eps = .21, 1e-6
        omega = 2*np.pi/1.4
        k = omega**2/9.80665
        phase = omega*t-k*p[1]
        actual = wave.sample(p, t)
        self.assertAlmostEqual(actual.eta_m, .035*np.sin(phase))
        np.testing.assert_allclose(actual.slope, [0, -.035*k*np.cos(phase)], atol=1e-13)
        self.assertAlmostEqual(actual.eta_rate_mps, .035*omega*np.cos(phase))
        self.assertGreater(abs(actual.velocity_W[2]), .02)
        self.assertAlmostEqual(wave.sample(p + [0, omega/k*t, 0], 2*t).eta_m, actual.eta_m)
        rates = []
        for v in (np.zeros(3), [0, -3, .02], [0, 3, .02]):
            v = np.array(v)
            high = p + eps*v
            low = p - eps*v
            diff = ((high[2] - wave.sample(high, t+eps).eta_m)
                    - (low[2] - wave.sample(low, t-eps).eta_m)) / (2*eps)
            rate = clearance_rates(sample(wave, p, t), v)[2]
            self.assertAlmostEqual(diff, rate, places=8)
            rates.append(rate)
        self.assertLess(rates[1], rates[0])
        self.assertGreater(rates[2], 0)
        zero = LinearWaves(generate("travel", period_s=1.4)).sample(p, t)
        for name in ("eta_m", "eta_rate_mps", "slope", "velocity_W", "acceleration_W"):
            np.testing.assert_array_equal(getattr(zero, name), getattr(StillWater().sample(p, t), name))

    def test_fixed_spectrum_and_finite_bottom(self):
        values = json.loads((ROOT / "data/spectrum_48_seed15.json").read_text())
        fixture = Components.from_fixed(values)
        self.assertEqual(fixture.omega_radps.size, 48)
        self.assertAlmostEqual(4*np.sqrt(np.sum(fixture.amplitude_m**2)/2), .1, places=13)
        k = np.linalg.norm(fixture.wavevector_radpm, axis=1)
        np.testing.assert_allclose(9.80665*k*np.tanh(k), fixture.omega_radps**2, rtol=1e-12)
        order = np.random.default_rng(2).permutation(48)
        replay = Components(fixture.omega_radps[order], fixture.amplitude_m[order],
                            fixture.phase_rad[order], fixture.wavevector_radpm[order], 1.)
        p = np.array([[.12, -.04, -1.], [0., 0., -.35]])
        transposed = Components.from_fixed({**values, "wavevector_radpm": fixture.wavevector_radpm.T,
                                            "wavevector_layout": "2xn"})
        np.testing.assert_array_equal(transposed.wavevector_radpm, fixture.wavevector_radpm)
        a, b = LinearWaves(fixture).sample(p, .21), LinearWaves(replay).sample(p, .21)
        self.assertEqual(a.velocity_W[0, 2], 0)
        np.testing.assert_allclose(a.velocity_W, b.velocity_W, atol=1e-15)
        finite = generate("finite", depth_m=.13, period_s=.8, wave_height_m=.08, phase_rad=np.pi/2)
        sample0 = LinearWaves(finite).sample([0., 0., -.13], 0.)
        self.assertAlmostEqual(sample0.eta_m, .04)
        self.assertEqual(sample0.velocity_W[2], 0)
        for mode in ("random", "spectrum"):
            args = dict(period_s=.8, depth_m=1., significant_height_m=.1, direction_rad=.5, seed=15)
            first, second = generate(mode, **args), generate(mode, **args)
            np.testing.assert_array_equal(first.phase_rad, second.phase_rad)
            np.testing.assert_array_equal(first.wavevector_radpm, second.wavevector_radpm)
            self.assertAlmostEqual(4*np.linalg.norm(first.amplitude_m)/np.sqrt(2), .1)
