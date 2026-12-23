import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.validation.cases import BENCHMARK_CASE
from amphisim.validation.performance_baseline import validate_case
from amphisim.validation.profile_steps import ArchiveProfile


class PerformanceBaselineTest(unittest.TestCase):
    def test_runtime_control_clock_and_archive_geometry_are_enforced(self):
        model = {
            "scenario_id": "spectrum_coupled_exit",
            "scenario": {"recording": {"level": "full", "plots": False}},
            "environment": {"water_surface": {"seed": 15}},
            "background_wave": {
                "seed": 15,
                **dict.fromkeys(("omega_radps", "amplitude_m", "phase_rad", "wavevector_radpm"), [0] * 48),
            },
            "control_clock": {"period_s": .001, "stride": 1},
            "wake_clock": {"period_s": .01, "stride": 10, "active": True},
        }
        runtime = {"wake_period_s": .01, "control_period_s": .001, "duration_s": 10.,
                   "dt_s": .001, "intervals": 10000, "first_sample_step": 0}
        validate_case(BENCHMARK_CASE, model, runtime, 10001, 1001)
        with self.assertRaisesRegex(ValueError, "workload mismatch"):
            validate_case(BENCHMARK_CASE, model, {**runtime, "control_period_s": .002}, 10001, 1001)
        with self.assertRaisesRegex(ValueError, "workload mismatch"):
            validate_case(BENCHMARK_CASE, model, runtime, 10001, 10001)

    def test_profile_collects_100_consecutive_intervals_per_second(self):
        fractions = np.ones((10001, 4))
        fractions[4000:5000, 0] = .5
        fractions[5000:] = 0.

        def simulate_interval():
            return None

        with TemporaryDirectory() as directory:
            path = Path(directory)
            np.savez(path / "history.npz", disk_wet_fraction=fractions)
            profile = ArchiveProfile(path)
            for index in range(10000):
                simulate_interval()
                profile.progress(index + 1, 10000)
            profile.publish(path)
            report = json.loads((path / "hotspots.json").read_text())
        windows = report["windows"]
        self.assertEqual([(w["first_step"], w["last_step"]) for w in windows],
                         [(1000 * i + 1, 1000 * i + 100) for i in range(10)])
        counts = {}
        for regime, row in report["regimes"].items():
            measured = next(f for f in row["functions"] if f["name"] == "simulate_interval")
            counts[regime] = measured["calls"]
        self.assertEqual(counts, {"all_wet": 400, "interface": 100, "all_dry": 500})
