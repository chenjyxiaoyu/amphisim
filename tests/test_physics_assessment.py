import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from amphisim.results.assessment import assess
from amphisim.results.reader import open_archive
from amphisim.simulation.job import execute

ROOT = Path(__file__).resolve().parents[1]


class AssessmentTests(unittest.TestCase):
    def run_case(self, scenario="hover", level="full"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "run"
        options = SimpleNamespace(scenario=scenario, dt=None, duration=.01, initial_yaw_deg=None,
                                  output_dir=str(path), config_overrides=None,
                                  overrides={"recording": {"plots": False, "level": level}})
        _, result = execute(options, resource_root=ROOT, cancelled=lambda: False)
        self.assertEqual(result["status"], "complete", result)
        archive = open_archive(path)
        self.assertEqual(result["evaluation"], archive.assessment["evaluation"])
        return path, archive

    def test_hover_and_threshold(self):
        _, a = self.run_case()
        h = dict(a.history)
        h["position_world_m"] = h["position_world_m"].copy()
        h["position_world_m"][-1, 2] += .02
        before = h["position_world_m"].copy()
        base = assess(h, a.config)["evaluation"]
        strict = assess(h, a.config, {"height_m": .01})["evaluation"]
        self.assertEqual(base["geometry"]["local"]["status"], "no_event")
        self.assertEqual(base["convergence"]["status"], "not_assessed")
        self.assertEqual(base["mission"]["status"], "passed")
        self.assertEqual(strict["mission"]["status"], "failed")
        for key in base.keys() - {"mission"}:
            self.assertEqual(base[key], strict[key])
        np.testing.assert_array_equal(before, h["position_world_m"])

    def test_legacy_light_and_full(self):
        for level in ("summary", "trajectory", "full"):
            path, archive = self.run_case(level=level)
            file = path/"assessment.json"
            report = json.loads(file.read_text())
            del report["evaluation"]
            file.write_text(json.dumps(report))
            original = file.read_bytes()
            rebuilt = open_archive(path).assessment["evaluation"]
            self.assertEqual(file.read_bytes(), original)
            self.assertEqual(rebuilt["mission"]["status"], "passed" if level == "full" else "not_evaluable")
            self.assertEqual(rebuilt["physics"]["status"], "passed" if level == "full" else "unknown")

    def test_missing_invalid_cancelled(self):
        _, a = self.run_case()
        h = dict(a.history)
        del h["I"]
        self.assertEqual(assess(h, a.config)["evaluation"]["physics"]["status"], "unknown")
        h = dict(a.history)
        h["bus_residual_V"] = h["bus_residual_V"].copy()
        h["bus_residual_V"][2] = np.nan
        e = assess(h, a.config)["evaluation"]
        self.assertEqual(e["numerical"]["first_anomaly"]["step"], 2)
        self.assertEqual(e["mission"]["status"], "not_evaluable")
        failure = dict(phase="step", step=3, time_s=.003, error_type="BusSolveError")
        failed = assess({}, dict(a.config, status="failed", failure=failure))["evaluation"]
        self.assertEqual(failed["numerical"]["status"], "failed")
        self.assertEqual(failed["mission"]["status"], "not_evaluable")
        e = assess({}, dict(a.config, status="cancelled"))["evaluation"]
        self.assertEqual(e["mission"]["status"], "not_evaluable")
        self.assertEqual(e["geometry"]["local"]["status"], "unknown")

    def test_batch_and_single_surface(self):
        from amphisim.simulation.batch import run_batch
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"batch"
            summary = run_batch("spectrum_coupled_exit", [15], path, resource_root=ROOT,
                                overrides={"recording":{"level":"full"}, "timing":{"duration_s":.05},
                                           "reference":{"reference_start_s":0., "reference_duration_s":.02}})
            a = open_archive(path/"trial_0001")
            self.assertEqual(summary["evaluations"][0], a.assessment["evaluation"])
            h = dict(a.history)
            h["height_local_m"] = np.ones_like(h["height_local_m"])
            h["height_local_m"][0] = -1
            h["rpm_clipped"] = np.ones_like(h["rpm_clipped"])
            e = assess(h, a.config)["evaluation"]
            self.assertEqual(e["geometry"]["local"]["status"], "observed")
            self.assertEqual(e["geometry"]["background"]["status"], "no_event")
            self.assertEqual(e["numerical"]["status"], "passed")
            self.assertEqual(e["domains"]["rpm_lookup"]["first_anomaly"]["step"], 0)
            self.assertAlmostEqual(e["domains"]["rpm_lookup"]["outside_s"], .05)
            from amphisim.simulation.batch import summarize
            counts = summarize([dict(outcome="unstable", evaluation=e)])["evaluation_counts"]
            self.assertEqual(counts["domains"], {"outside": 1})
            del h["height_local_m"]
            e = assess(h, a.config)["evaluation"]
            self.assertEqual(e["geometry"]["local"]["status"], "unknown")
            self.assertEqual(e["geometry"]["background"]["status"], "no_event")

    def test_near_hover_without_optional_domain_flag(self):
        _, a = self.run_case("near_water_hover")
        h = dict(a.history)
        del h["near_outside"]
        x = h["height_local_m"].copy()
        x[2, 1] = -x[2, 1]
        h["height_local_m"] = x
        mission = assess(h, a.config)["evaluation"]["mission"]
        self.assertEqual(mission["status"], "failed")
        self.assertEqual(mission["first_anomaly"]["rotor"], "M2")
        self.assertLessEqual(mission["first_anomaly"]["step"], 2)
        del h["disk_min_clearance_m"]
        self.assertEqual(assess(h, a.config)["evaluation"]["mission"]["status"], "not_evaluable")

    def test_negative_residual_and_missing_domains(self):
        from amphisim.simulation.batch import summarize
        _, a = self.run_case()
        h = dict(a.history)
        r = h["solve_residual"].copy()
        r[3] = -1e-12
        e = assess(dict(h, solve_residual=r), a.config)["evaluation"]
        self.assertEqual(e["numerical"]["status"], "failed")
        e = assess({}, dict(a.config, status="cancelled"))["evaluation"]
        self.assertEqual(summarize([dict(outcome="incomplete", evaluation=e)])["evaluation_counts"]["domains"],
                         {"unknown":1})
