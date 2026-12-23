import unittest

from amphisim.validation.cases import BENCHMARK_CASE
from amphisim.validation.equivalence_benchmark import summarize


class FormalBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {"commits": ["old", "new"], "repetitions": 5, "freeze_sha256": "frozen"}
        self.rows = [self.row("warmup", commit, 1) for commit in self.protocol["commits"]]
        for number in range(1, 6):
            order = self.protocol["commits"][::1 if number % 2 else -1]
            self.rows.extend(self.row(number, commit, 100 if commit == "old" else 80) for commit in order)
        self.rows.extend(self.row("dense", commit, 200, case="spectrum_coupled_exit")
                         for commit in self.protocol["commits"])

    @staticmethod
    def row(number, commit, value, case=BENCHMARK_CASE):
        return {
            "round": number, "commit": commit, "case": case, "profile": False,
            "verified": True, "return_code": 0, "sampled_peak_process_threads": 1,
            "path": f"{number}-{commit}",
            "simulation_phase_ns": {"total": value, "step": 1, "record": 1},
            "job_phase_ns": {"wake_finish_and_compress": 1, "publish_archive": 1},
            "process_wall_ns": value, "peak_rss_bytes": 100 if commit == "old" else 60,
            "sampled_temporary_allocated_peak_bytes": 1, "sampled_temporary_logical_peak_bytes": 1,
            "output_bytes": {"history.npz": 1},
        }

    def test_thresholds_are_independent_and_exclude_warmup_and_dense(self):
        result = summarize(self.protocol, self.rows)
        self.assertEqual(result["candidate_over_baseline"]["simulation_ns"], .8)
        self.assertFalse(result["targets"]["simulation_ns"]["passed"])
        self.assertTrue(result["targets"]["peak_rss_bytes"]["passed"])

    def test_rejects_misordered_trials(self):
        self.rows[4], self.rows[5] = self.rows[5], self.rows[4]
        with self.assertRaisesRegex(ValueError, "alternation"):
            summarize(self.protocol, self.rows)

    def test_rejects_unverified_or_multithreaded_measurement(self):
        self.rows[2]["sampled_peak_process_threads"] = 2
        with self.assertRaisesRegex(ValueError, "verified single-thread"):
            summarize(self.protocol, self.rows)
