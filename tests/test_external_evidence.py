from pathlib import Path
import unittest
import numpy as np
from amphisim.calibration.fit_exit import external_check, normalized, trial_partition


class ExternalEvidenceTest(unittest.TestCase):
    def test_full_trial_holdout_and_missing_channel(self):
        with self.assertRaises(ValueError):
            trial_partition(["trial-a"],["trial-a","trial-b"])
        trial_partition(["trial-a"],["trial-b"])
        self.assertIsNone(normalized(np.array([[-1,100,2,np.nan],[0,200,1,np.nan]]),3))

    def test_external_counts_and_nodes(self):
        report = external_check(Path(__file__).resolve().parents[1])
        for field,count in (("wT",56),("wQ",57)):
            self.assertEqual(report["fit"][field]["pairs"],count)
            np.testing.assert_allclose(report["fit"][field]["delta"],np.zeros(14),rtol=0,atol=1e-12)
        for name,count in (("slow",19),("fast",0),("high",25),("low",25)):
            channels = report["external_checks"]["fig3_"+name]["channels"]
            self.assertEqual(channels["wT"]["count"],count)
            self.assertIsNone(channels["wQ"]["rmse"])
