import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from dataclasses import replace
import numpy as np
from amphisim.validation.recovery_staged import prepared, Pair, capture_trial,snapshot
from amphisim.validation.joint import WAVE


class FastArchive(unittest.TestCase):
    def test_identical_snapshots(self):
        c = Pair(WAVE)
        model,common = prepared(c)
        model = replace(model,clock=replace(model.clock,intervals=30))
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            mem = {}
            capture_trial(base/"disk",c,model,common)
            capture_trial(base/"ram",c,model,common,memory=mem)
            self.assertFalse((base/"ram"/c.label/"native.npz").exists())
            a = snapshot(base/"disk"/c.label)
            b = snapshot(base/"ram"/c.label,mem)
            for k,expected in a.pop("states").items():
                np.testing.assert_array_equal(b["states"][k],expected)
            b.pop("states")
            self.assertEqual(a,b)
