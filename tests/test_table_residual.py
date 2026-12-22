import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from amphisim.calibration.rebuild import failures, solve_nodes, specification, verify_cache
from amphisim.propeller.bemt import Blade
from amphisim.propeller.model import PropellerParams


class ResidualTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.prop = json.loads((root/"configs/propulsion/drive_7in.json").read_text())["propeller"]
        self.spec = specification(self.prop,json.loads((root/"configs/environments/still_water.json").read_text()))

    def test_geometry_and_stalled_station(self):
        blade = Blade.from_params(PropellerParams(**self.prop["params"]))
        self.assertEqual(len(blade.r),61)
        self.assertAlmostEqual(blade.dr.sum(),blade.radius-blade.root)
        spec = {**self.spec,"iterations":0}
        speeds = np.array([0.,120.])
        loads,res,state = solve_nodes(spec,speeds)
        np.testing.assert_array_equal(loads[:,0],0)
        bad = list(failures(spec,speeds,res,state))
        self.assertTrue(bad)
        self.assertTrue(all(x["rpm"]==120 for x in bad))
        self.assertEqual({x["medium"] for x in bad},{"air","water"})
        self.assertTrue(all(abs(x["rt"])+abs(x["rq"])>=spec["tolerance"] for x in bad))

    def test_corrupt_cache_cannot_load(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"publication.json").write_text('{"id":"corrupt"}')
            with self.assertRaises(ValueError):
                verify_cache(path,self.spec)
