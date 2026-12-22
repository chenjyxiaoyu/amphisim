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

    def test_changed_payload_and_stale_geometry_cannot_be_reused(self):
        from hashlib import sha256
        from amphisim.calibration.rebuild import fingerprint, TABLE_ID

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            table, residuals = path/"table.npz", path/"station_residuals.npz"
            rpm = np.array([0.,40000.])
            np.savez(table,rpm=rpm,thrust=[[0.,1.],[0.,2.]],torque=[[0.,.1],[0.,.2]])
            np.savez(residuals,rpm=rpm,residuals=np.zeros((2,2,61,2)))
            metadata = {"id":TABLE_ID,"status":"published","spec":self.spec,
                        "spec_sha256":fingerprint(self.spec),"table_sha256":sha256(table.read_bytes()).hexdigest(),
                        "residual_sha256":sha256(residuals.read_bytes()).hexdigest()}
            (path/"publication.json").write_text(json.dumps(metadata))
            self.assertEqual(verify_cache(path,self.spec)[0].rpm_grid[-1],40000.)
            with self.assertRaisesRegex(ValueError,"provenance"):
                verify_cache(path,{**self.spec,"stations":62})
            table.write_bytes(table.read_bytes()+b"corrupt")
            with self.assertRaisesRegex(ValueError,"provenance"):
                verify_cache(path,self.spec)

    def test_water_root_station_at_120_rpm_under_the_prescribed_swirl_bound(self):
        from amphisim.propeller.bemt import polar

        params = PropellerParams(**self.prop["params"])
        blade = Blade.from_params(params)
        r, chord = blade.r[0], blade.chord[0]
        rho, mu = self.spec["fluids"]["water"]
        omega = 120 * np.pi / 30
        swirl = np.linspace(0, .5, 513)[:, None]
        axial = np.linspace(1e-4 * blade.radius / r, 1, 1025)[None, :]
        inflow = np.arctan2(axial, 1 - swirl)
        speed_ratio = np.hypot(axial, 1 - swirl)
        cl, cd = polar(blade.beta[0] - inflow, rho * omega * r * speed_ratio * chord / mu)
        distance = min(r - blade.root, blade.radius - r)
        loss = np.maximum(2 / np.pi * np.arccos(np.exp(
            -params.B * distance / (2 * r * np.sin(np.maximum(inflow, 1e-4))))), .02)**.75
        coefficient = params.B * chord / (8 * np.pi * r) * speed_ratio**2
        rt = coefficient * (cl * np.cos(inflow) - cd * np.sin(inflow)) - loss * axial**2
        rq = coefficient * (cl * np.sin(inflow) + cd * np.cos(inflow)) - loss * axial * swirl
        rows, cols = np.nonzero(rt[:, :-1] * rt[:, 1:] <= 0)
        self.assertGreater(len(rows), 0)
        self.assertGreater(np.min(abs(rt) + abs(rq)), self.spec["tolerance"])
        fraction = rt[rows, cols] / (rt[rows, cols] - rt[rows, cols+1])
        torque_on_thrust_root = rq[rows, cols] + fraction * (rq[rows, cols+1] - rq[rows, cols])
        self.assertEqual(rows[torque_on_thrust_root.argmin()], len(swirl)-1)
        self.assertGreater(torque_on_thrust_root.min(), .016)
