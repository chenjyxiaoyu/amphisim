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
        from unittest.mock import patch
        from amphisim.calibration.rebuild import rebuild, TABLE_ID

        def analytic(spec, rpm):
            state = np.zeros((2,len(rpm),61,2))
            return np.array([rpm,2*rpm,rpm/10,rpm/5]), state, state

        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp, patch("amphisim.calibration.rebuild.solve_nodes",side_effect=analytic):
            target = Path(tmp)
            path = target/TABLE_ID
            with patch("amphisim.calibration.rebuild.verify_cache",side_effect=ValueError("damaged")):
                rejected = rebuild(root,target)
            self.assertFalse(path.exists())
            self.assertFalse(rejected["eligible_for_11"])
            self.assertEqual(json.loads((target/"build_report.json").read_text())["failed_gate"],"publication")
            self.assertTrue(rebuild(root,target)["eligible_for_11"])
            self.assertEqual(verify_cache(path,self.spec)[0].rpm_grid[-1],40000.)
            with self.assertRaisesRegex(ValueError,"provenance"):
                verify_cache(path,{**self.spec,"stations":62})
            publication = path/"publication.json"
            metadata = json.loads(publication.read_text())
            metadata["holdout"]["rpm"] = [50.]
            publication.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,"holdout"):
                verify_cache(path,self.spec)
            table = path/"table.npz"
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

    def test_independent_root_scan(self):
        from amphisim.calibration.station_scan import scan
        row, field = scan(self.spec, "water", 120., 0)
        self.assertEqual(field["rt"].shape, (513, 1025))
        self.assertGreater(row["min_abs_rq_on_rt_zero"], .016)
        self.assertGreater(row["grid_min_l1"], 1e-5)
        self.assertEqual(row["classification"], "constraint_suspected")
        self.assertLess(row["max_recheck_delta"], 1e-12)

    def test_original_station_failure_blocks_refinement_and_publication(self):
        from amphisim.calibration.rebuild import rebuild, TABLE_ID
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            report = rebuild(Path(__file__).resolve().parents[1], target, iterations=0)
            self.assertEqual(report["failed_gate"], "original_residuals")
            self.assertEqual(report["checked_nonzero"], 48800)
            self.assertIsNone(report["holdout"])
            self.assertFalse((target/TABLE_ID).exists())
            self.assertTrue((target/"build_report.json").exists())

    def test_qualification_positive_path_on_analytic_fixture(self):
        from unittest.mock import patch
        from amphisim.calibration.rebuild import qualify
        from amphisim.propeller.static_map import StaticTable
        # Synthetic monotone loads isolate gate logic from actual failed BEMT nodes.
        calls = []
        def analytic(spec, rpm):
            calls.append(rpm.copy())
            t = (rpm/1000)**2
            state = np.zeros((2,len(rpm),61,2))
            return np.array([t,2*t,t/100,t/50]), state, state
        rpm = np.arange(401)*100.
        columns, _, _ = analytic(self.spec,rpm)
        report = {}
        with patch("amphisim.calibration.rebuild.solve_nodes",side_effect=analytic):
            table, _ = qualify(self.spec,StaticTable(rpm,columns[:2],columns[2:]),report)
        holdout = report["holdout"]
        self.assertGreater(len(table.rpm_grid),446)
        self.assertFalse(np.isin(holdout["rpm"], np.concatenate(calls[:-3])).any())
        self.assertLess(min(holdout["rpm"]),1.)
        self.assertGreater(max(holdout["rpm"]),39999.)
        self.assertIn(119.887778,holdout["rpm"])
        self.assertEqual(len(holdout["inverse"]),2)
        self.assertEqual(holdout["tolerance_exceeded_rpm"],[])

    def test_strict_residual_threshold(self):
        state = np.zeros((2,1,61,2))
        res = np.zeros_like(state)
        res[1,0,0,0] = 1e-5
        self.assertEqual(len(list(failures(self.spec,[100],res,state))),1)
