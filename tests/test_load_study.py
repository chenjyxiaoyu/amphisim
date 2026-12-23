import unittest
import numpy as np

from amphisim.validation.load_matrix import trajectory


class LoadStudy(unittest.TestCase):
    def test_prescribed_round_trip(self):
        t, h, v = trajectory(.09, .2, -.1)
        self.assertTrue(np.all(np.diff(t) > 0))
        np.testing.assert_allclose(np.diff(h)/np.diff(t), v[:-1], atol=1e-10)
        self.assertEqual((h[0], max(h), h[-1]), (-.18, .18, -.18))
        for z in (.004999, .005, .005001):
            self.assertEqual(list(h).count(z), 2)

    def test_unobserved_and_zero_load(self):
        from amphisim.validation.load_matrix import exposure
        T = np.array([[2.], [np.nan], [1.]])
        active = np.ones_like(T, bool)
        r = exposure(np.array([0., .5, 2.]), ["M"], T, np.zeros_like(T), active, active)["M"]
        self.assertEqual(r["denominator"]["T_Ns"], 1.)
        self.assertEqual(r["unknown_s"], 1.5)
        self.assertIsNone(r["outside_load_fraction"]["Q"])

    def test_joint_low(self):
        from amphisim.validation.drive_response import JOINT
        from amphisim.configuration import ScenarioResolver
        from amphisim.simulation.build import prepare
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        m = prepare(ScenarioResolver(root).resolve("still_exit"), root, plant_trial=JOINT)
        sides = m.manifest()["propulsion_sides"]
        for group, field in [("motor", "esc_gain"), ("battery", "open_circuit_voltage_V")]:
            self.assertAlmostEqual(sides["plant"][group][field], .9*sides["controller"][group][field])

    def test_resolution(self):
        from amphisim.validation.closed_pairs import resolution
        for values in [(1,2,1.1,.9), (1,1.1,2,2.2), (1,1,1,1)]:
            self.assertEqual(resolution(*values)["rank"], "unresolved")
        self.assertEqual(resolution(2,4,2.1,4.1)["rank"], "positive")

    def test_missing_domain_has_no_denominator(self):
        from amphisim.validation.load_matrix import exposure
        x = np.ones((2,1))
        r = exposure(np.array([0.,1.]),["M"],x,x,x>0,None)["M"]
        self.assertEqual(r["status"], "unknown")
        self.assertIsNone(r["outside_s"])
        self.assertIsNone(r["denominator"]["Q_Nms"])

    def test_crossing_rate_ignores_touch_and_brackets_plateau(self):
        from amphisim.validation.load_matrix import crossing_rates
        h = np.array([[-1.],[0.],[-1.],[0.],[0.],[2.]])
        rows = crossing_rates(np.arange(6.), h, 100+h, ("M",), "test")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["rate"],1.)
        self.assertEqual(rows[0]["rpm"],99.)
        self.assertEqual(rows[0]["t_s"],3.)

    def test_selection_tie_uses_file_and_distinct_nominal(self):
        from amphisim.validation.closed_pairs import select
        def case(name, rpm):
            return dict(file=name,rpm=rpm,up=.1,down=-.2,
                        edge={"exit":{"T_impulse":[1]}},linear={"exit":{"T_impulse":[2]}})
        rows = [case("b",200),case("c",120),case("a",300)]
        chosen = select(dict(cases=rows,nominal_rpm=119.9))["anchors"]
        self.assertEqual([r["file"] for r in chosen],["a","c"])

    def test_drive_limit_duration_edges(self):
        from amphisim.validation.drive_response import intervals
        np.testing.assert_allclose(intervals([True,False,True,True],.001),[[0,.001],[.002,.004]])

    def test_coverage_requires_same_direction_and_both_coordinates(self):
        from amphisim.validation.anchor_coverage import match
        anchor = dict(rpm=100,up=.2,down=-.1)
        events = [dict(rate=-.1,rpm=100),dict(rate=.2,rpm=115)]
        self.assertFalse(match(events,anchor,"exit")["covered"])
        self.assertTrue(match(events,anchor,"entry")["covered"])

    def test_film_retention_before_release(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from amphisim.simulation.build import prepare_scenario
        from amphisim.validation.film_study import run
        from amphisim.validation.load_matrix import evaluate_pair
        from amphisim.validation.paired_trials import write
        root = Path(__file__).resolve().parents[1]
        m = prepare_scenario(root,"still_exit",{}, {})
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            case = dict(file="a.npz",rpm=120.,up=.2,down=-.15)
            evaluate_pair(m,120.,.2,-.15,p/case["file"])
            write(p/"matrix.json",dict(cases=[case],nominal_rpm=120.,
                  ids=m.geometry.rotor_ids,model=m.model_digest))
            run(root,p,p/"study")
            with np.load(p/"study/both.npz") as both:
                self.assertTrue(both["film_retained"][0].all())
                self.assertFalse(both["film_active"][0].any())
                self.assertTrue(both["film_active"].any())
            with np.load(p/"study/increments.npz") as delta:
                self.assertLess(delta["Q_Nm_interaction"].min(),0.)
