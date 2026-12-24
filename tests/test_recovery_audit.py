import unittest
from amphisim.validation.shallow_closed import crossing_fields, Pair, prepared, WAVE


class RecoveryTests(unittest.TestCase):
    def test_missing(self):
        self.assertIsNone(crossing_fields({"checks":{"local_crossing":True}}, "still_exit")["crossing"])

    def test_empty_is_unknown(self):
        a = {"checks":{"background_crossing":"","local_crossing":True}}
        self.assertIsNone(crossing_fields(a,"still_exit")["crossing"])

    def test_fine_model(self):
        model,_ = prepared(Pair(WAVE,us=500,scale=2))
        self.assertEqual(model.clock.dt_s,.0005)
        self.assertEqual(model.wet_step.grid.offset_B.shape[1],192)

    def test_failed_crossing_and_conflict(self):
        events = {f"M{i}":[dict(rotor_id=f"M{i}",direction="entry")] for i in range(1,5)}
        a = {"checks":{"local_crossing":False,"background_crossing":True},
             "crossings":{"local":events,"background":events}}
        row = crossing_fields(a,"still_entry")
        self.assertFalse(row["crossing"])
        self.assertTrue(row["local_crossing_conflict"])
        self.assertFalse(row["background_crossing_conflict"])
        self.assertEqual(crossing_fields(a,"hover")["crossing"],"not_applicable")

    def test_theory_cannot_be_relabelled(self):
        from amphisim.validation.recovery_sources import sources
        with self.assertRaises(ValueError):
            list(sources(dict(source_kind="measurement")))

    def test_dry_boundary(self):
        from amphisim.validation.recovery_sources import boundary
        rows = boundary()
        edge = [r for r in rows if r["case"]=="edge"]
        self.assertEqual(len(edge),16)
        for row in edge:
            self.assertEqual(row["increment"]==0,row["policy"]=="disk_shallow")

    def test_peak_and_integral_separate(self):
        from amphisim.validation.divergence import investigate
        self.assertFalse(investigate(1.,2.,"T",.05)["stable"])
        self.assertTrue(investigate(.01,.01001,"T",.02)["stable"])

    def test_duplicate_load_detected(self):
        from amphisim.validation.recovery_archive import components
        import numpy as np
        h = dict(air_T=np.ones((3,4)),water_T=np.ones((3,4)),weight_used=np.zeros((3,4,2)),
                 near_thrust_N=np.ones((3,4)),T=np.full((3,4),2.))
        h["T"][1,2]+=1
        with self.assertRaisesRegex(ValueError,"1 2"):
            next(components(h))

    def test_half_open_integral(self):
        from amphisim.validation.recovery_motion import measure
        import numpy as np
        t = np.arange(4.)
        self.assertAlmostEqual(measure(t,t,.5,2.5)["impulse"],2.)
