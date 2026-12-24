import unittest
from amphisim.validation.recovery_followup import union_duration, leaves
from amphisim.validation.shallow_refine import levels,Pair,WAVE


class FollowupTests(unittest.TestCase):
    def test_overlap(self):
        self.assertAlmostEqual(union_duration([(4,4.3),(3.8,4.1)]),.5)
        self.assertEqual(union_duration([]),0)
        with self.assertRaises(ValueError):
            union_duration([(2,1)])

    def test_nominal_and_actual(self):
        self.assertEqual(dict(leaves({"controller":{"V":16},"plant":{"V":14}})),
                         {"controller.V":16,"plant.V":14})

    def test_axes_independent(self):
        self.assertEqual([(c.us,c.scale) for c in levels(Pair(WAVE))],
                         [(500,1),(1000,2),(250,1),(1000,4)])
