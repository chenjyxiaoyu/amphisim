import unittest

from amphisim.validation.joint_analysis import align, direction


class JointEvidence(unittest.TestCase):
    def test_late_crossing_keeps_delta_and_ambiguous_reentry_keeps_both_sequences(self):
        a = [dict(direction="exit", time_s=1.)]
        b = [dict(direction="exit", time_s=1.003)]
        self.assertFalse(align(a, b)["resolved"])
        self.assertAlmostEqual(align(a, b)["delta_s"][0], .003)
        b += [dict(direction="entry", time_s=2.), dict(direction="exit", time_s=3.)]
        result = align(a, b)
        self.assertEqual(result["raw"], [a, b])
        self.assertIsNone(result["delta_s"])

    def test_effect_must_exceed_both_refinement_deltas(self):
        self.assertEqual(direction(0., 1., .1, 1.1, True), 1)
        self.assertIsNone(direction(0., 1., 1., 2., True))
        self.assertIsNone(direction(0., 1., .1, 1.1, False))

    def test_missing_model_or_pair_withdraws_selection(self):
        from amphisim.validation.joint import Case
        from amphisim.validation.joint_selection import verify_design
        hub = Case("spectrum_coupled_exit")
        disk = Case(hub.scene, policy="disk_shallow")
        with self.assertRaisesRegex(ValueError, "missing contact model"):
            verify_design([hub], [])
        with self.assertRaisesRegex(ValueError, "missing or duplicate pair"):
            verify_design([hub, disk], [])
        verify_design([hub, disk], [dict(a=hub.label, b=disk.label, factor="contact_model")])
