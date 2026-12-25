import unittest

from amphisim.validation.system_scope import interaction


class SystemScope(unittest.TestCase):
    def test_joint_and_missing(self):
        self.assertEqual(interaction([10,12,13,14]), -1)
        self.assertIsNone(interaction([10,12,None,14]))

    def test_reject_changed_phase_gain_permission_or_missing_trial(self):
        from amphisim.validation.system_evidence import verify
        frozen = {'phase':[1], 'gain':.7, 'permission':'limited'}
        for patch in [{'phase':[2]}, {'gain':.35}, {'permission':'ideal'}]:
            with self.assertRaises(ValueError):
                verify(frozen, frozen | patch)
        with self.assertRaises(ValueError):
            verify({'failed':frozen}, {})

    def test_feedback_is_only_intervention(self):
        from amphisim.validation.system_scope import model
        from amphisim.validation.controller_scope import intervention
        m = model(dict(arm='VG'))
        changed = intervention(m, .35)
        self.assertIs(m.wet_step, changed.wet_step)
        self.assertIs(m.sensor, changed.sensor)
        self.assertEqual(changed.priority_command.speed_feedback,.35)
        self.assertEqual(m.priority_command.speed_feedback,.7)
        with self.assertRaises(ValueError):
            intervention(m,.5)
