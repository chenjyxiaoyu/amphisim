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

    def test_reassembled_environment_rejects_swapped_wave_and_leaked_sensor(self):
        from copy import deepcopy
        from dataclasses import asdict, replace
        from amphisim.results.six_dof import json_ready
        from amphisim.simulation.checkpoint import Checkpoint, checkpoint_snapshot
        from amphisim.validation.controller_scope import intervention
        from amphisim.validation.system_scope import start
        from amphisim.validation.system_evidence import checked_start
        job = dict(arm='VG')
        m,state,_ = start(job)
        info = dict(job=job,config=json_ready(m.configuration),clock=asdict(m.clock),
                    initial=checkpoint_snapshot(Checkpoint(m.model_digest,state)))
        checked_start(info)
        for key in ('controller','environment','initial','plant'):
            invalid = deepcopy(info)
            if key=='controller':
                invalid['config']['controller']['speed_feedback'] = 0.
            elif key=='environment':
                invalid['config']['environment']['water_surface']['components']['phase_rad'][0] += .1
            elif key=='initial':
                invalid['initial']['state']['duty'][0] += .01
            else:
                invalid['job']['arm'] = ''
            with self.assertRaises(ValueError):
                checked_start(invalid)
        with self.assertRaises(ValueError):
            intervention(replace(m,sensor=None),.35)
